"""Use ISTAT 2013 biomass quantity intervals to infer secondary heating operation."""

import argparse
import gc
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.biomass_audit_2013 import CARRIERS, CSV_OPTIONS, ORIGINAL, PUBLISHED, UNIT, sha256
from funcs.secondary_biomass_2013 import configure_household, reference_inputs
from funcs.secondary_biomass_trial_2013 import BASELINE, ROOT, inputs, update_household

PREVIOUS = ROOT / "output/secondary_biomass_2013_20261118"
OUTPUT = ROOT / "output/biomass_quantity_2013_20261118"
CASES = ["quantity_interval", "quantity_midpoint"]
LOWER = {1: 0., 2: 250., 3: 500., 4: 1000., 5: 1500., 6: 2000.,
         7: 3000., 8: 4000., 9: 5000.}


def quantity_interval(code, fuel):
    last = 9 if fuel == "wood" else 7
    if code not in range(1, last + 1):
        raise ValueError(f"Invalid {fuel} quantity class {code}")
    return LOWER[code], LOWER[code + 1] if code < last else np.inf


def fit_hourly_share(heat, prior, target, main_on):
    """Preserve timing first, then extend operation within the useful heat budget."""
    prior_energy = float(np.dot(heat, prior))
    if target <= prior_energy:
        return prior * (target / prior_energy) if prior_energy > 0 else np.zeros_like(prior)
    fraction = prior.copy()
    remaining = target - prior_energy
    positive = heat > 0
    priorities = [
        positive & (prior > 0),
        positive & (prior == 0) & main_on,
        positive & (prior == 0) & ~main_on,
    ]
    for mask in priorities:
        capacity = float(np.dot(heat[mask], 1. - fraction[mask]))
        if capacity > 0:
            addition = min(remaining, capacity)
            fraction[mask] += addition / capacity * (1. - fraction[mask])
            remaining = max(remaining - addition, 0.)
    np.testing.assert_allclose(np.dot(heat, fraction), target, rtol=1e-10, atol=1e-5)
    return np.clip(fraction, 0., 1.)


def quantity_configuration(row, house, heat, prior, baseline, previous, fuels_pci, properties, case):
    needed = {}
    audit = {}
    # A declared occasional user may have no overlap with positive heating in the prior.
    declared = {
        "wood": row.q_6_3 == 1 and any(row[f"q_6_10{x}"] == 1 for x in "ABCDF"),
        "pellet": row.q_6_12 == 1 and any(row[f"q_6_16{x}"] == 1 for x in "ABCDF"),
    }
    active_fuels = [fuel for fuel, present in declared.items() if present]
    for fuel, field, pci_name in [
        ("wood", "q_6_5_ric", "Wood"), ("pellet", "q_6_13_ric", "Pellets")
    ]:
        if fuel not in active_fuels:
            needed[fuel] = 0.
            continue
        lower, upper = quantity_interval(int(row[field]), fuel)
        # Household quantity responses include cooking. Deduct its modeled fuel mass.
        cooking_kg = float(baseline.cooking_biomass_kWh) * 3.6 / float(properties.loc[pci_name, "LHV"]) / len(active_fuels)
        fixed_kg = float(baseline[f"heating_{fuel}_kg"]) + cooking_kg
        prior_kg = float(previous[f"heating_{fuel}_kg"]) + cooking_kg
        upper_inside = np.nextafter(upper, lower) if np.isfinite(upper) else np.inf
        target_kg = float(np.clip(prior_kg, lower, upper_inside))
        if case == "quantity_midpoint" and np.isfinite(upper):
            target_kg = (lower + upper) / 2
        needed[fuel] = max(target_kg - fixed_kg, 0.) * prior[f"{fuel}_efficiency"] * fuels_pci[pci_name]
        audit.update({
            f"{fuel}_quantity_class": int(row[field]), f"{fuel}_lower_kg": lower,
            f"{fuel}_upper_kg": upper, f"{fuel}_fixed_mass_kg": fixed_kg,
            f"{fuel}_prior_total_kg": prior_kg, f"{fuel}_target_total_kg": target_kg,
            f"{fuel}_target_secondary_useful_kwh": needed[fuel] / 1000,
        })
    demand = float(heat.sum())
    requested = sum(needed.values())
    delivered = min(requested, demand)
    feasible = {fuel: value * delivered / requested if requested > 0 else 0. for fuel, value in needed.items()}
    old_fraction = prior["wood_fraction"] + prior["pellet_fraction"]
    old_energy = {fuel: float(np.dot(heat, prior[f"{fuel}_fraction"])) for fuel in needed}
    config = prior.copy()
    if not all(np.isclose(feasible[fuel], old_energy[fuel], rtol=1e-10, atol=1e-5) for fuel in needed):
        main_on = np.asarray(house["Use_info"]["schedule_set_heating"]) >= 21.
        fraction = fit_hourly_share(heat, old_fraction, delivered, main_on)
        for fuel in needed:
            fuel_share = feasible[fuel] / delivered if delivered > 0 else 0.
            config[f"{fuel}_fraction"] = np.clip(fraction * fuel_share, 0., 1.)
        config["pellet_fraction"] = np.minimum(config["pellet_fraction"], 1. - config["wood_fraction"])
    new_fraction = config["wood_fraction"] + config["pellet_fraction"]
    if np.any(new_fraction > 1. + 1e-12):
        raise ValueError("Quantity calibration overallocated useful heat")
    audit.update({
        "requested_secondary_useful_kwh": requested / 1000,
        "delivered_secondary_useful_kwh": delivered / 1000,
        "unmet_secondary_useful_kwh": max(requested - delivered, 0.) / 1000,
        "demand_limited": requested > demand + 1e-5,
        "peak_secondary_heat_share": float(new_fraction.max()),
        "extended_operating_hours": int(((new_fraction > 1e-10) & (old_fraction == 0) & (heat > 0)).sum()),
    })
    return config, audit


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    survey, assignments, eligible = inputs()
    sources = [
        BASELINE, ORIGINAL / "table_3_check.csv",
        PREVIOUS / "households_2013_secondary_biomass.csv",
        PREVIOUS / "national_carriers_and_sensitivity.csv",
        PREVIOUS / "secondary_household_inputs_and_loads.csv",
    ]
    manifest = {
        "survey_year": 2013, "weather_year": 2013, "households": len(survey),
        "calibrated_households": int(eligible.sum()),
        "preserved_files_sha256": {str(path): sha256(path) for path in sources},
        "quantity_fields": {"wood": "q_6_5_ric", "pellets": "q_6_13_ric"},
        "class_lower_bounds_kg": LOWER,
        "open_classes": {"wood": "5000 kg and above", "pellets": "3000 kg and above"},
        "assumptions": [
            "Calibrate the same secondary-system cohort as the previous trial and aggregate all 20000 households.",
            "The interval case moves an out-of-class prior annual mass to its nearest class boundary.",
            "The midpoint sensitivity uses finite-class midpoints. Open classes retain the prior mass or their lower bound, whichever is greater.",
            "Subtract modeled cooking and existing biomass heating/hot-water mass before calculating the secondary fuel target.",
            "Use the original biomass efficiencies, heating values and hourly useful heating demand.",
            "Expand heat share and equivalent heated area during prior operating hours first, then extend into other primary heating hours, then other hours with positive heating demand.",
            "Permit inferred coverage up to the dwelling's full sensible heating load. Cap infeasible annual targets and report unmet quantities.",
            "Preserve the native primary-system latent-heating contribution.",
            "National energy balances and published results are used only for comparison.",
        ],
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assignments.assign(quantity_calibrated=eligible).to_csv(OUTPUT / "household_selection.csv")
    print(json.dumps({"households": len(survey), "calibrated_households": int(eligible.sum())}), flush=True)


def work(worker, workers, limit):
    from funcs import main_functions
    from funcs.main_functions import simulate_hvac
    from eureca_building.fluids_properties import fuels_pci

    main_functions.pg = iter
    logging.getLogger().setLevel(logging.CRITICAL)
    survey, assignments, eligible = inputs()
    references = reference_inputs(survey)
    properties = pd.read_excel(ROOT / "resources/conversion_factors/Fuels.xlsx", sheet_name="Properties", index_col=0)
    baseline = pd.read_csv(BASELINE, index_col="id", **CSV_OPTIONS)
    previous = pd.read_csv(PREVIOUS / "households_2013_secondary_biomass.csv", index_col="id", **CSV_OPTIONS)
    prior_loads = pd.read_csv(PREVIOUS / "secondary_household_inputs_and_loads.csv", index_col="id", **CSV_OPTIONS)
    directory = OUTPUT / "blocks"
    directory.mkdir(exist_ok=True)
    blocks = sorted(assignments.loc[eligible, "block"].unique())[worker::workers]
    if limit:
        blocks = blocks[:limit]
    for number in blocks:
        block = f"{int(number):05d}"
        target = directory / f"{block}.csv"
        if target.exists():
            continue
        start = time.perf_counter()
        ids = assignments.index[eligible & assignments.block.eq(number)]
        with (ORIGINAL / "blocks" / f"{block}.pickle").open("rb") as stream:
            houses, _ = pickle.load(stream)
        selected = {key: houses[key] for key in ids}
        rows = []
        hourly = np.zeros((8760, 4))
        for province in assignments.loc[ids, "province"].unique():
            group = {key: house for key, house in selected.items() if house["Location"]["Provincia"] == province}
            with (ORIGINAL / "2013" / f"{province}.pickle").open("rb") as stream:
                weather = {"eureca_class": {province: pickle.load(stream)}}
            loads = simulate_hvac(group, weather, output_folder=None, model="1C",
                                  hourly_results=True, sensible_only=True)
            for key, house in group.items():
                heat = np.maximum(loads[key]["TZ sensible load [W]"].to_numpy(), 0.)
                np.testing.assert_allclose(heat.sum()/1000, prior_loads.at[key, "useful_heating_kwh"], rtol=1e-10, atol=1e-6)
                prior, operation = configure_household(survey.loc[key], house, references)
                for case in CASES:
                    config, audit = quantity_configuration(
                        survey.loc[key], house, heat, prior, baseline.loc[key],
                        previous.loc[key], fuels_pci, properties, case
                    )
                    after, auxiliary = update_household(baseline.loc[key], house["Building_services"], heat,
                                                        config, fuels_pci, properties)
                    for fuel, pci_name in [("wood", "Wood"), ("pellet", "Pellets")]:
                        if f"{fuel}_quantity_class" in audit:
                            cooking = audit[f"{fuel}_fixed_mass_kg"] - baseline.at[key, f"heating_{fuel}_kg"]
                            mass = after[f"heating_{fuel}_kg"] + cooking
                            audit[f"{fuel}_modeled_total_kg"] = mass
                            audit[f"{fuel}_inside_class"] = (
                                audit[f"{fuel}_lower_kg"] - 1e-6 <= mass <= audit[f"{fuel}_upper_kg"] + 1e-6
                            )
                    rows.append({"id": key, "scenario": case, **after.to_dict(), **audit})
                    if case == "quantity_interval":
                        wood = heat * config["wood_fraction"]/1000
                        pellet = heat * config["pellet_fraction"]/1000
                        hourly += np.column_stack((heat/1000, wood, pellet, (heat-auxiliary)/1000)) * after.coeff
        pd.DataFrame(hourly, columns=["useful_heat_kw", "secondary_wood_kw", "secondary_pellet_kw", "primary_heat_kw"]).to_csv(
            directory / f"{block}_hourly.csv", index=False
        )
        temporary = target.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(target)
        print(f"DONE {block} households={len(ids)} seconds={time.perf_counter()-start:.1f}", flush=True)
        del houses, selected, rows, loads, weather
        gc.collect()


def collect():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    for name, digest in manifest["preserved_files_sha256"].items():
        if sha256(Path(name)) != digest:
            raise ValueError(f"Preserved result changed: {name}")
    survey, assignments, eligible = inputs()
    paths = sorted((OUTPUT / "blocks").glob("*.csv"))
    annual = pd.concat([pd.read_csv(path, **CSV_OPTIONS) for path in paths if not path.stem.endswith("_hourly")])
    baseline = pd.read_csv(BASELINE, index_col="id", **CSV_OPTIONS).sort_index()
    previous = pd.read_csv(PREVIOUS / "households_2013_secondary_biomass.csv", index_col="id", **CSV_OPTIONS).sort_index()
    original = pd.read_csv(ORIGINAL / "native_households_2013.csv", index_col="id", **CSV_OPTIONS).sort_index()
    balance = pd.read_csv(ROOT / "output/clima_provinces_20261111/benchmark_ktoe.csv").set_index("weather_year").loc[2013]
    frames = {"original_rerun": original, "wood_pellet_corrected": baseline, "secondary_prior": previous}
    summary = []
    audits = []
    comparison = pd.DataFrame({"province": assignments.province, "region": baseline.reg, "weight": baseline.coeff,
                               "wood_quantity_class": survey.q_6_5_ric, "pellet_quantity_class": survey.q_6_13_ric,
                               "quantity_calibrated": eligible})
    for case in CASES:
        changed = annual.loc[annual.scenario.eq(case)].set_index("id").sort_index()
        pd.testing.assert_index_equal(changed.index, assignments.index[eligible])
        frame = baseline.copy()
        frame.loc[changed.index, baseline.columns] = changed[baseline.columns]
        frame["province"] = assignments.province
        frames[case] = frame
        audit = changed.drop(columns=baseline.columns.difference(["reg", "coeff", "province"]))
        audits.append(audit)
        if case == "quantity_interval":
            frame.to_csv(OUTPUT / "households_2013_quantity_constrained.csv")
        summary.append({
            "scenario": case, "calibrated_households": len(changed),
            "demand_limited_households": int(changed.demand_limited.sum()),
            "unmet_secondary_useful_ktoe": float(changed.unmet_secondary_useful_kwh.mul(changed.coeff).sum()/UNIT),
            "households_with_extended_hours": int(changed.extended_operating_hours.gt(0).sum()),
            "wood_inside_class": int(changed.wood_inside_class.eq(True).sum()),
            "wood_class_observations": int(changed.wood_quantity_class.notna().sum()),
            "pellet_inside_class": int(changed.pellet_inside_class.eq(True).sum()),
            "pellet_class_observations": int(changed.pellet_quantity_class.notna().sum()),
        })
    national = []
    codes = {"Electricity": "Electric", "NaturalGas": "NaturalGas", "LPG": "LPG",
             "Biomass": "Biomass", "Gasoline": "Gasoline", "DistrictHeat": "DH"}
    for case, frame in frames.items():
        for carrier, fields in CARRIERS.items():
            energy = frame[fields].sum(axis=1)
            value = float(energy.mul(frame.coeff).sum()/UNIT)
            observed = float(balance[codes[carrier]])
            national.append({"scenario": case, "carrier": carrier, "model_ktoe": value,
                             "published_model_ktoe": PUBLISHED[carrier], "balance_ktoe": observed,
                             "gap_ktoe": value-observed, "gap_pct": 100*(value/observed-1)})
            comparison[f"{case}_{carrier}_kwh"] = energy
    national = pd.DataFrame(national)
    national.to_csv(OUTPUT / "national_carriers_comparison.csv", index=False)
    national.pivot(index="carrier", columns="scenario", values="model_ktoe").assign(
        published_model_ktoe=pd.Series(PUBLISHED)
    ).to_csv(OUTPUT / "national_carriers_before_after.csv")
    comparison.to_csv(OUTPUT / "household_carriers_comparison.csv", index_label="id")
    pd.concat(audits).to_csv(OUTPUT / "household_quantity_calibration.csv", index_label="id")
    pd.DataFrame(summary).to_csv(OUTPUT / "quantity_fit_summary.csv", index=False)
    hourly = sum(pd.read_csv(path) for path in paths if path.stem.endswith("_hourly"))
    np.testing.assert_allclose(hourly.useful_heat_kw, hourly.secondary_wood_kw+hourly.secondary_pellet_kw+hourly.primary_heat_kw,
                               rtol=1e-12, atol=1e-6)
    hourly.to_csv(OUTPUT / "weighted_hourly_heating_allocation.csv", index=False)
    prior_hourly = pd.read_csv(PREVIOUS / "weighted_hourly_heating_allocation.csv")
    np.testing.assert_allclose(hourly.useful_heat_kw, prior_hourly.useful_heat_kw, rtol=1e-10, atol=1e-5)
    validation = {"households": len(comparison), "calibrated_households": int(eligible.sum()),
                  "preserved_result_hashes_verified": True, "hourly_useful_heat_conservation": True,
                  "original_hourly_demand_reproduced": True}
    (OUTPUT / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(national[national.carrier.isin(["Biomass", "NaturalGas"])].round(3).to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))
    plot(national)


def plot(national):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.spines.top": False, "axes.spines.right": False})
    names = ["Published", "Original\nrerun", "Wood/pellet\ncorrected", "Secondary\nprior", "ISTAT\nintervals", "ISTAT\nmidpoints"]
    cases = ["original_rerun", "wood_pellet_corrected", "secondary_prior", *CASES]
    colors = ["#858b8d", "#a64d36", "#657c85", "#82a598", "#136762", "#34587b"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), layout="constrained")
    for ax, carrier, title in zip(axes, ["Biomass", "NaturalGas"], ["Biomass", "Natural gas"]):
        data = national[national.carrier.eq(carrier)].set_index("scenario")
        values = [PUBLISHED[carrier], *[data.at[case, "model_ktoe"] for case in cases]]
        bars = ax.bar(np.arange(len(values)), values, color=colors, width=.68)
        ax.bar_label(bars, labels=[f"{value:,.0f}" for value in values], padding=4, fontsize=9)
        ax.axhline(data.balance_ktoe.iloc[0], color="#8b3d2b", linestyle="--", label="2013 energy balance")
        ax.set_xticks(np.arange(len(values)), names, fontsize=8)
        ax.set(title=title, ylabel="Final energy (ktoe)", ylim=(0, max(max(values),data.balance_ktoe.iloc[0])*1.16))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("2013 biomass quantity classes · comparison with previous results")
    fig.supxlabel("Quantity cases calibrate secondary heating against household survey intervals.", fontsize=9)
    fig.savefig(OUTPUT / "biomass_gas_2013_quantity_comparison.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "work", "collect"])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "work":
        work(args.worker, args.workers, args.limit)
    else:
        collect()
