"""Run the original 2013 stock with hourly primary/secondary biomass allocation."""

import argparse
import gc
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.datasets import survey_path
from funcs.biomass_audit_2013 import CARRIERS, CSV_OPTIONS, ORIGINAL, PUBLISHED, UNIT, sha256
from funcs.secondary_biomass_2013 import biomass_users, configure_household, reference_inputs

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "output/biomass_correction_2013_20261118/households_2013_after.csv"
OUTPUT = ROOT / "output/secondary_biomass_2013_20261118"
RAW_FIELDS = {
    "NaturalGas": "heating_gas_Nm3", "Gasoline": "heating_gasoline_l",
    "LPG": "heating_gpl_kg", "Electric": "heating_el_kWh", "DH": "heating_dh_kWh",
}
PCI_NAMES = {"NaturalGas": "Natural Gas", "Gasoline": "Gasoline", "LPG": "LPG"}
SCENARIOS = {"low": .25, "central": .5, "high": .75}


def inputs():
    survey = pd.read_csv(survey_path(2013), sep=";", index_col="id")
    assignments = pd.read_csv(
        ROOT / "output/biomass_correction_2013_20261118/original_household_assignments.csv",
        index_col="id", **CSV_OPTIONS
    )
    users = biomass_users(survey).any(axis=1)
    eligible = users & assignments.heating_fuel.isin(RAW_FIELDS)
    return survey, assignments, eligible


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    survey, assignments, eligible = inputs()
    assignments.assign(eligible=eligible, declared_biomass_space_heating=biomass_users(survey).any(axis=1)).to_csv(
        OUTPUT / "household_selection.csv"
    )
    manifest = {
        "survey_year": 2013, "weather_year": 2013, "original_households": len(survey),
        "eligible_secondary_households": int(eligible.sum()),
        "eligible_weighted_households": float(survey.loc[eligible, "coef_red"].sum()),
        "unsupported_primary_fuel_records": int((
            biomass_users(survey).any(axis=1) & ~assignments.heating_fuel.isin([*RAW_FIELDS, "Biomass"])
        ).sum()),
        "corrected_baseline_sha256": sha256(BASELINE),
        "published_and_original_baseline_sha256": sha256(ORIGINAL / "table_3_check.csv"),
        "original_setup": json.loads((ORIGINAL / "setup.json").read_text()),
        "simultaneous_heat_shares": SCENARIOS,
        "assumptions": [
            "Run the original EUReCA 1C sensible balance with its original weather, geometry, gains and setpoints.",
            "Conserve useful hourly space heating while allocating a share to declared secondary biomass systems.",
            "Use reported auxiliary frequency; missing frequency uses the household's main frequency, then daily use.",
            "Positive auxiliary daily hours are used directly; zero or missing hours use main daily hours with regional median fallback.",
            "Place auxiliary hours in the main system's daily time blocks and deterministically select winter operating days.",
            "Traditional room stoves/fireplaces cover one equal-area room. Radiator-connected devices cover the whole dwelling.",
            "When the main system runs, secondary heat uses the scenario share of the covered area. Otherwise it covers that area.",
            "Use the existing biomass AF94 efficiency at 20 kW for stoves and 0.50 for traditional wood fireplaces.",
            "Where both secondary wood and pellets are declared, divide their useful heat shares equally.",
            "Domestic hot water and cooking follow the preserved corrected baseline.",
            "Original latent heating is retained in primary consumption. Only sensible space heat is allocated to biomass."
        ],
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in [
        "original_households", "eligible_secondary_households", "eligible_weighted_households",
        "unsupported_primary_fuel_records"
    ]}), flush=True)


def primary_units(heat_wh, services, fuel, fuels_pci):
    energy = heat_wh / np.prod([services[f"eff_{term}"] for term in [
        "emission", "regulation", "distribution", "generation"
    ]])
    if fuel == "Electric":
        cop = 3.2 if any(kind in services["PDC"] for kind in ["PDC aria", "PDC acqua falda", "PDC terreno"]) else 1.
        return energy / cop / 1000
    if fuel == "DH":
        return energy / 1000
    return energy / fuels_pci[PCI_NAMES[fuel]]


def update_household(before, services, heat, config, fuels_pci, properties):
    after = before.copy()
    wood_heat = heat * config["wood_fraction"]
    pellet_heat = heat * config["pellet_fraction"]
    auxiliary = wood_heat + pellet_heat
    main_heat = heat - auxiliary
    np.testing.assert_allclose(main_heat + wood_heat + pellet_heat, heat, rtol=0, atol=1e-9)
    if main_heat.min() < -1e-8:
        raise ValueError("Secondary biomass exceeds useful heating demand")
    fuel = services["heating_fuel"]
    field = RAW_FIELDS[fuel]
    removal = primary_units(auxiliary.sum(), services, fuel, fuels_pci)
    after[field] -= removal
    if after[field] < -1e-5:
        raise ValueError("Negative primary consumption after biomass allocation")
    after[field] = max(after[field], 0.)
    if fuel == "NaturalGas":
        after["heating_gas_Sm3"] = 1.05 * after[field]
        after["heating_gas_kg"] = after.heating_gas_Sm3 * float(properties.loc["NaturalGas", "Density"])
        after["heating_gas_MJ"] = after.heating_gas_kg * float(properties.loc["NaturalGas", "LHV"])
        after["heating_gas_kWh"] = after.heating_gas_MJ / 3.6
    elif fuel == "LPG":
        after["heating_gpl_MJ"] = after[field] * float(properties.loc["LPG", "LHV"])
        after["heating_gpl_kWh"] = after.heating_gpl_MJ / 3.6
    elif fuel == "Gasoline":
        after["heating_gasoline_kg"] = after[field] / float(properties.loc["Gasoline", "Density"])
        after["heating_gasoline_MJ"] = after.heating_gasoline_kg * float(properties.loc["Gasoline", "LHV"])
        after["heating_gasoline_kWh"] = after.heating_gasoline_MJ / 3.6
    for name, useful, pci_name in [("wood", wood_heat, "Wood"), ("pellet", pellet_heat, "Pellets")]:
        after[f"heating_{name}_kg"] += useful.sum() / config[f"{name}_efficiency"] / fuels_pci[pci_name]
        after[f"heating_{name}_MJ"] = after[f"heating_{name}_kg"] * float(properties.loc[pci_name, "LHV"])
        after[f"heating_{name}_kWh"] = after[f"heating_{name}_MJ"] / 3.6
    after["heating_biomass_kWh"] = after.heating_wood_kWh + after.heating_pellet_kWh
    return after, auxiliary


def work(worker, workers, limit):
    from funcs import main_functions
    from funcs.main_functions import simulate_hvac
    from eureca_building.domestic_hot_water import DomesticHotWater
    from eureca_building.fluids_properties import fuels_pci

    main_functions.pg = iter
    logging.getLogger().setLevel(logging.CRITICAL)
    survey, assignments, eligible = inputs()
    references = reference_inputs(survey)
    properties = pd.read_excel(ROOT / "resources/conversion_factors/Fuels.xlsx", sheet_name="Properties", index_col=0)
    before = pd.read_csv(BASELINE, index_col="id", **CSV_OPTIONS)
    blocks = sorted(assignments.loc[eligible, "block"].unique())[worker::workers]
    if limit:
        blocks = blocks[:limit]
    directory = OUTPUT / "blocks"
    directory.mkdir(exist_ok=True)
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
            group = {key: house for key, house in selected.items()
                     if house["Location"]["Provincia"] == province}
            with (ORIGINAL / "2013" / f"{province}.pickle").open("rb") as stream:
                weather = {"eureca_class": {province: pickle.load(stream)}}
            loads = simulate_hvac(
                group, weather, output_folder=None, model="1C", hourly_results=True, sensible_only=True
            )
            for household_id, house in group.items():
                heat = np.maximum(loads[household_id]["TZ sensible load [W]"].to_numpy(), 0.)
                services = house["Building_services"]
                fuel = services["heating_fuel"]
                dhw = DomesticHotWater("original_dhw", calculation_method="Number of occupants",
                                       n_of_occupants=house["Use_info"]["n_px"])
                _, dhw_load = dhw.get_dhw_yearly_mass_flow_rate(
                    house["Geometry"]["floor_area"], 1, weather["eureca_class"][province]
                )
                expected_primary = primary_units(heat.sum(), services, fuel, fuels_pci)
                if services["dhw_heating_fuel"] == fuel:
                    dhw_efficiency = np.prod([services[f"dhw_eff_{term}"] for term in [
                        "emission", "regulation", "distribution", "generation"
                    ]])
                    dhw_energy = dhw_load.sum() / dhw_efficiency
                    if fuel == "Electric":
                        cop = 3.2 if "PDC" in services["dhw_PDC"] and services["dhw_PDC"] != "No" else 1.
                        expected_primary += dhw_energy / cop / 1000
                    elif fuel == "DH":
                        expected_primary += dhw_energy / 1000
                    else:
                        expected_primary += dhw_energy / fuels_pci[PCI_NAMES[fuel]]
                actual_primary = before.at[household_id, RAW_FIELDS[fuel]]
                native_latent_heating_wh = 0.
                if not np.isclose(expected_primary, actual_primary, rtol=1e-8, atol=1e-5):
                    native = simulate_hvac(
                        {household_id: house}, weather, output_folder=None,
                        model="1C", hourly_results=True
                    )[household_id]
                    np.testing.assert_allclose(
                        heat, np.maximum(native["TZ sensible load [W]"].to_numpy(), 0.),
                        rtol=1e-8, atol=1e-5
                    )
                    # The original Building solver adds positive latent loads twice.
                    # Preserve that primary-system baseline while allocating sensible heat.
                    native_latent_heating_wh = (
                        2 * np.maximum(native["TZ latent load [W]"].to_numpy(), 0.)
                        + np.maximum(native["TZ AHU pre heater load [W]"].to_numpy(), 0.)
                        + native["TZ AHU post heater load [W]"].to_numpy()
                    ).sum()
                    expected_primary += primary_units(native_latent_heating_wh, services, fuel, fuels_pci)
                np.testing.assert_allclose(
                    expected_primary, actual_primary, rtol=1e-8, atol=1e-5,
                    err_msg=f"Original useful heat differs for household {household_id}"
                )
                for case, share in SCENARIOS.items():
                    config, audit = configure_household(
                        survey.loc[household_id], house, references, overlap_share=share
                    )
                    after, auxiliary = update_household(
                        before.loc[household_id], services, heat, config, fuels_pci, properties
                    )
                    rows.append({
                        "id": household_id, "scenario": case, **after.to_dict(),
                        **audit, "useful_heating_kwh": heat.sum()/1000,
                        "secondary_useful_heating_kwh": auxiliary.sum()/1000,
                        "original_latent_heating_kwh": native_latent_heating_wh/1000,
                        "original_primary_replay_error": expected_primary-actual_primary
                    })
                    if case == "central":
                        wood = heat * config["wood_fraction"] / 1000
                        pellet = heat * config["pellet_fraction"] / 1000
                        hourly += np.column_stack((heat/1000, wood, pellet, (heat-auxiliary)/1000)) * after.coeff
        data = pd.DataFrame(rows)
        hourly_path = directory / f"{block}_hourly.csv"
        pd.DataFrame(hourly, columns=["useful_heat_kw", "secondary_wood_kw", "secondary_pellet_kw", "primary_heat_kw"]).to_csv(hourly_path, index=False)
        temporary = target.with_suffix(".tmp")
        data.to_csv(temporary, index=False)
        temporary.replace(target)
        print(f"DONE {block} households={len(ids)} seconds={time.perf_counter()-start:.1f}", flush=True)
        del houses, selected, rows, loads, weather
        gc.collect()


def collect():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    assert sha256(BASELINE) == manifest["corrected_baseline_sha256"]
    assert sha256(ORIGINAL / "table_3_check.csv") == manifest["published_and_original_baseline_sha256"]
    survey, assignments, eligible = inputs()
    paths = sorted((OUTPUT / "blocks").glob("*.csv"))
    annual_paths = [path for path in paths if not path.stem.endswith("_hourly")]
    results = pd.concat([pd.read_csv(path, **CSV_OPTIONS) for path in annual_paths], ignore_index=True)
    before = pd.read_csv(BASELINE, index_col="id", **CSV_OPTIONS).sort_index()
    balance = pd.read_csv(ROOT / "output/clima_provinces_20261111/benchmark_ktoe.csv").set_index("weather_year").loc[2013]
    fuel_codes = {"Electricity": "Electric", "NaturalGas": "NaturalGas", "LPG": "LPG",
                  "Biomass": "Biomass", "Gasoline": "Gasoline", "DistrictHeat": "DH"}
    tables = []
    for case in ["baseline", *SCENARIOS]:
        after = before.copy()
        if case != "baseline":
            changed = results.loc[results.scenario.eq(case)].set_index("id").sort_index()
            pd.testing.assert_index_equal(changed.index, assignments.index[eligible])
            after.loc[changed.index, before.columns] = changed[before.columns]
            if case == "central":
                after.to_csv(OUTPUT / "households_2013_secondary_biomass.csv")
                changed.drop(columns=before.columns.difference(["reg", "coeff", "province"])).to_csv(
                    OUTPUT / "secondary_household_inputs_and_loads.csv"
                )
        for carrier, fields in CARRIERS.items():
            value = after[fields].sum(axis=1).mul(after.coeff).sum()/UNIT
            benchmark = float(balance[fuel_codes[carrier]])
            tables.append({
                "scenario": case, "carrier": carrier, "model_ktoe": value,
                "published_model_ktoe": PUBLISHED[carrier], "balance_ktoe": benchmark,
                "gap_ktoe": value-benchmark, "gap_pct": 100*(value/benchmark-1)
            })
        if case == "central":
            quantity_audit(survey, eligible, before, after)
            comparison = pd.DataFrame(index=before.index)
            comparison["province"] = assignments.province
            comparison["weight"] = before.coeff
            comparison["secondary_biomass_eligible"] = eligible
            for carrier, fields in CARRIERS.items():
                comparison[f"before_{carrier}_kwh"] = before[fields].sum(axis=1)
                comparison[f"after_{carrier}_kwh"] = after[fields].sum(axis=1)
            comparison.to_csv(OUTPUT / "household_carriers_before_after.csv", index_label="id")
    national = pd.DataFrame(tables)
    national.to_csv(OUTPUT / "national_carriers_and_sensitivity.csv", index=False)
    national.pivot(index="carrier", columns="scenario", values="model_ktoe").to_csv(
        OUTPUT / "national_carriers_before_after.csv"
    )
    hourly = sum(pd.read_csv(path) for path in paths if path.stem.endswith("_hourly"))
    np.testing.assert_allclose(
        hourly.useful_heat_kw, hourly.secondary_wood_kw + hourly.secondary_pellet_kw + hourly.primary_heat_kw,
        rtol=1e-12, atol=1e-6
    )
    hourly.to_csv(OUTPUT / "weighted_hourly_heating_allocation.csv", index=False)
    central = results.loc[results.scenario.eq("central")]
    validation = {
        "eligible_households": int(eligible.sum()), "completed_households": len(central),
        "max_original_primary_replay_error": float(central.original_primary_replay_error.abs().max()),
        "hours_imputed_households": int(central.hours_imputed.sum()),
        "frequency_imputed_households": int(central.frequency_imputed.sum()),
        "rooms_imputed_households": int(central.rooms_imputed.sum()),
        "dual_secondary_fuel_households": int((central.wood & central.pellet).sum()),
        "reported_auxiliary_use_conflicts": int(central.declared_auxiliary_use.ne(1).sum()),
        "native_latent_load_replays": int(central.original_latent_heating_kwh.fillna(0).ne(0).sum()),
        "useful_heat_conservation": True, "baseline_hashes_verified": True
    }
    (OUTPUT / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(national.round(3).to_string(index=False))
    print(json.dumps(validation, indent=2))
    plot(national)


def quantity_audit(survey, eligible, before, after):
    """Compare modeled fuel masses with the released ISTAT quantity intervals."""
    lower_bounds = {1: 0., 2: 250., 3: 500., 4: 1000., 5: 1500., 6: 2000.,
                    7: 3000., 8: 4000., 9: 5000.}
    properties = pd.read_excel(ROOT / "resources/conversion_factors/Fuels.xlsx",
                               sheet_name="Properties", index_col=0)
    records = []
    detail = pd.DataFrame({"weight": survey.coef_red, "secondary_trial_household": eligible})
    for name, column, flag, fuel, last_class in [
        ("wood", "q_6_5_ric", "q_6_3", "Wood", 9),
        ("pellet", "q_6_13_ric", "q_6_12", "Pellets", 7),
    ]:
        intervals = {code: value for code, value in lower_bounds.items() if code <= last_class}
        reported = survey[flag].eq(1)
        minimum = survey[column].map(intervals).where(reported, 0.)
        if minimum.loc[reported].isna().any():
            raise ValueError("A reported biomass quantity class is unmapped")
        detail[f"{name}_quantity_class"] = survey[column]
        detail[f"{name}_reported_minimum_kg"] = minimum
        detail[f"{name}_modeled_before_kg"] = before[f"heating_{name}_kg"]
        detail[f"{name}_modeled_after_kg"] = after[f"heating_{name}_kg"]
        for group, mask in [("all_households", reported), ("secondary_trial_households", reported & eligible)]:
            weighted_kg = minimum.loc[mask].mul(survey.loc[mask, "coef_red"]).sum()
            records.append({
                "fuel": fuel, "group": group, "reported_quantity_minimum_tonnes": weighted_kg/1000,
                "minimum_ktoe_using_model_lhv": weighted_kg * float(properties.loc[fuel, "LHV"])/41.868e6,
                "model_lhv_mj_per_kg": float(properties.loc[fuel, "LHV"]),
            })
    detail.to_csv(OUTPUT / "household_biomass_quantity_audit.csv", index_label="id")
    pd.DataFrame(records).to_csv(OUTPUT / "survey_quantity_lower_bounds.csv", index=False)


def plot(national):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.spines.top": False, "axes.spines.right": False})
    bio = national[national.carrier.eq("Biomass")].set_index("scenario")
    gas = national[national.carrier.eq("NaturalGas")].set_index("scenario")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), layout="constrained")
    for ax, data, title in zip(axes, [bio, gas], ["Biomass", "Natural gas"]):
        values = data.loc[["baseline", "central"], "model_ktoe"]
        bars = ax.bar([0, 1], values, width=.55, color=["#535b62", "#136762"])
        ax.bar_label(bars, fmt="%.0f", padding=4)
        ax.errorbar(1, values.iloc[1], yerr=[[values.iloc[1]-data.loc["low","model_ktoe"]],
                    [data.loc["high","model_ktoe"]-values.iloc[1]]]
                    if title == "Biomass" else [[values.iloc[1]-data.loc["high","model_ktoe"]],
                    [data.loc["low","model_ktoe"]-values.iloc[1]]],
                    fmt="none", color="#222222", capsize=6)
        ax.axhline(data.balance_ktoe.iloc[0], color="#9b4a31", linestyle="--", label="2013 energy balance")
        ax.set_xticks([0, 1], ["Wood/pellet corrected", "With secondary biomass"])
        ax.set(title=title, ylabel="Final energy (ktoe)", ylim=(0, max(data.balance_ktoe.max(), values.max())*1.15))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle("2013 original setup · secondary biomass heating trial")
    fig.supxlabel("Whiskers show 25–75% simultaneous heat allocation within the modeled heated area.", fontsize=9)
    fig.savefig(OUTPUT / "secondary_biomass_2013_comparison.png", dpi=220)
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
