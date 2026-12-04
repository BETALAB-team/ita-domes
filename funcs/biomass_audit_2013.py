"""Isolate the wood/pellet reporting correction in the cached original 2013 setup."""

import argparse
import gc
import hashlib
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "output/clima_native_replication_20261111"
OUTPUT = ROOT / "output/biomass_correction_2013_20261118"
UNIT = 1e6 * (41.868 / 3.6)
PELLET_FIELDS = [
    "heating_pellet_kg", "heating_pellet_MJ",
    "heating_pellet_kWh", "heating_biomass_kWh",
]
CSV_OPTIONS = {"keep_default_na": False, "na_values": [""]}
PUBLISHED = {
    "Electricity": 5759, "NaturalGas": 18090, "LPG": 1552,
    "Biomass": 6265, "Gasoline": 682, "DistrictHeat": 86,
}
CARRIERS = {
    "Electricity": ["appliances_el_kWh", "cooking_el_kWh", "heating_el_kWh", "cooling_el_kWh", "ahu_el_kWh"],
    "NaturalGas": ["heating_gas_kWh", "cooking_gas_kWh"],
    "LPG": ["cooking_gpl_kWh", "heating_gpl_kWh"],
    "Biomass": ["cooking_biomass_kWh", "heating_biomass_kWh"],
    "Gasoline": ["heating_gasoline_kWh"],
    "DistrictHeat": ["heating_dh_kWh"],
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline_path = ORIGINAL / "native_households_2013.csv"
    before = pd.read_csv(baseline_path, index_col="id", **CSV_OPTIONS).sort_index()
    assert len(before) == 20000 and before.index.is_unique
    before.to_csv(OUTPUT / "households_2013_before.csv")
    pd.Series(PUBLISHED, name="published_ktoe").rename_axis("carrier").to_csv(
        OUTPUT / "published_table_3_2013.csv"
    )
    records = []
    for path in sorted((ORIGINAL / "blocks").glob("*.pickle")):
        with path.open("rb") as stream:
            buildings, _ = pickle.load(stream)
        for household_id, building in buildings.items():
            services = building["Building_services"]
            biomass = "Biomass" in (services["heating_fuel"], services["dhw_heating_fuel"])
            uses_pellet = biomass and "Wood" not in services["biomass"]
            records.append({
                "id": household_id, "block": path.stem,
                "province": building["Location"]["Provincia"],
                "heating_fuel": services["heating_fuel"],
                "dhw_fuel": services["dhw_heating_fuel"],
                "biomass_type": services["biomass"],
                "biomass": biomass, "pellet_replay": uses_pellet,
            })
        del buildings
        gc.collect()
    households = pd.DataFrame(records).set_index("id").sort_index()
    pd.testing.assert_index_equal(before.index, households.index)
    # The archived collector parsed Napoli's province code NA as a missing value.
    # Original cached buildings retain the actual province assignment and weather.
    pd.testing.assert_series_equal(before.province.fillna("NA"), households.province, check_names=False)
    households.to_csv(OUTPUT / "original_household_assignments.csv")
    manifest = {
        "year": 2013, "households": len(before),
        "biomass_households": int(households.biomass.sum()),
        "pellet_households_requiring_replay": int(households.pellet_replay.sum()),
        "original_baseline_path": str(baseline_path),
        "original_baseline_sha256": sha256(baseline_path),
        "original_table_check_sha256": sha256(ORIGINAL / "table_3_check.csv"),
        "original_setup": json.loads((ORIGINAL / "setup.json").read_text()),
        "correction": "Read Heating system pellet consumption [kg] for heating_pellet_kg.",
        "method": (
            "Recover discarded pellet outputs by rerunning the original native 1C simulation "
            "for every household whose original HVAC can consume pellets, using cached original "
            "building definitions, schedules, systems, weights and 2013 province weather. "
            "Wood-only and nonbiomass households have exactly zero pellet output by the HVAC "
            "fuel dispatch, so their erroneous pellet mass is replaced with zero. Reconstruct "
            "the national total for all 20000 original households. Check original-style "
            "postprocessing of each replay against the archived native household result."
        ),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in (
        "households", "biomass_households", "pellet_households_requiring_replay"
    )}), flush=True)


def replay(worker, workers, limit):
    from funcs import main_functions
    from funcs.main_functions import process_results, simulate_hvac

    main_functions.pg = iter
    logging.getLogger().setLevel(logging.CRITICAL)
    selection = pd.read_csv(OUTPUT / "original_household_assignments.csv", index_col="id", **CSV_OPTIONS)
    blocks = list(selection.loc[selection.pellet_replay].block.astype(str).unique())
    blocks = sorted(f"{int(block):05d}" for block in blocks)[worker::workers]
    if limit:
        blocks = blocks[:limit]
    completed = OUTPUT / "replays"
    completed.mkdir(exist_ok=True)
    for block in blocks:
        target = completed / f"{block}.csv"
        if target.exists():
            continue
        start = time.perf_counter()
        ids = selection.index[(selection.block.astype(int) == int(block)) & selection.pellet_replay]
        with (ORIGINAL / "blocks" / f"{block}.pickle").open("rb") as stream:
            buildings, appliances = pickle.load(stream)
        buildings = {key: buildings[key] for key in ids}
        appliances = appliances.loc[ids]
        archived = pd.read_csv(ORIGINAL / f"native_2013_{block}.csv", index_col="id", **CSV_OPTIONS).loc[ids]
        rows = []
        for province in selection.loc[ids, "province"].unique():
            group = {key: value for key, value in buildings.items()
                     if value["Location"]["Provincia"] == province}
            with (ORIGINAL / "2013" / f"{province}.pickle").open("rb") as stream:
                weather = {"eureca_class": {province: pickle.load(stream)}}
            loads = simulate_hvac(group, weather, output_folder=None, model="1C")
            result = process_results(
                "", {"el_cons": appliances.loc[list(group)]},
                loads, group, save_results=False
            ).df.sort_index()
            raw_pellet = pd.Series({
                key: frame["Heating system pellet consumption [kg]"].sum()
                for key, frame in loads.items() if key != "model"
            }).reindex(result.index)
            np.testing.assert_allclose(result.heating_pellet_kg, raw_pellet, atol=1e-9)
            # Every original native household in this replay dispatches biomass to pellets.
            np.testing.assert_allclose(result.heating_wood_kg, 0., atol=1e-9)
            old_style = result.copy()
            old_style["heating_pellet_kg"] = result.heating_wood_kg
            old_style["heating_pellet_MJ"] = old_style.heating_pellet_kg * 17
            old_style["heating_pellet_kWh"] = old_style.heating_pellet_MJ / 3.6
            old_style["heating_biomass_kWh"] = old_style.heating_wood_kWh + old_style.heating_pellet_kWh
            # Heating coal was summed across the processing group in the original code.
            pd.testing.assert_series_equal(
                result.reg, archived.loc[result.index, "reg"], check_names=False
            )
            fields = archived.columns.difference(["province", "heating_coal_kg", "reg"])
            np.testing.assert_allclose(
                old_style[fields].to_numpy(dtype=float),
                archived.loc[result.index, fields].to_numpy(dtype=float),
                rtol=1e-8, atol=1e-5,
                err_msg=f"Original native replay mismatch in block {block}, province {province}",
            )
            result["province"] = province
            result["replayed_old_style_max_abs_error"] = (
                old_style[fields] - archived.loc[result.index, fields]
            ).abs().max(axis=1)
            rows.append(result)
        result = pd.concat(rows).sort_index()
        assert set(result.index) == set(ids)
        temporary = target.with_suffix(".tmp")
        result.to_csv(temporary, index_label="id")
        temporary.replace(target)
        print(f"DONE {block} pellet households={len(result)} seconds={time.perf_counter()-start:.1f}", flush=True)
        del buildings, appliances, result, rows, loads, weather
        gc.collect()


def collect():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    assert sha256(ORIGINAL / "native_households_2013.csv") == manifest["original_baseline_sha256"]
    assert sha256(ORIGINAL / "table_3_check.csv") == manifest["original_table_check_sha256"]
    before = pd.read_csv(OUTPUT / "households_2013_before.csv", index_col="id", **CSV_OPTIONS).sort_index()
    assignments = pd.read_csv(OUTPUT / "original_household_assignments.csv", index_col="id", **CSV_OPTIONS)
    replayed = pd.concat([
        pd.read_csv(path, index_col="id", **CSV_OPTIONS) for path in sorted((OUTPUT / "replays").glob("*.csv"))
    ]).sort_index()
    assert replayed.index.is_unique
    pd.testing.assert_index_equal(replayed.index, assignments.index[assignments.pellet_replay])
    after = before.copy()
    after["heating_pellet_kg"] = 0.
    after.loc[replayed.index, "heating_pellet_kg"] = replayed.heating_pellet_kg
    after["heating_pellet_MJ"] = after.heating_pellet_kg * 17
    after["heating_pellet_kWh"] = after.heating_pellet_MJ / 3.6
    after["heating_biomass_kWh"] = after.heating_wood_kWh + after.heating_pellet_kWh
    pd.testing.assert_frame_equal(before.drop(columns=PELLET_FIELDS), after.drop(columns=PELLET_FIELDS))
    after.to_csv(OUTPUT / "households_2013_after.csv")
    comparison = pd.DataFrame({
        "region": before.reg, "province": assignments.province, "weight": before.coeff,
        "biomass_type": assignments.biomass_type,
        "before_wood_kg": before.heating_wood_kg, "after_wood_kg": after.heating_wood_kg,
        "before_pellet_kg": before.heating_pellet_kg, "after_pellet_kg": after.heating_pellet_kg,
        "wood_energy_kwh": after.heating_wood_kWh,
        "before_pellet_energy_kwh": before.heating_pellet_kWh,
        "after_pellet_energy_kwh": after.heating_pellet_kWh,
        "cooking_biomass_kwh": before.cooking_biomass_kWh,
        "before_biomass_kwh": before.heating_biomass_kWh + before.cooking_biomass_kWh,
        "after_biomass_kwh": after.heating_biomass_kWh + after.cooking_biomass_kWh,
    })
    comparison["biomass_change_kwh"] = comparison.after_biomass_kwh - comparison.before_biomass_kwh
    comparison.to_csv(OUTPUT / "household_biomass_before_after.csv", index_label="id")
    summary = []
    for carrier, fields in CARRIERS.items():
        old = before[fields].sum(axis=1).mul(before.coeff).sum() / UNIT
        new = after[fields].sum(axis=1).mul(after.coeff).sum() / UNIT
        summary.append({
            "carrier": carrier, "published_ktoe": PUBLISHED[carrier],
            "original_rerun_before_ktoe": old, "corrected_original_setup_ktoe": new,
            "correction_change_ktoe": new - old,
            "correction_change_pct": 100 * (new - old) / old,
            "corrected_gap_vs_published_ktoe": new - PUBLISHED[carrier],
            "corrected_gap_vs_published_pct": 100 * (new - PUBLISHED[carrier]) / PUBLISHED[carrier],
        })
    summary = pd.DataFrame(summary)
    summary.to_csv(OUTPUT / "national_carriers_before_after.csv", index=False)
    components = pd.DataFrame([
        {"component": name, "before_ktoe": before[field].mul(before.coeff).sum()/UNIT,
         "after_ktoe": after[field].mul(after.coeff).sum()/UNIT}
        for name, field in [
            ("Wood", "heating_wood_kWh"), ("Pellets", "heating_pellet_kWh"),
            ("Biomass cooking", "cooking_biomass_kWh"),
        ]
    ])
    components["change_ktoe"] = components.after_ktoe - components.before_ktoe
    components.to_csv(OUTPUT / "biomass_components_before_after.csv", index=False)
    regional = comparison[["before_biomass_kwh", "after_biomass_kwh", "biomass_change_kwh"]].mul(
        comparison.weight, axis=0
    ).groupby(comparison.region).sum() / UNIT
    regional.to_csv(OUTPUT / "regional_biomass_before_after_ktoe.csv")
    later = pd.read_csv(ROOT / "output/annual_appliance_stock_2010_2025/national_annual_energy_and_neb.csv")
    later_total = float(later.loc[
        later.survey_year.eq(2013) & later.weather_year.eq(2013)
        & later.scenario.eq("provincial") & later.approach.eq("full")
        & later.carrier.eq("Biomass"), "model_ktoe"
    ].item())
    bio = summary.set_index("carrier").loc["Biomass"]
    decomposition = {
        "published_ktoe": PUBLISHED["Biomass"],
        "original_before_ktoe": float(bio.original_rerun_before_ktoe),
        "original_after_ktoe": float(bio.corrected_original_setup_ktoe),
        "later_provincial_full_ktoe": later_total,
        "published_minus_later_gap_ktoe": PUBLISHED["Biomass"] - later_total,
        "original_before_minus_after_ktoe": float(-bio.correction_change_ktoe),
        "baseline_replication_gap_ktoe": PUBLISHED["Biomass"] - float(bio.original_rerun_before_ktoe),
        "corrected_original_minus_later_gap_ktoe": float(bio.corrected_original_setup_ktoe) - later_total,
        "share_of_published_later_gap_explained_pct": float(
            -100 * bio.correction_change_ktoe / (PUBLISHED["Biomass"] - later_total)
        ),
        "replayed_households": len(replayed),
        "max_old_style_replay_error": float(replayed.replayed_old_style_max_abs_error.max()),
        "baseline_files_hash_unchanged": True,
    }
    (OUTPUT / "validation_and_gap_decomposition.json").write_text(
        json.dumps(decomposition, indent=2), encoding="utf-8"
    )
    print(summary.round(4).to_string(index=False))
    print(components.round(4).to_string(index=False))
    print(json.dumps(decomposition, indent=2))
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.spines.top": False, "axes.spines.right": False})
    bio = summary.set_index("carrier").loc["Biomass"]
    fig, ax = plt.subplots(figsize=(8.3, 4.7), layout="constrained")
    x = np.arange(3)
    values = [bio.published_ktoe, bio.original_rerun_before_ktoe, bio.corrected_original_setup_ktoe]
    bars = ax.bar(x, values, color=["#535b62", "#9b4a31", "#136762"], width=.6)
    ax.bar_label(bars, labels=[f"{v:,.1f}" for v in values], padding=5, fontsize=11)
    ax.set_xticks(x, ["Published 2013", "Original setup\nbefore correction", "Original setup\nwood/pellet corrected"])
    ax.set(ylabel="Biomass final energy (ktoe)", ylim=(0, max(values)*1.16),
           title="2013 biomass consumption · original ITA-DOMES setup")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(OUTPUT / "biomass_2013_before_after.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inventory", "replay", "collect"])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.action == "inventory":
        inventory()
    elif args.action == "replay":
        replay(args.worker, args.workers, args.limit)
    else:
        collect()
