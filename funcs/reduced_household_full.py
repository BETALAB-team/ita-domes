"""Run the paired H/E test on every eligible household with regional checkpoints."""
import argparse
from hashlib import sha256
from importlib import resources
import json
import logging
import os
from pathlib import Path
import pickle
import random

import numpy as np
import pandas as pd

from funcs.aux_functions import regioni
from funcs.he_group_swap import YEARS
from funcs.paired_survey_pilot import APPLIANCES, ROOT
from funcs.reduced_household import (
    corrected_2013_appliances, eligible_cases, match_dwellings, regional_mix, save_lookups,
    save_results, simulate_pairs, stock_inputs,
)


EXPECTED = {2013: 14547, 2021: 42231}


def stage_envelopes(cases, directory):
    from resources import envelope_data

    directory.mkdir(exist_ok=True)
    marker = directory / "complete"
    if marker.exists():
        return
    model_regions = cases[["model_id", "region"]].drop_duplicates().set_index("model_id").region.to_dict()
    paths = {region: directory / f"{region:02}.pkl" for region in cases.region.unique()}
    for path in paths.values():
        path.write_bytes(b"")
    for section in range(1, 6):
        with (resources.files(envelope_data) / f"envelopes_{section}.pickle").open("rb") as stream:
            models = pickle.load(stream)
        by_region = {}
        for model_id, envelope in models.items():
            region = model_regions.get(model_id)
            if region is not None:
                by_region.setdefault(region, {})[model_id] = envelope
        for region, envelopes in by_region.items():
            with paths[region].open("ab") as stream:
                pickle.dump(envelopes, stream, protocol=pickle.HIGHEST_PROTOCOL)
        del by_region, models
    marker.touch()


def load_envelopes(path, ids):
    envelopes = {}
    with path.open("rb") as stream:
        while stream.peek(1):
            envelopes.update(pickle.load(stream))
    if set(envelopes) != set(ids):
        raise ValueError(f"Envelope cache does not match the intended models at {path}")
    return envelopes


def run_region(part, region, year, legacy, mix, weather_dir, envelope_dir, appliance_data,
               weather_year=None, province_sites=None, companion=None, prepared_weather=False):
    from funcs.io_functions import read_era5_weather
    if os.environ.get("ITADOMES_FAST_SENSIBLE") == "1":
        from funcs import main_functions
        main_functions.pg = iter

    random.seed(10 + region)
    np.random.seed(10 + region)
    weather = read_era5_weather(weather_dir, weather_year or YEARS[year], False,
                                regions=[regioni[region]], province_sites=province_sites,
                                prepared_classes=prepared_weather)
    envelopes = load_envelopes(envelope_dir / f"{region:02}.pkl", part.model_id.unique())
    zone_cache = {}
    stock = np.zeros((8760, 4))
    rows = []
    index = None
    if year == 2021:
        buildings, users, _ = stock_inputs(legacy, part.model_id, weather, envelopes, appliance_data)
    groups = ([group for _, group in part.groupby("province")]
              if year == 2021 and province_sites is not None else [part])
    for group in groups:
        for start in range(0, len(group), 96):
            batch = group.iloc[start:start+96]
            if year == 2013:
                buildings, users, annual = stock_inputs(legacy, batch.model_id, weather, envelopes, appliance_data)
                np.testing.assert_allclose(annual.loc[batch.id], batch.appliance_kwh)
            batch_rows, index = simulate_pairs(batch, region, year, legacy, buildings, users, mix,
                                              weather, stock, index, True, zone_cache, companion)
            rows.extend(batch_rows)
            if year == 2013:
                zone_cache.clear()
        zone_cache.clear()
    rows.sort(key=lambda row: row["id"])
    return rows, stock, index


def run(source, year, weather_dir, pilot, output, weather_year=None, legacy_cycles=False,
        province_assignments=None, province_sites=None, legacy_output=None, prepared_weather=False):
    from funcs.io_functions import read_appliances_data, read_istat_data

    logging.getLogger().setLevel(logging.CRITICAL)
    weather_year = weather_year or YEARS[year]
    if legacy_cycles and year != 2013:
        raise ValueError("Legacy dryer and dishwasher coding applies to the 2013 survey")
    if legacy_output is not None and (year != 2013 or legacy_cycles or legacy_output.resolve() == output.resolve()):
        raise ValueError("A companion legacy output requires a separate path and a corrected 2013 run")
    if (province_assignments is None) != (province_sites is None):
        raise ValueError("Province assignments and the province site catalogue must be provided together")
    if prepared_weather and province_sites is None:
        raise ValueError("Prepared weather requires a province site catalogue")
    output.mkdir(parents=True, exist_ok=True)
    settings = {"survey_year": year, "weather_year": weather_year, "legacy_cycles": legacy_cycles}
    if province_assignments is not None:
        settings["province_assignments"] = sha256(province_assignments.read_bytes()).hexdigest()
        settings["province_sites"] = sha256(province_sites.read_bytes()).hexdigest()
        settings["weather_manifest"] = sha256((weather_dir / f"manifest_{weather_year}.json").read_bytes()).hexdigest()
    if prepared_weather:
        settings["prepared_weather"] = True
    if legacy_output is not None:
        settings["companion_legacy"] = str(legacy_output.resolve())
    settings_path = output / "run_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Run settings differ from existing checkpoints in {output}")
    if not settings_path.exists():
        previous = output / "metadata.json"
        if previous.exists() and json.loads(previous.read_text(encoding="utf-8"))["weather_year"] != weather_year:
            raise ValueError(f"Weather year differs from the archived results in {output}")
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    cases, reference, heating, electric = eligible_cases(source, year)
    if len(cases) != EXPECTED[year] or not cases.id.is_unique:
        raise ValueError(f"Expected {EXPECTED[year]} unique eligible households for {year}")
    legacy = read_istat_data(2013)
    if legacy_output is not None:
        legacy_output.mkdir(parents=True, exist_ok=True)
        old_reference, old_electric = reference, electric
        old_mix = pd.read_csv(pilot / "2013/regional_appliance_mix.csv", index_col="region")
        save_lookups(old_reference, heating, old_electric, legacy_output, check_existing=True)
        old_mix_path = legacy_output / "regional_appliance_mix.csv"
        if old_mix_path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(old_mix_path, index_col="region"), old_mix)
        else:
            old_mix.to_csv(old_mix_path)
    if year == 2013 and not legacy_cycles:
        cases, reference, electric = corrected_2013_appliances(cases, reference, legacy["istat"])
        sampled = pd.read_csv(pilot / "2013/reduced_households.csv", usecols=["id"])
        mix = regional_mix(source, year, cases, sampled)
    else:
        mix = pd.read_csv(pilot / str(year) / "regional_appliance_mix.csv", index_col="region")
        if legacy_cycles:
            # The household appliance model now computes corrected CE totals.
            # Use those for the stock check and keep the archived electricity lookup for the paired run.
            corrected, _, _ = corrected_2013_appliances(cases, reference, legacy["istat"])
            cases["appliance_kwh"] = corrected.appliance_kwh
    cases = (cases.assign(model_id=cases.id) if year == 2013 else match_dwellings(source, cases, legacy["istat"]))
    cases = cases.merge(reference[["id", "H_group", "E_group", "electricity_annual_kwh"]],
                        on="id", validate="one_to_one")
    cases = cases.join(heating, on="H_group").join(electric, on="E_group").sort_values("id")
    cases["cell_weight"] = cases["pair_weight"] = cases.weight
    if legacy_output is not None:
        cases["legacy_electricity_annual_kwh"] = cases.id.map(old_reference.set_index("id").electricity_annual_kwh)
        cases["legacy_group_appliance_kwh"] = cases.E_group.map(old_electric)
        assert np.isfinite(cases[["legacy_electricity_annual_kwh", "legacy_group_appliance_kwh"]]).all().all()
    if province_assignments is not None:
        from funcs.era5_weather import read_sites

        assigned = pd.read_csv(province_assignments, keep_default_na=False).set_index("id")
        if set(cases.id) != set(assigned.index) or not assigned.index.is_unique:
            raise ValueError("Province assignments do not cover the paired cohort")
        sites = {site["province"]: site["region"] for site in read_sites(province_sites)}
        cases["province"] = cases.id.map(assigned.province)
        if not cases.province.map(sites).eq(cases.region.map(regioni)).all():
            raise ValueError("A weather province falls outside its household's region")
    np.testing.assert_allclose(mix[APPLIANCES].sum(axis=1), 1)
    save_lookups(reference, heating, electric, output, check_existing=True)
    mix_path = output / "regional_appliance_mix.csv"
    if mix_path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(mix_path, index_col="region"), mix)
    else:
        mix.to_csv(mix_path)
    fields = ["id", "model_id", "region", "dwelling_type", "archetype", "members",
              "cooling_active", "cool_freq", "cool_am", "cool_pm", "cool_night", "pair_weight"]
    reduced = cases[fields].reset_index(drop=True)
    if province_assignments is not None:
        reduced["province"] = cases.province.to_numpy()
    reduced["cooling_rooms_code"] = (legacy["istat"].loc[cases.id, "q_5_9"].to_numpy()
                                     if year == 2013 else 2)
    reduced_path = output / "reduced_households.csv"
    if reduced_path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(reduced_path, keep_default_na=province_assignments is None,
                                                   na_values=[""]),
                                      reduced, check_dtype=False)
    else:
        reduced.to_csv(reduced_path, index=False)
    if legacy_output is not None:
        reduced.to_csv(legacy_output / "reduced_households.csv", index=False)
        old_checkpoints = legacy_output / "regions"
        old_checkpoints.mkdir(exist_ok=True)
        old_rows = []
        old_stock = np.zeros((8760, 4))
    envelope_dir = output / "envelopes"
    stage_envelopes(cases, envelope_dir)
    appliance_data = read_appliances_data(2013)
    checkpoints = output / "regions"
    checkpoints.mkdir(exist_ok=True)
    all_rows = []
    stock = np.zeros((8760, 4))
    for region, part in cases.groupby("region", sort=True):
        key = checkpoints / f"{region:02}"
        path, hours_path, marker = (key.with_suffix(s) for s in (".csv", ".npz", ".done"))
        companion = None
        if legacy_output is not None:
            companion = old_mix, np.zeros((8760, 4)), []
            old_key = old_checkpoints / key.name
            old_path, old_hours = old_key.with_suffix(".csv"), old_key.with_suffix(".npz")
        if marker.exists():
            rows = pd.read_csv(path, keep_default_na=province_assignments is None).to_dict("records")
            with np.load(hours_path) as state:
                region_stock = state["stock"]
                index = pd.DatetimeIndex(state["time"])
            if companion is not None:
                companion[2].extend(pd.read_csv(old_path, keep_default_na=province_assignments is None).to_dict("records"))
                with np.load(old_hours) as state:
                    companion[1][:] = state["stock"]
        else:
            rows, region_stock, index = run_region(part, region, year, legacy, mix, weather_dir,
                                                  envelope_dir, appliance_data, weather_year, province_sites, companion,
                                                  prepared_weather)
            pd.DataFrame(rows).to_csv(path, index=False)
            np.savez(hours_path, stock=region_stock, time=index.to_numpy())
            if companion is not None:
                pd.DataFrame(companion[2]).to_csv(old_path, index=False)
                np.savez(old_hours, stock=companion[1])
            marker.touch()
        if [row["id"] for row in rows] != part.id.tolist() or not np.isfinite(region_stock).all():
            raise ValueError(f"Invalid checkpoint for {year}, region {region}")
        all_rows.extend(rows)
        stock += region_stock
        if companion is not None:
            if [row["id"] for row in companion[2]] != part.id.tolist() or not np.isfinite(companion[1]).all():
                raise ValueError(f"Invalid companion checkpoint for {year}, region {region}")
            old_rows.extend(companion[2])
            old_stock += companion[1]
        print(f"{year} {regioni[region]}: {len(all_rows):,}/{len(cases):,} pairs complete", flush=True)
    if len(all_rows) != EXPECTED[year]:
        raise ValueError(f"Incomplete results for {year}")
    save_results(all_rows, stock, index, output)
    metadata = {"survey_year": year, "weather_year": weather_year, "pairs": len(cases),
                "distinct_models": int(cases.model_id.nunique()),
                "regional_mix": "corrected CE 2013" if year == 2013 and not legacy_cycles else "frozen pilot"}
    if province_assignments is not None:
        metadata["weather_provinces"] = int(cases.province.nunique())
    if legacy_output is not None:
        save_results(old_rows, old_stock, index, legacy_output)
        (legacy_output / "metadata.json").write_text(json.dumps({**metadata, "regional_mix": "frozen pilot"}, indent=2),
                                                    encoding="utf-8")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-source", type=Path, required=True)
    parser.add_argument("--year", type=int, choices=YEARS, required=True)
    parser.add_argument("--weather-year", type=int, help="ERA5 weather year, independent of the survey wave")
    parser.add_argument("--legacy-appliance-cycles", action="store_true", help="Use the archived 2013 electricity lookup and mix")
    parser.add_argument("--legacy-output", type=Path, help="Also solve the 2013 legacy case using the shared full simulation")
    parser.add_argument("--weather-dir", type=Path, default=ROOT / "output/weather/era5")
    parser.add_argument("--province-assignments", type=Path)
    parser.add_argument("--province-sites", type=Path)
    parser.add_argument("--prepared-weather", action="store_true", help="Read archived province weather classes")
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.analysis_source, args.year, args.weather_dir, args.pilot, args.output,
        args.weather_year, args.legacy_appliance_cycles, args.province_assignments, args.province_sites,
        args.legacy_output, args.prepared_weather)
