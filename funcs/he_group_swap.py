"""Replay the paired survey pilot with only H/E group inputs substituted."""
import argparse
import copy
from importlib import resources
import logging
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from funcs.datasets import survey_path

from funcs.paired_survey_pilot import ROOT, apply_profile, profile_seed, reference_building, regioni


YEARS = {2013: 2012, 2021: 2020}
KEYS = ["location", "dwelling_type", "archetype"]
HEAT_BLOCKS = ["heat_am", "heat_pm", "heat_night"]
THERMAL = ["heating", "cooling"]


def archive_2013(source):
    heat = ["q_3_11A", "q_3_11B", "q_3_11C"]
    raw = pd.read_csv(survey_path(2013),
                      sep=";", usecols=["id", "q_2_1", "rip", *heat])
    raw = raw.rename(columns=dict(zip(heat, HEAT_BLOCKS)))
    labels = pd.read_csv(source / "clusters.csv", usecols=["identi", "segment"])
    labels = labels.rename(columns={"identi": "id"}).assign(archetype=lambda d: d.segment + 1)
    data = raw.merge(labels[["id", "archetype"]], on="id", validate="one_to_one")
    data["location"] = data.rip.map(dict(enumerate(
        ["North West", "North East", "Central", "South and Islands"], 1)))
    data["dwelling_type"] = data.q_2_1.map(dict(enumerate(
        ["Single Family House", "Multi Family House", "Apartment in Small Building",
         "Apartment in Medium Building", "Apartment in Large Building"], 1)))
    electricity = pd.read_csv(source / "results_grins.csv", usecols=["id", "appliances_el_kWh"])
    data = data.merge(electricity, on="id", validate="one_to_one").rename(
        columns={"appliances_el_kWh": "electricity_annual_kwh"})
    lookup = pd.read_csv(source / "output/claim_checked_article/00_context/archetype_extension"
                         / "published_appendix_A_group_lookup.csv").rename(columns={
        "published_location": "location", "published_dwelling_type": "dwelling_type",
        "user_archetype_id": "archetype", "heating_group": "H_group", "electricity_group": "E_group"})
    benchmarks = pd.read_csv(source / "output/temporal_extension_2013_2021_20261104"
                             / "00_baseline/published_benchmarks.csv")
    heating = benchmarks.query("kind == 'heating' and metric == 'mean'").set_index("group").value
    electric = benchmarks.query("kind == 'electricity' and metric == 'mean'").set_index("group").value
    return data, lookup, heating, electric


def archive_2021(source):
    heat = ["v3_8a", "v3_8b", "v3_8c"]
    base = source / "output/article_method_2021_20261104/03_energy/analysis_households_2021.csv"
    data = pd.read_csv(base, usecols=["id", *KEYS, "electricity_annual_kwh",
                                     "heating_daily_hours", *heat])
    data = data.rename(columns=dict(zip(heat, HEAT_BLOCKS)))
    compact = source / "output/article_method_2021_revision_20261104/03_energy_candidates"
    lookup = pd.read_csv(compact / "appendix_A_compact_long.csv")
    heating = pd.read_csv(compact / "H_selected_group_summary.csv").set_index("group")["mean"]
    electric = pd.read_csv(compact / "E_selected_group_summary.csv").set_index("group")["mean"]
    return data, lookup, heating, electric


def group_reference(source, year):
    data, lookup, heating, electric = (archive_2013 if year == 2013 else archive_2021)(source)
    if len(lookup) != 80 or set(lookup.H_group) != set(heating.index) or set(lookup.E_group) != set(electric.index):
        raise ValueError(f"Incomplete H/E reference for {year}")
    data = data.merge(lookup[KEYS + ["H_group", "E_group"]], on=KEYS, validate="many_to_one")
    valid = data[HEAT_BLOCKS].apply(lambda col: col.between(0, 8)).all(axis=1)
    valid &= data[HEAT_BLOCKS].sum(axis=1).gt(0)
    if year == 2021:
        valid &= data.heating_daily_hours.notna()
    block_means = data.loc[valid].groupby("H_group")[HEAT_BLOCKS].mean()
    target = block_means.div(block_means.sum(axis=1), axis=0).mul(heating, axis=0)
    if target.isna().any().any() or target.gt(8).any().any():
        raise ValueError(f"Invalid block-hour targets for {year}")

    blocks = target.add_prefix("group_").assign(target_hours=heating)
    return data, blocks, electric.rename("group_appliance_kwh")


def group_profiles(source, pilot, year):
    data, blocks, electric = group_reference(source, year)
    cases = pd.read_csv(pilot / f"profiles_{year}.csv")
    cases = cases.merge(data[["id", *KEYS, "H_group", "E_group", "electricity_annual_kwh"]],
                        on=["id", "archetype"], how="left", validate="one_to_one")
    if cases[["H_group", "E_group"]].isna().any().any():
        raise ValueError(f"Pilot cases without an H/E group for {year}")
    np.testing.assert_allclose(cases.appliance_kwh, cases.electricity_annual_kwh)
    if not cases.appliance_kwh.gt(0).all():
        raise ValueError("Appliance totals must be positive for proportional scaling")
    cases = cases.join(blocks, on="H_group").join(electric, on="E_group")
    return cases, blocks


def fractional_heating(user, baseline_schedule, target, seed, temperatures):
    schedule = baseline_schedule.copy().reshape(365, 24)
    season = (schedule > 0).any(axis=1)
    n_days = season.sum()
    # Preserve the fractional block means by alternating adjacent whole-hour
    # counts across the active days. Use the baseline seed for placement.
    phase = np.random.default_rng(seed).random(3)
    cumulative = np.floor(np.arange(n_days + 1)[:, None] * target + phase).astype(int)
    hours = np.diff(cumulative, axis=0)
    patterns, day_pattern = np.unique(hours, axis=0, return_inverse=True)
    setback, active = temperatures
    schedules = np.stack([setback + (active - setback) * user.create_prof(*block, seed) for block in patterns])
    schedule[season] = schedules[day_pattern]
    achieved = hours.sum() / n_days
    if abs(achieved - sum(target)) > 3 / n_days:
        raise ValueError("H-group schedule missed its on-hour target")
    return schedule.ravel(), achieved


def swap_inputs(template, user_template, case, province):
    baseline = apply_profile(template, user_template, case, province)
    substituted = copy.deepcopy(baseline)
    target = np.array([case.group_heat_am, case.group_heat_pm, case.group_heat_night])
    usage = substituted["Use_info"]
    usage["schedule_set_heating"], achieved = fractional_heating(
        user_template, usage["schedule_set_heating"], target, profile_seed(case), (10, 21))
    substituted["Use_info"]["appliances"] *= case.group_appliance_kwh / case.appliance_kwh
    return baseline, substituted, achieved


def summarize(pilot, output):
    rows = []
    metrics = ["heating_kwh", "cooling_kwh", "appliance_kwh", "peak_heating_kw", "peak_cooling_kw"]
    case_key = ["region", "archetype", "cooling_active"]
    for year in YEARS:
        pairs = pd.read_csv(output / f"annual_{year}.csv").set_index(case_key).sort_index()
        original = pd.read_csv(pilot / f"annual_{year}.csv").set_index(case_key).sort_index()
        original = original.rename(columns={"peak_heat_kw": "peak_heating_kw", "peak_cool_kw": "peak_cooling_kw"})
        if not pairs.index.is_unique or not pairs.index.equals(original.index):
            raise ValueError(f"Pair coverage differs from the baseline for {year}")
        np.testing.assert_allclose(pairs.cell_weight, original.cell_weight)
        np.testing.assert_allclose(pairs[[f"base_{m}" for m in metrics]], original[metrics], atol=1e-8)
        annual = {}
        for metric in metrics:
            base = pairs[f"base_{metric}"]
            group = pairs[f"group_{metric}"]
            annual[metric] = np.average(
                np.stack([base, group, abs(group - base)]), weights=pairs.cell_weight, axis=1)
        rows.extend([year, metric, *means] for metric, means in annual.items())
        hourly = pd.read_csv(output / f"weighted_hourly_{year}.csv")
        for outcome in THERMAL:
            values = hourly[[f"{arm}_{outcome}_kw" for arm in ("base", "group")]]
            np.testing.assert_allclose(values.sum(), annual[f"{outcome}_kwh"][:2])
            rows.append([year, f"coincident_peak_{outcome}_kw", *values.max(), np.nan])
    summary = pd.DataFrame(rows, columns=["year", "metric", "baseline", "group", "paired_mean_absolute_change"])
    summary["change"] = summary.group - summary.baseline
    summary["change_pct"] = 100 * summary.change / summary.baseline
    summary.to_csv(output / "summary.csv", index=False)
    return summary


def run(source, pilot, weather_dir, output):
    from funcs.io_functions import read_weather_data
    from funcs.main_functions import simulate_hvac
    from resources import user_data

    logging.getLogger().setLevel(logging.CRITICAL)
    output.mkdir(parents=True, exist_ok=False)
    year_inputs = {year: group_profiles(source, pilot, year) for year in YEARS}
    _, template = reference_building()
    with (resources.files(user_data) / "standard_users.pickle").open("rb") as file:
        user_template = pickle.load(file)["Residenziale"]

    for year, weather_year in YEARS.items():
        cases, blocks = year_inputs[year]
        blocks.to_csv(output / f"heating_groups_{year}.csv")
        weather = read_weather_data(weather_year, era5_dir=weather_dir)
        annual = []
        stock = np.zeros((8760, 4))
        index = None
        for region, regional in cases.groupby("region", sort=True):
            name = regioni[region]
            province = weather["province_by_region"][name]
            pairs = list(regional.itertuples(index=False))
            buildings = {}
            achieved_hours = []
            for n, case in enumerate(pairs):
                baseline, substituted, achieved = swap_inputs(template, user_template, case, province)
                buildings[2*n], buildings[2*n+1] = baseline, substituted
                achieved_hours.append(achieved)
            result = simulate_hvac(buildings, weather, output_folder=None, model="1C", hourly_results=True)
            for n, case in enumerate(pairs):
                row = {key: getattr(case, key) for key in (
                    "region", "archetype", "cooling_active", "cell_weight", "H_group", "E_group")}
                row["base_heat_hours"] = case.heat_am + case.heat_pm + case.heat_night
                row["group_heat_hours"] = achieved_hours[n]
                row["base_appliance_kwh"] = case.appliance_kwh
                row["group_appliance_kwh"] = case.group_appliance_kwh
                for i, arm in enumerate(("base", "group")):
                    load = result[2*n+i]["TZ sensible load [W]"] / 1000
                    if index is None:
                        index = load.index
                    if len(load) != 8760 or not load.index.equals(index) or not np.isfinite(load).all():
                        raise ValueError(f"Invalid hourly result for {year}, {name}, pair {n}, {arm}")
                    hourly = np.column_stack((load.clip(lower=0), -load.clip(upper=0)))
                    stock[:, 2*i:2*i+2] += hourly * case.cell_weight
                    for j, outcome in enumerate(THERMAL):
                        row[f"{arm}_{outcome}_kwh"] = hourly[:, j].sum()
                        row[f"{arm}_peak_{outcome}_kw"] = hourly[:, j].max()
                annual.append(row)
            pd.DataFrame(annual).to_csv(output / f"annual_{year}.csv", index=False)
            print(f"{year} {name}: {len(annual)}/{len(cases)} paired cases complete", flush=True)
        stock /= cases.cell_weight.sum()
        pd.DataFrame(stock, index=index, columns=[
            f"{arm}_{outcome}_kw" for arm in ("base", "group") for outcome in THERMAL
        ]).to_csv(output / f"weighted_hourly_{year}.csv", index_label="simulation_hour")
    print(summarize(pilot, output).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-source", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--weather-dir", type=Path, default=ROOT / "output/weather/era5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.analysis_source, args.pilot, args.weather_dir, args.output)
