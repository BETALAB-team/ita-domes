"""Compare detailed and reduced household inputs on paired dwelling models."""
import argparse
import copy
import json
import logging
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd

from funcs.aux_functions import fascia_climatica
from funcs.he_group_swap import KEYS, THERMAL, YEARS, fractional_heating, group_reference
from funcs.paired_survey_pilot import APPLIANCES, ROOT, apply_profile, assemble_profiles, profile_seed


ELECTRIC_FIELDS = [
    "Lights Demand (kWh/y)", "Little Appliances Demand (kWh/y)",
    "Refrigerators Demand CE (kWh/y)", "Big Appliances Demand CE (kWh/y)",
    "TVs & PCs Demand (kWh/y)", "Standby appliances (kWh/y)",
]
METRICS = ["heating_kwh", "cooling_kwh", "appliance_kwh", "peak_heating_kw", "peak_cooling_kw"]


def eligible_cases(source, year):
    cohort = assemble_profiles(source, year).assign(cooling_active=lambda d: d.cool_days.gt(0))
    reference, heating, electric = group_reference(source, year)
    cohort = cohort.merge(reference[["id", *KEYS]], on=["id", "archetype"], validate="one_to_one")
    return cohort, reference, heating, electric


def sample_cases(source, year):
    cohort, reference, heating, electric = eligible_cases(source, year)
    rng = np.random.default_rng(year)
    cases = []
    for _, cell in cohort.groupby(["region", "dwelling_type", "cooling_active"], sort=True):
        p = cell.weight.to_numpy() / cell.weight.sum()
        cases.append(cell.iloc[rng.choice(len(cell), p=p)].copy())
        cases[-1]["pair_weight"] = cell.weight.sum()
    return pd.DataFrame(cases).sort_values("id"), cohort, reference, heating, electric


def corrected_2013_appliances(cohort, reference, survey):
    from classes.Appliances import annual_cycles_2013

    raw = survey.set_index("id")
    dry = raw.q_8_22
    dish = raw.q_8_26
    difference = (annual_cycles_2013(dry) - 47 * dry) + 1.5 * (annual_cycles_2013(dish) - 47 * dish)
    cohort = cohort.assign(big=cohort.big + cohort.id.map(difference),
                           appliance_kwh=cohort.appliance_kwh + cohort.id.map(difference))
    reference = reference.assign(electricity_annual_kwh=reference.electricity_annual_kwh + reference.id.map(difference))
    electric = reference.groupby("E_group").electricity_annual_kwh.mean().rename("group_appliance_kwh")
    return cohort, reference, electric


def regional_mix(source, year, cohort, sampled):
    donors = cohort.loc[~cohort.id.isin(sampled.id)].copy()
    donors["fridge_gain_basis"] = donors.fridge
    donors["big_gain_basis"] = donors.big
    donors["cooking"] = 0.
    if year == 2013:
        components = pd.read_csv(source / "revised_paper_outputs/appliance_audit/components_2013.csv",
                                 usecols=["id", "fridge_moirae", "big_moirae"])
        cooking = pd.read_csv(source / "results_grins.csv", usecols=["id", "cooking_el_kWh"])
        donors = donors.drop(columns=["fridge_gain_basis", "big_gain_basis", "cooking"]).merge(
            components.rename(columns={"fridge_moirae": "fridge_gain_basis", "big_moirae": "big_gain_basis"}),
            on="id", validate="one_to_one").merge(
            cooking.rename(columns={"cooking_el_kWh": "cooking"}), on="id", validate="one_to_one")
    fields = [*APPLIANCES, "fridge_gain_basis", "big_gain_basis", "cooking", "appliance_kwh", "weight"]
    weighted = donors[fields].mul(donors.weight, axis=0)
    weighted["weight"] = donors.weight
    region = weighted.groupby(donors.region).sum()
    mix = region[[*APPLIANCES, "fridge_gain_basis", "big_gain_basis"]].div(region.appliance_kwh, axis=0)
    mix["cooking_kwh"] = region.cooking / region.weight
    np.testing.assert_allclose(mix[APPLIANCES].sum(axis=1), 1)
    return mix


def match_dwellings(source, cases, legacy):
    cols = ["id", "building_age_midpoint", "dwelling_area_midpoint", "dwelling_type_code_2021"]
    survey = pd.read_csv(source / "output/article_method_2021_20261104/01_inputs/analysis_input_2021.csv",
                         usecols=cols)
    cases = cases.merge(survey, on="id", validate="one_to_one")
    area = legacy.q_2_7_class.map(dict(enumerate([15, 30, 50, 75, 105, 135, 165], 1)))
    vintage = legacy.q_2_4_ric.map(dict(enumerate([2006, 1995, 1985, 1975, 1965, 1955, 1925, 1850, 1850], 1)))
    floor = legacy.q_2_2.map({1: 3, 2: 3, 3: 4, 4: 5})
    strata = {}
    for (region, kind), group in cases.groupby(["region", "dwelling_type_code_2021"]):
        same_kind = legacy.q_2_1.eq(kind) if kind <= 2 else legacy.q_2_1.ge(3) & floor.eq(kind)
        candidates = legacy.index[same_kind & legacy.reg.eq(region) & area.notna() & vintage.notna()]
        values = group[["dwelling_area_midpoint", "building_age_midpoint"]].to_numpy()
        unique, inverse = np.unique(np.nan_to_num(values, nan=-1.), axis=0, return_inverse=True)
        size, age = unique.T
        distances = ((area.loc[candidates].to_numpy()[None, :] - size[:, None]) / 30) ** 2
        vintage_diff = (vintage.loc[candidates].to_numpy()[None, :] - (2021 - age[:, None])) / 20
        distances += np.where(age[:, None] >= 0, vintage_diff**2, 0.)
        strata.update(zip(group.index, candidates.to_numpy()[distances.argmin(axis=1)[inverse]], strict=True))
    return cases.assign(model_id=cases.index.map(strata))


def stock_inputs(survey, model_ids, weather, envelope=None, appliance_data=None):
    from funcs.io_functions import read_appliances_data, read_envelopes_data
    from funcs.main_functions import process_building_data, process_HVAC_data, process_users_data, simulate_appliances

    ids = sorted(set(model_ids))
    survey = {**survey, "istat": survey["istat"].loc[ids].copy(), "selected_buildings": ids}
    if envelope is None:
        envelope = read_envelopes_data(ids)
    if appliance_data is None:
        appliance_data = read_appliances_data(2013)
    appliances = simulate_appliances(appliance_data, survey)
    users = process_users_data(survey, appliances)
    buildings = process_building_data(survey, envelope, appliances, users,
                                      province_by_region=weather["province_by_region"])
    buildings, _ = process_HVAC_data(survey, buildings, appliances)
    return buildings, users, appliances["el_cons"][ELECTRIC_FIELDS].sum(axis=1)


def reduced_appliances(user, share, annual, year):
    user = copy.deepcopy(user)
    user.substitute_istat_appliance({
        "Lights Demand (kWh/y)": annual * share.lights,
        "Little Appliances Demand (kWh/y)": annual * share.small,
        "Refrigerators Demand MOIRAE (kWh/y)": annual * share.fridge_gain_basis,
        "Big Appliances Demand MOIRAE (kWh/y)": annual * share.big_gain_basis,
        "TVs & PCs Demand (kWh/y)": annual * share.screens,
        "Electric Cookings Demand (kWh/y)": share.cooking_kwh,
    })
    return user.appliances if year == 2013 else user.appliances + user.lighting


def save_lookups(reference, heating, electric, output, *, check_existing=False):
    mapping = reference[KEYS + ["H_group", "E_group"]].drop_duplicates().sort_values(KEYS)
    tables = {"he_lookup.csv": mapping.reset_index(drop=True),
              "heating_group_blocks.csv": heating.reset_index(),
              "electricity_group_annual.csv": electric.reset_index()}
    for filename, table in tables.items():
        path = output / filename
        if check_existing and path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
        else:
            table.to_csv(path, index=False)


def reduce_building(base, user, case, share, temperatures, seed, year):
    reduced = copy.deepcopy(base)
    use = reduced["Use_info"]
    target = np.array([case.group_heat_am, case.group_heat_pm, case.group_heat_night])
    use["schedule_set_heating"], hours = fractional_heating(
        user, use["schedule_set_heating"], target, seed, temperatures)
    use["appliances"] = reduced_appliances(user, share, case.group_appliance_kwh, year)
    return reduced, hours


def save_results(rows, weighted_hourly, index, output):
    pairs = pd.DataFrame(rows)
    summary = []
    weights = pairs.pair_weight.to_numpy()
    for metric in METRICS:
        base, reduced = pairs[f"full_{metric}"], pairs[f"reduced_{metric}"]
        error = reduced - base
        pairs[f"error_{metric}"] = error
        averages = np.average(np.stack([base, reduced, error, error.abs(), error**2]),
                              weights=weights, axis=1)
        summary.append([metric, *averages[:4], np.sqrt(averages[4])])
    hourly = pd.DataFrame(weighted_hourly / weights.sum(), index=index, columns=[
        f"{arm}_{outcome}_kw" for arm in ("full", "reduced") for outcome in THERMAL])
    for j, outcome in enumerate(THERMAL):
        columns = [f"{arm}_{outcome}_kw" for arm in ("full", "reduced")]
        np.testing.assert_allclose(hourly[columns].sum(), summary[j][1:3])
        base, reduced = hourly[columns].max()
        summary.append([f"coincident_peak_{outcome}_kw", base, reduced, reduced-base, np.nan, np.nan])
    summary = pd.DataFrame(summary, columns=["metric", "full", "reduced", "bias", "mae", "rmse"])
    summary["bias_pct"] = 100 * summary.bias / summary.full
    pairs.to_csv(output / "paired_results.csv", index=False)
    hourly.to_csv(output / "weighted_hourly.csv", index_label="simulation_hour")
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def simulate_pairs(part, region, year, legacy, buildings, users, mix, weather, stock, index, sensible_only,
                   zone_cache=None, companion=None):
    from funcs.main_functions import simulate_hvac

    pairs = {}
    model_keys = {}
    inputs = []
    for n, case in enumerate(part.itertuples(index=False)):
        template, user = buildings[case.model_id], users[case.model_id]
        province = getattr(case, "province", template["Location"]["Provincia"])
        if year == 2013:
            base = {**template, "Location": {**template["Location"], "Provincia": province}}
            row = legacy["istat"].loc[case.id].copy()
            row["Fascia_clima"] = fascia_climatica(region)
            row[["q_3_11A", "q_3_11B", "q_3_11C"]] = [1, 0, 0]
            probe = copy.deepcopy(user)
            probe.substitute_istat_heatingTSP(row)
            temperatures = np.unique(probe.heatingTSP[probe.heatingTSP > 0])
            seed = case.id
        else:
            base = apply_profile(template, user, case, province)
            temperatures, seed = (10, 21), profile_seed(case)
        reduced, hours = reduce_building(base, user, case, mix.loc[region], temperatures, seed, year)
        pairs[2*n], pairs[2*n+1] = base, reduced
        model_keys[2*n] = model_keys[2*n+1] = case.model_id
        if companion is not None:
            old_mix, _, _ = companion
            extra = 2*len(part) + n
            appliances = reduced_appliances(user, old_mix.loc[region], case.legacy_group_appliance_kwh, year)
            pairs[extra] = {**reduced, "Use_info": {**reduced["Use_info"], "appliances": appliances}}
            model_keys[extra] = case.model_id
        inputs.append(hours)
    results = simulate_hvac(pairs, weather, output_folder=None, model="1C", hourly_results=True,
                            sensible_only=sensible_only, sensible_zone_cache=zone_cache,
                            sensible_model_keys=model_keys,
                            fast_sensible_setup=os.environ.get("ITADOMES_FAST_SENSIBLE") == "1")
    rows = []
    for n, case in enumerate(part.itertuples(index=False)):
        row = {k: getattr(case, k) for k in (
            "id", "model_id", "region", "dwelling_type", "archetype", "cooling_active",
            "H_group", "E_group", "pair_weight")}
        if hasattr(case, "province"):
            row["province"] = case.province
        row.update(full_appliance_kwh=case.electricity_annual_kwh,
                   reduced_appliance_kwh=case.group_appliance_kwh,
                   reduced_heating_hours=inputs[n], floor_area_m2=buildings[case.model_id]["Geometry"]["floor_area"])
        if index is None:
            index = results[2*n].index

        def hourly_load(key):
            load = results[key]["TZ sensible load [W]"] / 1000
            if len(load) != 8760 or not load.index.equals(index) or not np.isfinite(load).all():
                raise ValueError(f"Invalid hourly simulation for {year}, case {case.id}")
            return np.column_stack((load.clip(lower=0), -load.clip(upper=0)))

        def summarize_load(destination, arm, hourly):
            for j, outcome in enumerate(THERMAL):
                destination[f"{arm}_{outcome}_kwh"] = hourly[:, j].sum()
                destination[f"{arm}_peak_{outcome}_kw"] = hourly[:, j].max()

        full_load, reduced_load = hourly_load(2*n), hourly_load(2*n+1)
        for arm_index, (arm, hourly) in enumerate((("full", full_load), ("reduced", reduced_load))):
            stock[:, 2*arm_index:2*arm_index+2] += hourly * case.pair_weight
            summarize_load(row, arm, hourly)
        if companion is not None:
            _, old_stock, old_rows = companion
            old_load = hourly_load(2*len(part) + n)
            old_stock[:, :2] += full_load * case.pair_weight
            old_stock[:, 2:] += old_load * case.pair_weight
            old_row = {**row, "full_appliance_kwh": case.legacy_electricity_annual_kwh,
                       "reduced_appliance_kwh": case.legacy_group_appliance_kwh}
            summarize_load(old_row, "reduced", old_load)
            old_rows.append(old_row)
        rows.append(row)
    return rows, index


def run(source, year, weather_dir, output, sensible_only=False):
    from funcs.io_functions import read_istat_data, read_weather_data

    logging.getLogger().setLevel(logging.CRITICAL)
    random.seed(10)
    np.random.seed(10)
    output.mkdir(parents=True, exist_ok=False)
    cases, cohort, reference, heating, electric = sample_cases(source, year)
    legacy = read_istat_data(2013)
    if year == 2013:
        cohort, reference, electric = corrected_2013_appliances(cohort, reference, legacy["istat"])
        cases = cases.drop(columns=["big", "appliance_kwh"]).merge(
            cohort[["id", "big", "appliance_kwh"]], on="id", validate="one_to_one")
    cases = (cases.assign(model_id=cases.id) if year == 2013 else match_dwellings(source, cases, legacy["istat"]))
    cases = cases.merge(reference[["id", "H_group", "E_group", "electricity_annual_kwh"]],
                        on="id", validate="one_to_one")
    cases = cases.join(heating, on="H_group").join(electric, on="E_group")
    cases["cell_weight"] = cases.pair_weight
    save_lookups(reference, heating, electric, output)
    mix = regional_mix(source, year, cohort, cases)
    mix.to_csv(output / "regional_appliance_mix.csv")
    fields = ["id", "model_id", "region", "dwelling_type", "archetype", "members",
              "cooling_active", "cool_freq", "cool_am", "cool_pm", "cool_night", "pair_weight"]
    reduced_fields = cases[fields].copy()
    reduced_fields["cooling_rooms_code"] = (legacy["istat"].loc[cases.id, "q_5_9"].to_numpy()
                                            if year == 2013 else 2)
    reduced_fields.to_csv(output / "reduced_households.csv", index=False)
    weather = read_weather_data(YEARS[year], era5_dir=weather_dir)
    buildings, users, annual_electricity = stock_inputs(legacy, cases.model_id, weather)
    if year == 2013:
        np.testing.assert_allclose(annual_electricity.loc[cases.id], cases.electricity_annual_kwh)
    print(f"{year}: {len(cases)} pairs across {cases.region.nunique()} regions", flush=True)

    rows = []
    stock = np.zeros((8760, 4))
    index = None
    for region, part in cases.groupby("region", sort=True):
        batch, index = simulate_pairs(part, region, year, legacy, buildings, users, mix,
                                      weather, stock, index, sensible_only, {} if sensible_only else None)
        rows.extend(batch)
        print(f"{year}: {len(rows)}/{len(cases)} pairs complete", flush=True)
    save_results(rows, stock, index, output)
    metadata = {"survey_year": year, "weather_year": YEARS[year], "pairs": len(cases),
                "distinct_models": int(cases.model_id.nunique()), "eligible_households": len(cohort)}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-source", type=Path, required=True)
    parser.add_argument("--year", type=int, choices=YEARS, required=True)
    parser.add_argument("--weather-dir", type=Path, default=ROOT / "output/weather/era5")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensible-only", action="store_true")
    args = parser.parse_args()
    run(args.analysis_source, args.year, args.weather_dir, args.output, args.sensible_only)
