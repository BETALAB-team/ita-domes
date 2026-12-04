"""Matched annual ita-domes cases using one dwelling and survey-derived user profiles."""
import argparse
import copy
from importlib import resources
import json
import logging
from pathlib import Path
import pickle
import random
import time

import numpy as np
import pandas as pd

from funcs.aux_functions import fascia_climatica, regioni
from funcs.datasets import survey_path

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ["heat_am", "heat_pm", "heat_night", "cool_am", "cool_pm", "cool_night"]
APPLIANCES = ["lights", "small", "fridge", "big", "screens", "standby"]
FEATURES = ["members", *BLOCKS, "cool_days", "appliance_kwh"]


def assemble_profiles(source, year):
    """Keep real profiles with comparable, complete user inputs."""
    audit = source / "revised_paper_outputs/appliance_audit"
    common = ["id", "region", "weight", "members", "heat_freq", "cool_freq", *BLOCKS]
    if year == 2013:
        survey = survey_path(2013)
        fields = ["id", "reg", "coef_red", "q_1_1_sq1", "q_3_10", "q_5_7",
                  "q_3_11A", "q_3_11B", "q_3_11C", "q_5_8A", "q_5_8B", "q_5_8C"]
        data = pd.read_csv(survey, sep=";", usecols=fields).rename(columns=dict(zip(fields, common)))
        labels = pd.read_csv(source / "clusters.csv", usecols=["identi", "segment"])
        labels = labels.rename(columns={"identi": "id", "segment": "archetype"})
        labels["archetype"] += 1
        electricity = pd.read_csv(audit / "components_2013.csv")
        electricity = electricity.rename(columns={"fridge_ce": "fridge", "big_ce": "big"})
        no_cooling = data.cool_freq.eq(0)
    else:
        from funcs.io_functions import read_appliances_data, read_istat_data
        from funcs.main_functions import simulate_appliances

        base = source / "output/article_method_2021_20261104"
        fields = ["id", "region", "weight", "nmembers", "heating_frequency", "cooling_frequency",
                  "v3_8a", "v3_8b", "v3_8c", "v5_7a", "v5_7b", "v5_7c", "cooling_inventory_status"]
        data = pd.read_csv(base / "01_inputs/analysis_input_2021.csv", usecols=fields)
        data = data.rename(columns=dict(zip(fields, common + ["inventory"])))
        labels = pd.read_csv(base / "02_probabilities/household_archetypes_2021.csv",
                             usecols=["id", "eligible", "archetype"]).query("eligible").drop(columns="eligible")
        appliance_results = simulate_appliances(read_appliances_data(2021), read_istat_data(2021))
        electricity = appliance_results["end_uses"].reset_index().rename(columns={
            "lighting_kwh": "lights", "small_appliances_kwh": "small",
            "refrigeration_kwh": "fridge", "standby_kwh": "standby"})
        electricity["big"] = electricity[["washing_kwh", "drying_kwh", "dishwashing_kwh"]].sum(axis=1)
        electricity["screens"] = electricity.tv_kwh + electricity.computers_kwh
        no_cooling = data.cool_freq.eq(6) | (data.cool_freq.isna() & data.inventory.eq("absent"))
    data["cool_days"] = data.cool_freq.map({1: 6, 2: 3}).where(~no_cooling, 0)
    data.loc[no_cooling, BLOCKS[3:]] = 0
    electricity["appliance_kwh"] = electricity[APPLIANCES].sum(axis=1, min_count=len(APPLIANCES))
    data = data.merge(labels, on="id", validate="one_to_one").merge(
        electricity[["id", *APPLIANCES, "appliance_kwh"]], on="id", validate="one_to_one")
    valid = (data.members.between(1, 5) & data.heat_freq.isin([1, 2]) & data.cool_days.notna()
             & data[BLOCKS].apply(lambda s: s.between(0, 8)).all(axis=1)
             & data.weight.gt(0) & np.isfinite(data[APPLIANCES + ["weight"]]).all(axis=1))
    return data.loc[valid].copy()


def select_cases(data):
    """Choose one real profile per populated region/archetype/cooling stratum."""
    data = data.assign(cooling_active=data.cool_days.gt(0))
    scale = data[FEATURES].std().replace(0, 1)
    cases = []
    for _, cell in data.groupby(["region", "archetype", "cooling_active"], sort=True):
        center = np.average(cell[FEATURES], axis=0, weights=cell.weight)
        distance = (((cell[FEATURES] - center) / scale) ** 2).sum(axis=1)
        profile = cell.assign(distance=distance).sort_values(["distance", "id"]).iloc[0].copy()
        profile["cell_n"] = len(cell)
        profile["cell_weight"] = cell.weight.sum()
        cases.append(profile)
    result = pd.DataFrame(cases)
    if result[["region", "archetype"]].drop_duplicates().shape[0] != 80:
        raise ValueError("Expected coverage of all 80 region/archetype cells")
    weights = data.groupby("cooling_active").weight.sum()
    if not np.allclose(result.groupby("cooling_active").cell_weight.sum(), weights):
        raise ValueError("The selected profiles must preserve weighted cooling-use shares")
    return result


def reference_building():
    from funcs.io_functions import read_appliances_data, read_envelopes_data, read_istat_data
    from funcs.main_functions import process_building_data, process_HVAC_data, process_users_data, simulate_appliances

    random.seed(10)
    np.random.seed(10)
    survey = read_istat_data(2013, selected_regions=[5], number_of_buildings=1)
    envelopes = read_envelopes_data(survey["selected_buildings"])
    appliances = simulate_appliances(read_appliances_data(2013), survey)
    users = process_users_data(survey, appliances)
    buildings = process_building_data(survey, envelopes, appliances, users, province_by_region={"Veneto": "VE"})
    buildings, _ = process_HVAC_data(survey, buildings, appliances)
    return next(iter(buildings.items()))


def profile_seed(case):
    return 10000 + int(case.region) * 100 + int(case.archetype) * 10 + int(case.cooling_active)


def apply_profile(template, user_template, case, province):
    region = int(case.region)
    seed = profile_seed(case)
    survey = {
        "id": seed, "Fascia_clima": fascia_climatica(region), "q_1_1_sq1": int(case.members),
        "q_3_11A": case.heat_am, "q_3_11B": case.heat_pm, "q_3_11C": case.heat_night,
        "q_3_13_2": 0, "q_3_13_3": 0, "q_3_19_6": 0, "q_3_0": 0,
        "q_5_7": {0: 0, 6: 1, 3: 2}[case.cool_days],
        "q_5_8A": case.cool_am, "q_5_8B": case.cool_pm, "q_5_8C": case.cool_night, "q_5_9": 2,
    }
    user = copy.deepcopy(user_template)
    np.random.seed(seed)
    user.substitute_istat_heatingTSP(survey)
    user.substitute_istat_coolingTSP(survey)
    user.substitute_istat_occupancy(survey, primo_giorno=7)
    user.substitute_istat_appliance({
        "Lights Demand (kWh/y)": case.lights,
        "Little Appliances Demand (kWh/y)": case.small,
        "Refrigerators Demand MOIRAE (kWh/y)": case.fridge,
        "Big Appliances Demand MOIRAE (kWh/y)": case.big,
        "TVs & PCs Demand (kWh/y)": case.screens,
        "Electric Cookings Demand (kWh/y)": 0,
    })
    building = copy.deepcopy(template)
    building["Location"] = {"Regione": regioni[region], "Provincia": province}
    building["General_info"]["Abitanti"] = user.n_px
    building["General_info"]["CoeffRiportoGlobale"] = float(case.cell_weight)
    building["Use_info"] = {"n_px": user.n_px, "people": user.people,
                            "appliances": user.appliances + user.lighting,
                            "schedule_set_heating": user.heatingTSP,
                            "schedule_set_cooling": user.coolingTSP}
    return building


def run(source, weather_dir, output):
    from funcs.io_functions import read_weather_data
    from funcs.main_functions import simulate_hvac
    from resources import user_data

    logging.getLogger().setLevel(logging.CRITICAL)
    output.mkdir(parents=True, exist_ok=False)
    all_cases = {year: select_cases(assemble_profiles(source, year)) for year in (2013, 2021)}
    for year, cases in all_cases.items():
        cases.to_csv(output / f"profiles_{year}.csv", index=False)
    reference_id, template = reference_building()
    with (resources.files(user_data) / "standard_users.pickle").open("rb") as file:
        user_template = pickle.load(file)["Residenziale"]
    metadata = {"reference_id": int(reference_id), "reference_floor_area_m2": float(template["Geometry"]["floor_area"]),
                "runs_per_wave": {str(year): len(cases) for year, cases in all_cases.items()}, "weather_years": {"2013": 2012, "2021": 2020},
                "scope": "Common dwelling and HVAC; one real profile per populated region/archetype/cooling stratum",
                "domain": "Assigned 1–5 member households with frequent heating and frequent or no cooling"}
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for year, weather_year in ((2013, 2012), (2021, 2020)):
        weather = read_weather_data(weather_year, era5_dir=weather_dir)
        annual, monthly = [], []
        for region, cases in all_cases[year].groupby("region", sort=True):
            begin = time.monotonic()
            name = regioni[int(region)]
            province = weather["province_by_region"][name]
            buildings = {int(case.archetype) * 10 + int(case.cooling_active):
                         apply_profile(template, user_template, case, province)
                         for case in cases.itertuples(index=False)}
            results = simulate_hvac(buildings, weather, output_folder=None, model="1C", hourly_results=True)
            for case in cases.itertuples(index=False):
                result = results[int(case.archetype) * 10 + int(case.cooling_active)]
                load = result["TZ sensible load [W]"]
                if len(load) != 8760 or not np.isfinite(load).all():
                    raise ValueError(f"Invalid hourly run for {year}, {name}, A{int(case.archetype)}")
                endpoints = pd.DataFrame({"heating_kwh": load.clip(lower=0) / 1000,
                                          "cooling_kwh": -load.clip(upper=0) / 1000})
                key = dict(survey_year=year, weather_year=weather_year, region=int(region), region_name=name,
                           province=province, archetype=int(case.archetype),
                           cooling_active=bool(case.cooling_active),
                           cell_n=int(case.cell_n), cell_weight=float(case.cell_weight))
                annual.append({**key, "members": int(case.members),
                               "reported_heat_hours": case.heat_am + case.heat_pm + case.heat_night,
                               "appliance_kwh": case.appliance_kwh, **endpoints.sum().to_dict(),
                               "peak_heat_kw": endpoints.heating_kwh.max(), "peak_cool_kw": endpoints.cooling_kwh.max()})
                for month, values in endpoints.groupby(endpoints.index.month).sum().iterrows():
                    monthly.append({**key, "month": int(month), **values.to_dict()})
            pd.DataFrame(annual).to_csv(output / f"annual_{year}.csv", index=False)
            pd.DataFrame(monthly).to_csv(output / f"monthly_{year}.csv", index=False)
            print(f"Completed {year} / {name}: {len(annual)}/{len(all_cases[year])} in {time.monotonic()-begin:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-source", type=Path, required=True, help="Local ISTAT analysis inputs and labels")
    parser.add_argument("--weather-dir", type=Path, default=ROOT / "output/weather/era5")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    run(args.analysis_source, args.weather_dir, args.output)
