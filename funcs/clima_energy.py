"""Prepare final-energy accounts for the CLIMA regional replication."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from funcs.aux_functions import regioni
from funcs.era5_weather import epw_path
from funcs.reduced_household_full import EXPECTED


EDITIONS = {
    "2013_before": (2013, (2012, 2013, 2014), "2013 before correction", "full_20261110"),
    "2013_after": (2013, (2012, 2013, 2014), "2013 after correction", "corrected_cycles_20261110"),
    "2021": (2021, (2020, 2021, 2022), "2021 survey", "corrected_cycles_20261110"),
}
FUELS = {
    "Electric": "Electricity", "NaturalGas": "Natural gas", "LPG": "LPG", "Biomass": "Biomass",
    "Gasoline": "Gas oil and diesel", "DH": "District heat",
}
USES = {
    "SpaceHeating": "Space heating", "SpaceCooling": "Space cooling",
    "Appliances": "Electrical appliances", "Cooking": "Cooking",
}
GWH_PER_KTOE = 41.868 / 3.6
SURVEY_FUELS = {1: "NaturalGas", 2: "Gasoline", 3: "LPG", 4: "Electric", 5: "Biomass", 6: "Solar"}


def eurostat_balance(cache, years=None):
    codes = {
        "Electric": ["E7000"], "NaturalGas": ["G3000"], "LPG": ["O4630"],
        "Biomass": ["R5110-5150_W6000RI", "R5160"], "Gasoline": ["O4671XR5220B"], "DH": ["H8000"],
    }
    if years is None:
        years = sorted({year for _, weather_years, _, _ in EDITIONS.values() for year in weather_years})
    query = [("lang", "EN"), ("geo", "IT"), ("unit", "KTOE"), ("nrg_bal", "FC_OTH_HH_E")]
    query.extend(("time", str(year)) for year in years)
    query.extend(("siec", code) for products in codes.values() for code in products)
    url = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_bal_c?" + urlencode(query)
    if not cache.exists():
        with urlopen(url, timeout=40) as stream:
            body = json.load(stream)
        cache.write_text(json.dumps({"url": url, "response": body}), encoding="utf-8")
    data = json.loads(cache.read_text(encoding="utf-8"))["response"]
    assert data["id"][-4:] == ["siec", "unit", "geo", "time"]
    products = data["dimension"]["siec"]["category"]["index"]
    periods = data["dimension"]["time"]["category"]["index"]
    values = data["value"]

    def balance(items, year):
        time = periods.get(str(year))
        if time is None:
            return np.nan
        entries = [values.get(str(products[p] * len(periods) + time), np.nan) for p in items]
        return sum(entries)

    return pd.DataFrame({
        fuel: {year: balance(items, year) for year in years}
        for fuel, items in codes.items()
    }).rename_axis("weather_year")


def legacy_systems(survey, ids, parameters):
    from classes.DHW import loadDHW2
    from classes.Impianti11300_v2 import crea_impianti

    selected = survey["istat"].loc[sorted(ids)].copy()
    dhw, inputs = loadDHW2(selected.copy(), parameters["db_dhw"])
    path = Path(__file__).resolve().parents[1] / "resources/HVAC_data/Impianti.xlsx"
    systems = crea_impianti({"istat": selected}, path, inputs)
    systems["dhw_useful"] = dhw.Qw_UNI11300
    systems["eta"] = systems[["emissione", "distribuzione", "regolazione", "generazione"]].prod(axis=1)
    for key, fuel_field, hp_field in (("heat", "Fuel", "PDC"), ("dhw", "Fuel acs", "PDC acs")):
        systems[f"{key}_fuel"] = systems[fuel_field].fillna("None")
        systems[f"{key}_hp"] = systems[hp_field].fillna("").str.contains("PDC aria|PDC acqua falda|PDC terreno")
    systems["region"] = selected.reg
    return systems[["region", "eta", "heat_fuel", "heat_hp", "dhw_useful", "dhw_fuel", "dhw_hp"]]


def cooking_inputs(survey, year, parameters):
    """Use common cooking powers and operating-hour assumptions for both surveys."""
    stove = {1: "NaturalGas", 2: "Electric", 3: "LPG", 4: "Biomass"}
    hours = {1: 9, 2: 5, 3: 2.5, 4: 1, 5: .5}
    results = pd.DataFrame(0., index=survey.index, columns=list(stove.values()))
    db = parameters["db_cookings"]
    hob_fuel, hob_freq, oven_fuel, oven_freq = (
        ("q_8_30", "q_8_31", "q_8_33", "q_8_34") if year == 2013
        else ("v7_24", "v7_26", "v7_29", "v7_30")
    )
    for fuel in results:
        hob_hours = survey[hob_freq].map(hours).fillna(0).where(survey[hob_fuel].map(stove).eq(fuel), 0)
        oven_hours = survey[oven_freq].map(hours).fillna(0).where(survey[oven_fuel].map(stove).eq(fuel), 0)
        hob = float(db.iloc[0 if fuel == "Electric" else 2, 0])
        oven = float(db.iloc[1 if fuel == "Electric" else 5, 0])
        results[fuel] = 47 * (hob_hours * hob + oven_hours * oven)
    return results


def static_inputs(paired, year, surveys, systems, parameters):
    survey = surveys[year].loc[paired.index]
    systems_for_pairs = systems.loc[paired.model_id].set_axis(paired.index)
    inputs = systems_for_pairs.copy()
    cooking = cooking_inputs(survey, year, parameters)
    if year == 2021:
        inputs["dhw_useful"] = inputs.dhw_useful.where(survey.v2_5.ne(2), 0)
        for use, field, hp_field in (("heat", "fonte_risc_prev", "ho_pompa_risc"),
                                    ("dhw", "fonte_acqua_prev", "ho_pompa_acqua")):
            fuel = f"{use}_fuel"
            inputs[fuel] = survey[field].map(SURVEY_FUELS).fillna(inputs[fuel])
            # Keep the matched system efficiency if its carrier matches.
            # Otherwise take the median 2013 efficiency for the reported carrier.
            switch = inputs[fuel].ne(systems_for_pairs[fuel])
            medians = systems.groupby(fuel).eta.median()
            inputs[f"{use}_eta"] = inputs.eta.where(~switch, inputs[fuel].map(medians).fillna(inputs.eta))
            inputs[f"{use}_hp"] = survey[hp_field].eq(1)
    for use in ("heat", "dhw"):
        eta = inputs.get(f"{use}_eta", inputs.eta)
        assert np.isfinite(eta).all() and eta.gt(0).all()
        cop = np.where(inputs[f"{use}_fuel"].eq("Electric") & inputs[f"{use}_hp"], 3.2, 1)
        inputs[f"{use}_factor"] = 1 / (eta * cop)
    return inputs, cooking


def aggregate(pairs, static, cooking, target_weights, arm):
    weights = pairs.pair_weight * pairs.region.map(target_weights / pairs.groupby("region").pair_weight.sum())
    np.testing.assert_allclose(weights.groupby(pairs.region).sum().sort_index(), target_weights.sort_index())
    heat = pairs[f"{arm}_heating_kwh"] * static.heat_factor
    dhw = static.dhw_useful * static.dhw_factor
    # The 1C accounting uses the ita-domes nominal EER for the sensible load.
    cooling = pairs[f"{arm}_cooling_kwh"] / 2.2
    appliance = pairs[f"{arm}_appliance_kwh"]
    ledger = pd.DataFrame({"SpaceHeating": heat, "SpaceCooling": cooling, "Appliances": appliance,
                           "Cooking": cooking.sum(axis=1), "DHW": dhw})
    for fuel in FUELS:
        ledger[fuel] = heat.where(static.heat_fuel.eq(fuel), 0) + dhw.where(static.dhw_fuel.eq(fuel), 0)
        if fuel in cooking:
            ledger[fuel] += cooking[fuel]
    ledger["Electric"] += appliance + cooling
    ledger["Other"] = ledger[[*USES, "DHW"]].sum(axis=1) - ledger[list(FUELS)].sum(axis=1)
    regional = ledger.mul(weights, axis=0).groupby(pairs.region).sum() / 1e6
    regional.insert(0, "households", weights.groupby(pairs.region).sum())
    regional.insert(0, "region_name", regional.index.map(regioni))
    assert regional.shape[0] == 20 and regional["Other"].min() > -1e-6
    return regional.reset_index()


def weather_run(work, paired_root, key, weather_year, province_weather=False):
    survey, years, _, archive = EDITIONS[key]
    if weather_year == years[0] and not province_weather:
        return paired_root / archive / str(survey)
    return work / key / str(weather_year)


def province_heating(pairs, reported, hdd):
    fields = ["full_reported_heat_am_hours", "full_reported_heat_pm_hours", "full_reported_heat_night_hours"]
    detail = pairs[["province", "region", "pair_weight", "reduced_heating_hours",
                    "full_heating_kwh", "reduced_heating_kwh"]].copy()
    detail["full_reported_heating_hours"] = reported.loc[pairs.index, fields].sum(axis=1, min_count=3)
    metrics = ["full_reported_heating_hours", "reduced_heating_hours", "full_heating_kwh", "reduced_heating_kwh"]
    assert np.isfinite(detail[metrics]).all().all()
    weights = detail.groupby(["province", "region"]).pair_weight.sum()
    average = detail[metrics].mul(detail.pair_weight, axis=0).groupby([detail.province, detail.region]).sum()
    average = average.div(weights, axis=0).join(weights).reset_index()
    average["pairs"] = average.province.map(detail.province.value_counts())
    average["hdd18"] = average.province.map(hdd)
    return average


def heating_degree_days(weather_dir, weather_year, province):
    path = epw_path(weather_dir, weather_year, province)
    dry_bulb = pd.read_csv(path, header=None, skiprows=8, usecols=[6])[6]
    assert len(dry_bulb) == 8760 and np.isfinite(dry_bulb).all()
    return (18 - dry_bulb).clip(lower=0).sum() / 24


def prepare(work, paired_root, inputs_only=False, province_weather=False,
            province_weather_dir=Path("output/weather/era5_provinces_adjusted")):
    from funcs.io_functions import read_appliances_data, read_istat_data

    work.mkdir(parents=True, exist_ok=True)
    archived = {}
    for key, (year, years, _, _) in EDITIONS.items():
        archived[key] = pd.read_csv(weather_run(work, paired_root, key, years[0]) / "paired_results.csv",
                                    index_col="id").sort_index()
        assert len(archived[key]) == EXPECTED[year] and archived[key].index.is_unique
    raw = {year: read_istat_data(year) for year in (2013, 2021)}
    surveys = {year: d["istat"] for year, d in raw.items()}
    parameters = read_appliances_data(2013)
    weights = {2013: surveys[2013].groupby("reg").coef_red.sum(),
               2021: surveys[2021].groupby("reg").PESO.sum()}
    model_ids = set(archived["2013_after"].model_id) | set(archived["2021"].model_id)
    cache = work / "matched_systems.csv"
    if not cache.exists():
        systems = legacy_systems(raw[2013], model_ids, parameters)
        systems.to_csv(cache)
    else:
        systems = pd.read_csv(cache, index_col=0, keep_default_na=False)
    assert set(systems.index) == model_ids
    eurostat_balance(work / "eurostat_raw.json").to_csv(work / "benchmark_ktoe.csv")
    if inputs_only:
        return
    regional, provincial, hdd = [], [], {}
    reported = None
    if province_weather:
        reported = pd.read_csv(paired_root / "corrected_cycles_20261110/all_eligible_paired_results.csv")
    for key, (year, years, _, _) in EDITIONS.items():
        base = archived[key]
        static, cooking = static_inputs(base, year, surveys, systems, parameters)
        if province_weather:
            survey_hours = reported.loc[reported.survey_year.eq(year)].set_index("id")
            assigned = pd.read_csv(work / f"province_assignments_{year}.csv", index_col="id", keep_default_na=False)
        for weather_year in years:
            path = weather_run(work, paired_root, key, weather_year, province_weather)
            pairs = pd.read_csv(path / "paired_results.csv", index_col="id",
                                keep_default_na=not province_weather).sort_index()
            pd.testing.assert_frame_equal(pairs[["model_id", "region", "H_group", "E_group"]],
                                          base[["model_id", "region", "H_group", "E_group"]])
            np.testing.assert_allclose(pairs.pair_weight, base.pair_weight)
            if province_weather:
                pd.testing.assert_series_equal(pairs.province, assigned.loc[pairs.index, "province"])
                if weather_year not in hdd:
                    hdd[weather_year] = {code: heating_degree_days(province_weather_dir, weather_year, code)
                                         for code in pairs.province.unique()}
                diagnostic = province_heating(pairs, survey_hours, hdd[weather_year])
                provincial.append(diagnostic.assign(edition=key, survey_year=year, weather_year=weather_year))
            for arm in ("full", "reduced"):
                summary = aggregate(pairs, static, cooking, weights[year], arm)
                regional.append(summary.assign(edition=key, survey_year=year, weather_year=weather_year, approach=arm))
    pd.concat(regional, ignore_index=True).to_csv(work / "regional_final_energy_gwh.csv", index=False)
    if provincial:
        pd.concat(provincial, ignore_index=True).to_csv(work / "province_heating_diagnostics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--paired-root", type=Path, default=Path("output/reduced_household"))
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument("--province-weather", action="store_true")
    parser.add_argument("--province-weather-dir", type=Path, default=Path("output/weather/era5_provinces_adjusted"))
    args = parser.parse_args()
    prepare(args.work, args.paired_root, args.inputs_only, args.province_weather, args.province_weather_dir)
