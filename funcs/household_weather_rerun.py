"""Hourly weather reruns for the published and corrected 2013 household stocks.

Each geometry is prepared once with the native EUReCA builder. ISO solar gains
are recalculated with each weather file before solving all 8760 hourly balances.
The quantity-class calibration supplies fixed HOURLY biomass dispatch schedules.
No annual biomass coefficient is used.
"""
import argparse
import gc
import gzip
import json
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.datasets import dataset_directory
from funcs.datasets import survey_path
from funcs.biomass_audit_2013 import ORIGINAL, UNIT, CSV_OPTIONS, sha256, PUBLISHED
from funcs.native_hourly_replay import replay_native, weather_prepared

ROOT = Path(__file__).resolve().parents[1]
SOURCE = dataset_directory() / "survey_analysis"
OUTPUT = ROOT / "output/hourly_weather_rerun_20261118"
YEARS = tuple(range(2010, 2026))
FUELS = ("Electric", "NaturalGas", "LPG", "Biomass", "Gasoline", "DH")


def save_json(data, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # Windows readers can briefly deny deletion while polling a status file.
    # Keep the atomic replacement and retry that transient sharing conflict.
    for attempt in range(100):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if os.name != "nt" or getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 99:
                raise
            time.sleep(.05)


def prepare():
    from funcs.io_functions import read_appliances_data, read_istat_data
    from classes.Appliances import loadAppliances_CE, annual_cycles_2013
    from funcs.he_group_swap import group_reference
    from funcs.annual_appliance_stock import a2013, appliance_rates, delta

    OUTPUT.mkdir(parents=True, exist_ok=True)
    complete = OUTPUT / "prepared_2013.json"
    if complete.exists():
        return
    survey = read_istat_data(2013)
    raw = survey["istat"].sort_index()
    parameters = read_appliances_data(2013)
    corrected, _ = loadAppliances_CE(raw.copy(), parameters["db_appliances"])
    native_totals = pd.read_csv(ORIGINAL / "native_households_2013.csv", index_col="id", **CSV_OPTIONS)
    sentinel_savings = (47*raw.q_8_22-annual_cycles_2013(raw.q_8_22)) + 1.5*(47*raw.q_8_26-annual_cycles_2013(raw.q_8_26))
    corrected_total = native_totals.appliances_el_kWh - sentinel_savings
    controls = pd.read_csv(ROOT / "output/annual_appliance_stock_2010_2025/electricity_2013_full_survey_regions.csv", index_col="region")
    np.testing.assert_allclose((corrected_total*raw.coef_red).groupby(raw.reg).sum()/1e6,
                               controls.full_survey_electric_appliances_gwh, atol=1e-6)
    cycles = a2013(raw, parameters)
    rates = appliance_rates()
    reference, blocks, electric = group_reference(SOURCE, 2013)
    groups = reference.set_index("id")[["H_group", "E_group"]].reindex(raw.index)
    missing = groups.isna().any(axis=1)
    for col in groups:
        mode = groups[col].groupby([raw.reg, raw.q_2_1]).transform(
            lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        groups[col] = groups[col].fillna(mode).fillna(groups[col].mode().iloc[0])
    groups = groups.join(blocks, on="H_group")
    groups["original_E_kwh"] = groups.E_group.map(electric)
    groups["groups_imputed"] = missing
    for year in YEARS:
        change = delta(cycles, rates.loc[year]).sum(axis=1)
        groups[f"full_app_{year}"] = corrected_total + change
        groups[f"big_{year}"] = corrected.big_appliances_demand + change
        means = groups[f"full_app_{year}"].groupby(groups.E_group).mean()
        groups[f"he_app_{year}"] = groups.E_group.map(means)
    groups.to_csv(OUTPUT / "archetypes_and_appliances_2013.csv", index_label="id")
    seen = set()
    folder = OUTPUT / "source_2013"
    folder.mkdir(exist_ok=True)
    records = 0
    for path in sorted((ORIGINAL / "blocks").glob("*.pickle")):
        with path.open("rb") as stream:
            houses, appliances = pickle.load(stream)
        partition = {}
        for key, house in houses.items():
            code = house["Location"]["Provincia"]
            partition.setdefault(code, []).append((key, house, appliances.loc[key]))
        for code, members in partition.items():
            with (folder / f"{code}.pickle").open("ab" if code in seen else "wb") as stream:
                pickle.dump(members, stream, protocol=pickle.HIGHEST_PROTOCOL)
            seen.add(code)
            records += len(members)
        del houses, appliances, partition
        gc.collect()
        print("Prepared 2013 households", records, flush=True)
    assert records == 20000 and len(seen) == 110
    setup = json.loads((ORIGINAL / "setup.json").read_text())
    save_json({"records": records, "provinces": sorted(seen), "years": YEARS,
               "original_30_provinces": setup["replaced_from_CTI"]["2013"],
               "groups_imputed": int(missing.sum()),
               "original_native_sha256": sha256(ORIGINAL / "native_households_2013.csv"),
               "published_table_sha256": sha256(ORIGINAL / "table_3_check.csv"),
               "method": "Native geometry, hourly thermal and humidity solution for each weather; frozen hourly quantity-based secondary dispatch."}, complete)


def read_chunks(path):
    compressed = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if compressed.exists() else open
    with opener(compressed if compressed.exists() else path, "rb") as stream:
        while True:
            try:
                yield from pickle.load(stream)
            except EOFError:
                return


def annual_weather(province):
    """Cache native WeatherFile objects without changing their preprocessing."""
    from eureca_building.weather import WeatherFile
    weather = {}
    for year in YEARS:
        folder = OUTPUT / "weather" / str(year)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{province}.pickle.gz"
        if path.exists():
            with gzip.open(path, "rb") as stream:
                weather[year] = pickle.load(stream)
        else:
            plain = folder / f"{province}.pickle"
            if plain.exists():
                with plain.open("rb") as stream:
                    weather[year] = pickle.load(stream)
            else:
                weather[year] = WeatherFile(str(ROOT / f"output/weather/era5_provinces_adjusted/{year}/{province}_{year}_ERA5.epw"),
                    year=2023, time_steps=1, azimuth_subdivisions=8, height_subdivisions=4)
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            with gzip.open(temporary, "wb", compresslevel=1) as stream:
                pickle.dump(weather[year], stream, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(path)
    return weather


def compact_weather_memory(weathers, source):
    """Release reporting-only tables while retaining exact simulation arrays."""
    flat = True
    for key, house, appliances in read_chunks(source):
        for surface in house["Surfaces"]["Outdoor"]:
            if surface["type"] in ("roof", "ext_wall", "extwall", "wall") and surface["area"] > 1e-4:
                angle = 90. - float(surface["inclination"])
                flat &= abs(angle) < 1e-8 or abs(angle-90.) < 1e-8
    for weather in weathers.values():
        weather.hourly_data = {name: np.array(values, copy=True) for name, values in weather.hourly_data.items()}
        weather.__dict__.pop("_epw_hourly_data", None)
        weather.__dict__.pop("_solar_position", None)
        if flat:
            weather.hourly_data_irradiances = {
                az: {height: arrays for height, arrays in planes.items() if height in (0, 90)}
                for az, planes in weather.hourly_data_irradiances.items()}
    gc.collect()


def input_factor(services, properties, fuels_pci, *, dhw=False, original=False):
    prefix = "dhw_" if dhw else ""
    fuel = services[prefix + "heating_fuel"]
    efficiency = np.prod([services[prefix+"eff_"+term] for term in ("emission", "regulation", "distribution", "generation")])
    factor = 1. / efficiency
    if fuel == "NaturalGas":
        factor *= 1.05 * properties.loc["NaturalGas", "Density"] * properties.loc["NaturalGas", "LHV"] / 3.6 / fuels_pci["Natural Gas"]
    elif fuel == "Gasoline":
        factor *= properties.loc["Gasoline", "LHV"] / 3.6 / properties.loc["Gasoline", "Density"] / fuels_pci["Gasoline"]
    elif fuel == "LPG":
        factor *= properties.loc["LPG", "LHV"] / 3.6 / fuels_pci["LPG"]
    elif fuel == "Biomass":
        wood = "Wood" in services["biomass"]
        if original:
            factor *= (properties.loc["Wood", "LHV"]+properties.loc["Pellets", "LHV"])/3.6/fuels_pci["Wood"] if wood else 0.
        else:
            key = "Wood" if wood else "Pellets"
            factor *= properties.loc[key, "LHV"] / 3.6 / fuels_pci[key]
    elif fuel == "Electric":
        cop = 3.2 if any(kind in services[prefix+"PDC"] for kind in ("PDC aria", "PDC acqua falda", "PDC terreno")) else 1.
        factor /= 1000*cop
    elif fuel == "DH":
        factor /= 1000
    else:
        factor = 0.
    return fuel, float(factor)


def annual_carriers(sensible, latent, dhw_wh, services, properties, fuels_pci,
                    before, app, original, biomass_config=None, conversion=None):
    result = {fuel: 0. for fuel in FUELS}
    result["Electric"] = app + before.cooking_el_kWh + before.cooling_el_kWh + before.ahu_el_kWh
    result["NaturalGas"] = before.cooking_gas_kWh
    result["LPG"] = before.cooking_gpl_kWh
    result["Biomass"] = before.cooking_biomass_kWh
    useful = np.maximum(sensible, 0.)
    wood = pellet = np.zeros(8760)
    if biomass_config is not None:
        wood = useful * biomass_config["wood_fraction"]
        pellet = useful * biomass_config["pellet_fraction"]
    primary = useful - wood - pellet + 2*np.maximum(latent, 0.)
    if primary.min() < -1e-7:
        raise ValueError("Negative primary heating")
    fuel, factor = (conversion[0] if conversion is not None else
                    input_factor(services, properties, fuels_pci, original=original))
    if fuel in result:
        result[fuel] += float(primary.sum()*factor)
    water_fuel, water_factor = (conversion[1] if conversion is not None else
                    input_factor(services, properties, fuels_pci, dhw=True, original=original))
    if water_fuel in result:
        result[water_fuel] += dhw_wh*water_factor
    if biomass_config is not None:
        for name, heat, pci_name in (("wood", wood, "Wood"), ("pellet", pellet, "Pellets")):
            coefficient = biomass_config.get(name+"_input_factor")
            if coefficient is None:
                coefficient = properties.loc[pci_name, "LHV"]/3.6/biomass_config[name+"_efficiency"]/fuels_pci[pci_name]
            result["Biomass"] += heat.sum()*coefficient
    return result, useful, wood, pellet, primary


def work_2013(province, limit=0, experiment=None):
    from classes.EndUse import User, appliance_profile_weights
    from funcs import main_functions
    from funcs.main_functions import simulate_hvac
    from funcs.sensible_1c import prepare_zone
    from funcs.he_group_swap import fractional_heating
    from funcs.secondary_biomass_2013 import configure_household, reference_inputs
    from funcs.biomass_quantity_2013 import quantity_configuration
    from eureca_building.config import CONFIG
    from eureca_building.fluids_properties import fuels_pci, air_properties
    from eureca_building.domestic_hot_water import DomesticHotWater
    from eureca_building.schedule_properties import domestic_hot_water_prop
    from eureca_building.weather import WeatherFile

    logging.getLogger().setLevel(logging.CRITICAL)
    main_functions.pg = iter
    started = time.perf_counter()
    manifest_path = OUTPUT / "prepared_2013.json"
    manifest = (json.loads(manifest_path.read_text()) if manifest_path.exists() else
                {"original_30_provinces": json.loads((ORIGINAL / "setup.json").read_text())["replaced_from_CTI"]["2013"]})
    if not limit and not manifest_path.exists():
        raise ValueError("Complete stock preparation before production runs")
    dest = experiment.folder if experiment is not None else OUTPUT / ("probe_2013" if limit else "2013")
    dest.mkdir(exist_ok=True)
    target = dest / f"{province}.csv"
    if target.exists() and (dest / f"{province}.json").exists() and not limit:
        print("Already completed", province, flush=True)
        return
    raw = pd.read_csv(survey_path(2013), sep=";", index_col="id")
    groups = pd.read_csv(OUTPUT / "archetypes_and_appliances_2013.csv", index_col="id")
    before = pd.read_csv(ORIGINAL / "native_households_2013.csv", index_col="id", **CSV_OPTIONS)
    base_quantity = pd.read_csv(ROOT / "output/biomass_correction_2013_20261118/households_2013_after.csv", index_col="id", **CSV_OPTIONS)
    prior_quantity = pd.read_csv(ROOT / "output/secondary_biomass_2013_20261118/households_2013_secondary_biomass.csv", index_col="id", **CSV_OPTIONS)
    quantity_audit = pd.read_csv(ROOT / "output/biomass_quantity_2013_20261118/household_quantity_calibration.csv", index_col="id", **CSV_OPTIONS)
    quantity_audit = quantity_audit.loc[quantity_audit.scenario.eq("quantity_interval")]
    properties = pd.read_excel(ROOT / "resources/conversion_factors/Fuels.xlsx", sheet_name="Properties", index_col=0)
    references = reference_inputs(raw)
    assignments = pd.read_csv(ROOT / "output/biomass_correction_2013_20261118/original_household_assignments.csv",
                              usecols=["id","province"], index_col="id", **CSV_OPTIONS)
    ids = assignments.index[assignments.province.eq(province)]
    raw = raw.loc[ids].copy()
    groups = groups.loc[ids].copy()
    before = before.loc[ids].copy()
    base_quantity = base_quantity.loc[ids].copy()
    prior_quantity = prior_quantity.loc[ids].copy()
    quantity_audit = quantity_audit.loc[quantity_audit.index.intersection(ids)].copy()
    del assignments
    gc.collect()
    with (ORIGINAL / "2013" / f"{province}.pickle").open("rb") as stream:
        calibration_weather = pickle.load(stream)
    fallback = province not in manifest["original_30_provinces"]
    weathers = annual_weather(province)
    compact_weather_memory(weathers, OUTPUT / "source_2013" / f"{province}.pickle")
    if fallback:
        with (ROOT / "output/clima_hindcast_20261111/cti_weather/2001" / f"{province}.pickle").open("rb") as stream:
            cti = pickle.load(stream)
    else:
        cti = None
    print("Loaded all annual weather files", province, f"seconds={time.perf_counter()-started:.1f}", flush=True)
    profile = appliance_profile_weights()
    rows = []
    validation = []
    fitted_quantities = []
    hourly = {}
    run_years = YEARS if experiment is None else experiment.years
    for year in (() if experiment is not None else YEARS):
        for model in ("2013 original", "2013 corrected"):
            for arm in ("full", "reduced"):
                for scenario in ("provincial", "era5_30"):
                    hourly[year, model, arm, scenario] = np.zeros((8760, 4))
    count = 0
    for key, house, appliances in read_chunks(OUTPUT / "source_2013" / f"{province}.pickle"):
        count += 1
        if limit and count > limit:
            break
        if experiment is not None and hasattr(experiment,"skip_house") and experiment.skip_house(key):
            continue
        original_usage = house["Use_info"]
        services = house["Building_services"]
        group = groups.loc[key]
        native_before = before.loc[key]
        original_total = native_before.appliances_el_kWh
        he_usage = {**original_usage}
        if np.any(np.asarray(original_usage["schedule_set_heating"]) >= 21.):
            he_usage["schedule_set_heating"], _ = fractional_heating(
                User(str(key)), original_usage["schedule_set_heating"],
                group[["group_heat_am", "group_heat_pm", "group_heat_night"]].to_numpy(dtype=float), key, (10, 21))
        he_usage["appliances"] = original_usage["appliances"] * group.original_E_kwh/original_total

        def observe(zone_key, zone, reference_weather, default_sigma, native_house):
            prepared_original = prepare_zone(zone, calibration_weather, CONFIG, air_properties["specific_heat"], default_sigma)
            q, latent = replay_native(prepared_original, original_usage, calibration_weather, CONFIG, zone._volume)
            water = DomesticHotWater("validation", calculation_method="Number of occupants", n_of_occupants=original_usage["n_px"])
            _, water_load = water.get_dhw_yearly_mass_flow_rate(house["Geometry"]["floor_area"], 1, calibration_weather)
            target_water_temperature = domestic_hot_water_prop["target temperature [°C]"]
            dhw_per_degree = water_load.sum()/(target_water_temperature-calibration_weather.general_data["average_out_air_db_temperature"])
            conversions = {original: (input_factor(services, properties, fuels_pci, original=original),
                input_factor(services, properties, fuels_pci, dhw=True, original=original)) for original in (True,False)}
            expected, *_ = annual_carriers(q, latent, water_load.sum(), services, properties, fuels_pci,
                                           native_before, original_total, True)
            native_fields = {"Electric": ["appliances_el_kWh", "cooking_el_kWh", "heating_el_kWh", "cooling_el_kWh", "ahu_el_kWh"],
                             "NaturalGas": ["heating_gas_kWh", "cooking_gas_kWh"], "LPG": ["heating_gpl_kWh", "cooking_gpl_kWh"],
                             "Biomass": ["heating_biomass_kWh", "cooking_biomass_kWh"], "Gasoline": ["heating_gasoline_kWh"], "DH": ["heating_dh_kWh"]}
            observed = pd.Series({f: native_before[fields].sum() for f, fields in native_fields.items()})
            np.testing.assert_allclose(pd.Series(expected).reindex(observed.index), observed, rtol=1e-8, atol=1e-5,
                                       err_msg=f"Native published-method replay differs for household {key}")
            validation.append({"id": key, "max_native_carrier_error_kwh": float(np.max(np.abs(pd.Series(expected)-observed)))})
            biomass = None
            if key in quantity_audit.index:
                prior, _ = configure_household(raw.loc[key], house, references)
                # Infer the operating schedule once using the complete corrected
                # 2013 input set. Reuse this hourly schedule in subsequent climates.
                calibration_usage = {**original_usage, "appliances": original_usage["appliances"] + profile*1000*.1*(
                    group["big_2013"]-appliances["Big Appliances Demand MOIRAE (kWh/y)"])}
                corrected_reference, _ = replay_native(prepared_original, calibration_usage, calibration_weather, CONFIG, zone._volume)
                corrected_reference = np.maximum(corrected_reference, 0.)
                corrected_prior = base_quantity.loc[key].copy()
                for fuel, pci_name in (("wood", "Wood"), ("pellet", "Pellets")):
                    corrected_prior[f"heating_{fuel}_kg"] += np.dot(corrected_reference, prior[f"{fuel}_fraction"])/prior[f"{fuel}_efficiency"]/fuels_pci[pci_name]
                biomass, audit = quantity_configuration(raw.loc[key], house, corrected_reference, prior,
                    base_quantity.loc[key], corrected_prior, fuels_pci, properties, "quantity_interval")
                fitted_quantities.append({"id": key, **audit, "calibration_weather": "Original native 2013", "corrected_appliance_gains": True})
                for name, pci_name in (("wood","Wood"),("pellet","Pellets")):
                    biomass[name+"_input_factor"] = properties.loc[pci_name,"LHV"]/3.6/biomass[name+"_efficiency"]/fuels_pci[pci_name]
            if experiment is not None and hasattr(experiment,"sweep_2013"):
                experiment.sweep_2013(key,zone,prepared_original,weathers,cti,fallback,original_usage,he_usage,
                    group,native_before,appliances,water_load,dhw_per_degree,target_water_temperature,conversions,biomass)
                return
            # Recalculate ISO solar gains in every weather file. Geometry, users and
            # equipment remain the same. The annual balances below are hourly solves.
            typical_prepared = None
            original_typical = {}
            for year in run_years:
                weather_year = year if experiment is None else experiment.weather_year(year)
                weather_options = [("provincial", weathers[weather_year])]
                if fallback:
                    weather_options.append(("era5_30", cti))
                for scenario, weather in weather_options:
                    if experiment is not None and not experiment.weather_needed(scenario, fallback):
                        continue
                    if scenario == "era5_30" and typical_prepared is not None:
                        prepared = typical_prepared
                    else:
                        prepared = weather_prepared(prepared_original, zone, weather)
                        if scenario == "era5_30":
                            typical_prepared = prepared
                    if count == 1:
                        zone.calculate_zone_loads_ISO13790(weather)
                        native_prepared = prepare_zone(zone, weather, CONFIG, air_properties["specific_heat"], default_sigma)
                        np.testing.assert_allclose(prepared[3], native_prepared[3], rtol=1e-12, atol=1e-6)
                    water_wh = dhw_per_degree*(target_water_temperature-weather.general_data["average_out_air_db_temperature"])
                    for model in (("2013 original", "2013 corrected") if experiment is None else (experiment.model,)):
                        corrected = model == "2013 corrected"
                        full_app = group[f"full_app_{year}"] if corrected else original_total
                        gain = original_usage["appliances"]
                        if corrected:
                            gain = gain + profile * 1000*.1*(group[f"big_{year}"]-appliances["Big Appliances Demand MOIRAE (kWh/y)"])
                        if experiment is not None:
                            full_app, gain, experiment_he_app = experiment.appliances_2013(key, year, group, original_usage, appliances)
                        for arm in (("full", "reduced") if experiment is None else (experiment.arm,)):
                            use = {**(original_usage if arm == "full" else he_usage)}
                            app = full_app if arm == "full" else (group[f"he_app_{year}"] if corrected else group.original_E_kwh)
                            if experiment is not None and arm == "reduced":
                                app = experiment_he_app
                            use["appliances"] = gain if arm == "full" else gain * app/full_app
                            if experiment is None and not corrected and scenario == "era5_30" and arm in original_typical:
                                energies, heat, wood, pellet, primary = original_typical[arm]
                            else:
                                sensible, humidity = replay_native(prepared, use, weather, CONFIG, zone._volume)
                                energies, heat, wood, pellet, primary = annual_carriers(
                                    sensible, humidity, water_wh, services, properties, fuels_pci,
                                    native_before, app, not corrected, biomass if corrected else None, conversions[not corrected])
                                if not corrected and scenario == "era5_30":
                                    original_typical[arm] = energies, heat, wood, pellet, primary
                                if experiment is not None:
                                    experiment.record_2013(year, key, energies, app, use, water_wh, water_load,
                                        native_before, conversions[not corrected], wood, pellet, primary, biomass if corrected else None,
                                        native_before.coeff)
                            destinations = (scenario, "era5_30") if scenario == "provincial" and not fallback else (scenario,)
                            for name in destinations:
                                if experiment is not None and name != experiment.scenario:
                                    continue
                                rows.append({"id": key, "model": model, "weather_year": year, "scenario": name,
                                    "approach": arm, "province": province, "region": int(raw.at[key, "reg"]),
                                    "weight": native_before.coeff, "H_group": group.H_group, "E_group": group.E_group,
                                    "groups_imputed": group.groups_imputed, "useful_heating_kwh": heat.sum()/1000,
                                    "secondary_wood_useful_kwh": wood.sum()/1000, "secondary_pellet_useful_kwh": pellet.sum()/1000,
                                    "appliance_kwh": app, **energies})
                                if experiment is None:
                                    hourly[year, model, arm, name] += np.column_stack((heat, wood, pellet, primary))/1000*native_before.coeff
            if count == 1:
                zone.calculate_zone_loads_ISO13790(calibration_weather)

        if limit and count == 2:
            import cProfile
            profiler = cProfile.Profile()
            profiler.enable()
        simulate_hvac({key: house}, {"eureca_class": {province: calibration_weather}}, output_folder=None,
                      model="1C", hourly_results=True, sensible_only=True, fast_sensible_setup=True,
                      prepared_zone_observer=observe)
        if limit and count == 2:
            profiler.disable()
            profiler.dump_stats(str(dest / f"{province}_performance.pstats"))
        if count % 20 == 0:
            print("RUN", province, count, f"seconds={time.perf_counter()-started:.1f}", flush=True)
    if experiment is not None and hasattr(experiment,"finish_province"):
        experiment.finish_province(province)
        return
    frame = pd.DataFrame(rows)
    temporary = target.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(target)
    pd.DataFrame(validation).to_csv(dest / f"{province}_native_validation.csv", index=False)
    if fitted_quantities:
        pd.DataFrame(fitted_quantities).to_csv(dest / f"{province}_quantity_calibration.csv", index=False)
    if experiment is None:
        np.savez_compressed(dest / f"{province}_hourly.npz", **{
            f"{year}_{model.replace(' ', '_')}_{arm}_{scenario}": values
            for (year, model, arm, scenario), values in hourly.items()})
    else:
        experiment.save_monthly(province, int(frame.id.nunique()))
    save_json({"province": province, "records": int(frame.id.nunique()), "annual_rows": len(frame),
               "weather_years": YEARS if experiment is None else sorted({experiment.weather_year(y) for y in run_years}),
               **({} if experiment is None else {"report_years":list(run_years),"assumption_controls":experiment.config}),
               "hourly_biomass_dispatch": True, "native_validation_households": len(validation),
               "seconds": time.perf_counter()-started}, dest / f"{province}.json")
    print("COMPLETED", province, frame.id.nunique(), f"seconds={time.perf_counter()-started:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "work"])
    parser.add_argument("--provinces", nargs="+")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        codes = args.provinces or json.loads((OUTPUT / "prepared_2013.json").read_text())["provinces"]
        for code in codes[args.worker::args.workers]:
            work_2013(code, args.limit)
