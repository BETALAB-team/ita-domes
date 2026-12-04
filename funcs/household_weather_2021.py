"""Prepare and replay the complete 2021 stock with coupled corrected inputs."""
import argparse
import gc
import json
import logging
import pickle
import time

import numpy as np
import pandas as pd

from funcs.household_weather_rerun import ROOT, SOURCE, OUTPUT, YEARS, FUELS, CSV_OPTIONS, save_json, read_chunks, annual_weather, compact_weather_memory


def prepare():
    from types import SimpleNamespace
    from classes.EndUse import User
    from funcs import main_functions
    from funcs.io_functions import read_istat_data, read_appliances_data
    from funcs.stock_2021 import (dwelling_inputs, service_inputs, archetype_inputs, operating_hours,
                                 seasonal_operation, build_envelopes)
    from funcs.appliance_profiles_2021 import estimate_appliances_2021, end_use_inputs
    from funcs.annual_appliance_stock import a2021, appliance_rates, delta
    from funcs.aux_functions import fascia_climatica, regioni

    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "prepared_2021.json").exists():
        return
    raw = read_istat_data(2021)["istat"].sort_index()
    params = read_appliances_data(2021)
    inputs = dwelling_inputs(raw)
    systems, cooking = service_inputs(raw, inputs.floor_area_m2, params)
    appliances = estimate_appliances_2021(raw, params)
    groups, original_reduced = archetype_inputs(SOURCE, raw, appliances)
    gains = end_use_inputs(appliances)
    gains["Electric Cookings Demand (kWh/y)"] = cooking.Electric
    native = pd.concat([pd.read_csv(ROOT / f"output/native_2021/2021/households_{r:02}.csv", **CSV_OPTIONS)
                        for r in range(1, 21)], ignore_index=True).set_index("id").sort_index()
    pd.testing.assert_index_equal(native.index, raw.index)
    np.testing.assert_allclose(native.weight, raw.PESO, atol=1e-8)
    identity = groups[["H_group", "E_group", "groups_imputed", "group_heat_am", "group_heat_pm", "group_heat_night"]].copy()
    identity["province"] = native.province
    cycles = a2021(raw, params)
    rates = appliance_rates()
    component_cols = appliances.columns.drop("appliances_el_kWh")

    def gain_kwh(components):
        return (components.lighting_kwh + components.small_appliances_kwh + components.refrigeration_kwh
                + .1*(components.washing_kwh+components.drying_kwh+components.dishwashing_kwh)
                + components.tv_kwh + components.computers_kwh + .5*cooking.Electric)

    for year in YEARS:
        changes = delta(cycles, rates.loc[year])
        new = appliances.copy()
        new["washing_kwh"] += changes.washer
        new["dishwashing_kwh"] += changes.dishwasher
        new["appliances_el_kWh"] = new[component_cols].sum(axis=1)
        sums = new[component_cols].mul(raw.PESO, axis=0).groupby(raw.reg).sum()
        shares = sums.div(sums.sum(axis=1), axis=0)
        ratio = new.appliances_el_kWh.mul(raw.PESO).groupby(raw.reg).sum() / appliances.appliances_el_kWh.mul(raw.PESO).groupby(raw.reg).sum()
        target = original_reduced.appliances_el_kWh * raw.reg.map(ratio)
        he = shares.loc[raw.reg].set_axis(raw.index).mul(target, axis=0)
        identity[f"full_app_{year}"] = new.appliances_el_kWh
        identity[f"full_gain_{year}"] = gain_kwh(new)
        identity[f"he_app_{year}"] = target
        identity[f"he_gain_{year}"] = gain_kwh(he)
    identity.to_csv(OUTPUT / "archetypes_and_appliances_2021.csv", index_label="id")
    systems.to_csv(OUTPUT / "systems_2021.csv", index_label="id")
    cooking.to_csv(OUTPUT / "cooking_2021.csv", index_label="id")
    # Match the original regional imputation before partitioning by province.
    hour_frames = []
    specifications = [("heat", ["v3_8a", "v3_8b", "v3_8c"], "v3_7", "v3_0"),
                      ("aux", ["v3_12a", "v3_12b", "v3_12c"], "v3_11", "v3_10_new"),
                      ("cool", ["v5_7a", "v5_7b", "v5_7c"], "v5_6", "v5_0"),
                      ("cool_aux", ["v5_10a", "v5_10b", "v5_10c"], "v5_9", "v5_8_new")]
    folder = OUTPUT / "source_2021"
    folder.mkdir(exist_ok=True)
    seen = set()
    count = 0
    for region, region_data in raw.groupby("reg"):
        hours = pd.DataFrame(index=region_data.index)
        for name, fields, frequency, equipment in specifications:
            values = operating_hours(region_data, fields, region_data[frequency], region_data[equipment].notna())
            hours[[name+str(i) for i in range(3)]] = values
        hour_frames.append(hours)
        climate = fascia_climatica(region)
        for start in range(0, len(region_data), 96):
            batch = region_data.iloc[start:start+96]
            users = {}
            for key, row in batch.iterrows():
                user = User(str(key))
                user.substitute_istat_occupancy({"q_1_1_sq1": row.ncomp_mfr}, primo_giorno=pd.Timestamp(2021, 1, 1).weekday()+1)
                user.substitute_istat_appliance(gains.loc[key])
                schedules = {}
                for name, _, frequency, _ in specifications:
                    schedules[name] = seasonal_operation(user, hours.loc[key, [name+str(i) for i in range(3)]].to_numpy(dtype=float),
                        row[frequency], user.periodi_raff[climate] if name.startswith("cool") else user.periodi_risc[climate],
                        key+97 if name in ("aux", "cool_aux") else key, cooling=name.startswith("cool"))
                winter = np.repeat(np.r_[np.ones(user.periodi_risc[climate][0]),
                    np.zeros(user.periodi_risc[climate][1]-user.periodi_risc[climate][0]),
                    np.ones(365-user.periodi_risc[climate][1])], 24)
                setback = 18. if row.v3_9a == 1 or row.v3_9b == 1 else 10.
                user.heatingTSP = np.where(schedules["heat"] | schedules["aux"], 21., setback*winter*(row.v3_0>0)*(row.v3_7!=6))
                user.coolingTSP = np.minimum(np.where(schedules["cool"], 25. if row.v5_0 == 1 else 26., 40.),
                                             np.where(schedules["cool_aux"], 25. if row.v5_8_new == 1 else 26., 40.))
                users[key] = user
            env = build_envelopes(inputs.loc[batch.index])
            houses = main_functions.process_building_data({"istat": inputs.loc[batch.index].copy()}, env,
                {"DHW": SimpleNamespace(Qw_UNI11300=systems.dhw_useful_kwh)}, users,
                province_by_region={regioni[region]: native.loc[batch.index[0], "province"]})
            partition = {}
            for key, house in houses.items():
                physical, system = inputs.loc[key], systems.loc[key]
                code = native.at[key, "province"]
                house["Location"]["Provincia"] = code
                house["Construction"].update(U_win=physical.window_u, g_win=physical.window_g, frame_factor=0.)
                house["Use_info"]["appliances"] = users[key].appliances+users[key].lighting
                hvac = {"heat_emission_temp": 55., "heat_emission_conv_frac": system.emitter_convective,
                    "cool_emission_temp": 12., "cooling system": "PDC aria", "heating_fuel": system.heat_fuel,
                    "dhw_heating_fuel": system.dhw_fuel, "PDC": "", "dhw_PDC": "", "biomass": "Wood"}
                hvac.update({prefix+"eff_"+term: 1. for prefix in ("", "dhw_") for term in ("emission", "regulation", "distribution", "generation")})
                house["Building_services"].update(hvac)
                partition.setdefault(code, []).append((key, house, None))
            for code, members in partition.items():
                with (folder / f"{code}.pickle").open("ab" if code in seen else "wb") as stream:
                    pickle.dump(members, stream, protocol=pickle.HIGHEST_PROTOCOL)
                seen.add(code)
            count += len(batch)
            if count % 1000 < 96:
                print("Prepared 2021 households", count, flush=True)
            del houses, users, partition, env
            gc.collect()
    pd.concat(hour_frames).sort_index().to_csv(OUTPUT / "operating_hours_2021.csv", index_label="id")
    assert count == 54069 and len(seen) == 110
    save_json({"records": count, "provinces": sorted(seen), "years": YEARS,
               "corrections": "Annual RSE appliance inputs, coupled gains, ARERA one-room cooling, native systems and carrier conversion."}, OUTPUT / "prepared_2021.json")


def work(province, limit=0, experiment=None):
    from classes.EndUse import User, appliance_profile_weights
    from funcs import main_functions
    from funcs.main_functions import simulate_hvac
    from funcs.sensible_1c import prepare_zone, replay_zone
    from funcs.native_hourly_replay import weather_prepared
    from funcs.stock_2021 import seasonal_operation, allocate_heat
    from funcs.coupled_2021 import room_schedules
    from funcs.sensitivity_2021 import ROOMS
    from funcs.aux_functions import fascia_climatica
    from eureca_building.config import CONFIG
    from eureca_building.fluids_properties import air_properties
    from eureca_building.weather import WeatherFile

    logging.getLogger().setLevel(logging.CRITICAL)
    main_functions.pg = iter
    started = time.perf_counter()
    dest = experiment.folder if experiment is not None else OUTPUT / ("probe_2021" if limit else "2021")
    dest.mkdir(exist_ok=True)
    target = dest / f"{province}.csv"
    if target.exists() and (dest/f"{province}.json").exists() and not limit:
        return
    from funcs.io_functions import read_istat_data
    raw = read_istat_data(2021)["istat"]
    identity = pd.read_csv(OUTPUT / "archetypes_and_appliances_2021.csv", index_col="id", **CSV_OPTIONS)
    if experiment is not None:
        identity = experiment.appliances_2021(identity)
    systems = pd.read_csv(OUTPUT / "systems_2021.csv", index_col="id", **CSV_OPTIONS)
    cooking = pd.read_csv(OUTPUT / "cooking_2021.csv", index_col="id", **CSV_OPTIONS)
    hours = pd.read_csv(OUTPUT / "operating_hours_2021.csv", index_col="id")
    native = pd.concat([pd.read_csv(ROOT / f"output/native_2021/2021/households_{r:02}.csv", **CSV_OPTIONS)
                        for r in range(1, 21)], ignore_index=True).set_index("id")
    ids = identity.index[identity.province.eq(province)]
    raw = raw.loc[ids].copy()
    identity = identity.loc[ids].copy()
    systems = systems.loc[ids].copy()
    cooking = cooking.loc[ids].copy()
    hours = hours.loc[ids].copy()
    native = native.loc[ids].copy()
    gc.collect()
    original_setup = json.loads((ROOT / "output/clima_native_replication_20261111/setup.json").read_text())
    fallback = province not in original_setup["replaced_from_CTI"]["2013"]
    weathers = annual_weather(province)
    compact_weather_memory(weathers,OUTPUT/"source_2021"/f"{province}.pickle")
    cti = None
    if fallback:
        with (ROOT / "output/clima_hindcast_20261111/cti_weather/2001" / f"{province}.pickle").open("rb") as stream:
            cti = pickle.load(stream)
    print("Loaded 2021 stock weather", province, f"seconds={time.perf_counter()-started:.1f}", flush=True)
    profile = appliance_profile_weights()
    rows, validation = [], []
    count = 0
    for key, house, unused in read_chunks(OUTPUT / "source_2021" / f"{province}.pickle"):
        count += 1
        if limit and count > limit:
            break
        if experiment is not None and hasattr(experiment,"skip_house") and experiment.skip_house(key):
            continue
        row, group, system = raw.loc[key], identity.loc[key], systems.loc[key]
        usage = house["Use_info"]
        user = User(str(key))
        climate = fascia_climatica(row.reg)
        schedules = []
        for name, frequency in (("heat", "v3_7"), ("aux", "v3_11"), ("cool", "v5_6"), ("cool_aux", "v5_9")):
            schedules.append(seasonal_operation(user, hours.loc[key, [name+str(i) for i in range(3)]].to_numpy(dtype=float),
                row[frequency], user.periodi_raff[climate] if name.startswith("cool") else user.periodi_risc[climate],
                key+97 if name in ("aux", "cool_aux") else key, cooling=name.startswith("cool")))
        main, auxiliary, cool, cool_aux = schedules
        reduced_main = seasonal_operation(user, group[["group_heat_am", "group_heat_pm", "group_heat_night"]].to_numpy(dtype=float),
            row.v3_7, user.periodi_risc[climate], key, fractional=True)
        winter = np.repeat(np.r_[np.ones(user.periodi_risc[climate][0]),
            np.zeros(user.periodi_risc[climate][1]-user.periodi_risc[climate][0]), np.ones(365-user.periodi_risc[climate][1])],24)
        setback = 18. if row.v3_9a == 1 or row.v3_9b == 1 else 10.
        he_temperature = np.where(reduced_main|auxiliary,21.,setback*winter*(row.v3_0>0)*(row.v3_7!=6))
        split = room_schedules((cool,cool_aux), row.v5_0,row.v5_8_new,ROOMS[row.v1_8_mfr])

        def observe(zone_key, zone, reference_weather, default_sigma, native_house):
            baseline = prepare_zone(zone,weathers[2021],CONFIG,air_properties["specific_heat"],default_sigma)
            baseline_load = replay_zone(baseline,usage,CONFIG)/1000
            expected_heat = np.maximum(baseline_load,0).sum()*(row.v3_0>0)
            expected_cool = (np.maximum(-baseline_load,0)*(cool|cool_aux)).sum()
            np.testing.assert_allclose([expected_heat,expected_cool],native.loc[key,["heating_kwh","cooling_kwh"]].to_numpy(dtype=float),rtol=1e-8,atol=1e-5,
                                      err_msg=f"Native 2021 baseline differs for {key}")
            validation.append({"id":key,"native_heating_error_kwh":expected_heat-native.at[key,"heating_kwh"],
                               "native_cooling_error_kwh":expected_cool-native.at[key,"cooling_kwh"]})
            if experiment is not None and hasattr(experiment,"sweep_2021"):
                experiment.sweep_2021(key,zone,baseline,weathers,cti,fallback,usage,group,row,system,cooking.loc[key],
                    main,auxiliary,reduced_main,he_temperature,split)
                return
            typical_prepared=None
            for year in (YEARS if experiment is None else experiment.years):
                weather_year=year if experiment is None else experiment.weather_year(year)
                weather_options=[("provincial",weathers[weather_year])]+([("era5_30",cti)] if fallback else [])
                for scenario,weather in weather_options:
                    if experiment is not None and not experiment.weather_needed(scenario,fallback):
                        continue
                    if scenario=="era5_30" and typical_prepared is not None:
                        prepared=typical_prepared
                    else:
                        prepared=weather_prepared(baseline,zone,weather)
                        if scenario=="era5_30":
                            typical_prepared=prepared
                    if count==1:
                        zone.calculate_zone_loads_ISO13790(weather)
                        native_prepared=prepare_zone(zone,weather,CONFIG,air_properties["specific_heat"],default_sigma)
                        np.testing.assert_allclose(prepared[3],native_prepared[3],rtol=1e-12,atol=1e-6)
                    for arm in (("full","reduced") if experiment is None else (experiment.arm,)):
                        gains=group[f"{'full' if arm=='full' else 'he'}_gain_{year}"]*1000*profile
                        app=group[f"{'full' if arm=='full' else 'he'}_app_{year}"]
                        heat=np.zeros(8760); cold=np.zeros(8760); cooling_el=np.zeros(8760)
                        for share,main_cool,aux_cool,active in split:
                            target_cool=np.minimum(np.where(main_cool,25. if row.v5_0==1 else 26.,40.),
                                                   np.where(aux_cool,25. if row.v5_8_new==1 else 26.,40.))
                            load=replay_zone(prepared,{**usage,"appliances":gains,"schedule_set_cooling":target_cool,
                                "schedule_set_heating":usage["schedule_set_heating"] if arm=="full" else he_temperature},CONFIG)/1000
                            heat+=share*np.maximum(load,0)*(row.v3_0>0)
                            delivered=share*np.maximum(-load,0)*active
                            cold+=delivered
                            cooling_el+=delivered/np.where(aux_cool & ~main_cool & (row.v5_8_new in (3,5)),2.2,system.cool_eer)
                        heat_main,heat_aux=allocate_heat(heat,main if arm=="full" else reduced_main,auxiliary,system.heat_aux_fuel!="None")
                        energies=cooking.loc[key].to_dict()
                        energies["Electric"]+=app+cooling_el.sum()
                        dhw=system.dhw_useful_kwh*(1-system.dhw_solar_share)
                        heat_main*=1-system.heat_solar_share
                        for service,demand in (("heat",heat_main.sum()),("heat_aux",heat_aux.sum()),
                                              ("dhw",dhw*(1-system.dhw_aux_share)),("dhw_aux",dhw*system.dhw_aux_share)):
                            fuel=system[service+"_fuel"]
                            if demand:
                                energies["Unknown" if fuel=="None" else fuel]+=demand/system[service+"_performance"]
                        energies["DH"]+=energies["UnknownCentral"]
                        if experiment is not None:
                            experiment.record_2021(year,key,energies,app,cooling_el,heat_main,heat_aux,system,cooking.loc[key],row.PESO)
                        for name in ((scenario,"era5_30") if scenario=="provincial" and not fallback else (scenario,)):
                            if experiment is not None and name != experiment.scenario:
                                continue
                            rows.append({"id":key,"model":"2021","weather_year":year,"scenario":name,"approach":arm,
                                "province":province,"region":int(row.reg),"weight":row.PESO,"H_group":group.H_group,"E_group":group.E_group,
                                "groups_imputed":group.groups_imputed,"useful_heating_kwh":heat.sum(),"useful_cooling_kwh":cold.sum(),
                                "appliance_kwh":app,"cooling_electric_kwh":cooling_el.sum(),**energies})
            if count==1:
                zone.calculate_zone_loads_ISO13790(weathers[2021])

        simulate_hvac({key:house},{"eureca_class":{province:weathers[2021]}},output_folder=None,model="1C",hourly_results=True,
                      sensible_only=True,fast_sensible_setup=True,prepared_zone_observer=observe)
        if count%20==0:
            print("RUN 2021",province,count,f"seconds={time.perf_counter()-started:.1f}",flush=True)
    if experiment is not None and hasattr(experiment,"finish_province"):
        experiment.finish_province(province)
        return
    frame=pd.DataFrame(rows)
    temporary=target.with_suffix(".tmp")
    frame.to_csv(temporary,index=False)
    temporary.replace(target)
    pd.DataFrame(validation).to_csv(dest/f"{province}_native_validation.csv",index=False)
    if experiment is not None:
        experiment.save_monthly(province,int(frame.id.nunique()))
    save_json({"province":province,"records":int(frame.id.nunique()),"annual_rows":len(frame),
               "weather_years":YEARS if experiment is None else sorted({experiment.weather_year(y) for y in experiment.years}),
               **({} if experiment is None else {"report_years":list(experiment.years),"assumption_controls":experiment.config}),
               "coupled_hourly_cooling_and_gains":True,"all_heating_carriers_recomputed":True,"seconds":time.perf_counter()-started},dest/f"{province}.json")
    print("COMPLETED 2021",province,frame.id.nunique(),f"seconds={time.perf_counter()-started:.1f}",flush=True)


def dynamic_work(codes):
    """Claim unfinished provinces with OS locks and process largest stocks first."""
    import msvcrt
    counts=pd.read_csv(OUTPUT/"archetypes_and_appliances_2021.csv",usecols=["province"],**CSV_OPTIONS).province.value_counts()
    ordered=sorted(codes,key=lambda code:(-int(counts.get(code,0)),code))
    locks=OUTPUT/"2021/_locks"
    locks.mkdir(parents=True,exist_ok=True)
    for province in ordered:
        marker=OUTPUT/"2021"/f"{province}.json"
        if marker.exists():
            continue
        with (locks/f"{province}.lock").open("a+b") as stream:
            if stream.seek(0,2)==0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                continue
            try:
                if not marker.exists():
                    work(province)
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","work"])
    parser.add_argument("--provinces",nargs="+")
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--dynamic",action="store_true")
    args=parser.parse_args()
    if args.action=="prepare":
        prepare()
    else:
        codes=args.provinces or json.loads((OUTPUT/"prepared_2021.json").read_text())["provinces"]
        if args.dynamic:
            if args.limit:
                raise ValueError("Dynamic work is for complete production runs")
            dynamic_work(codes)
        else:
            for province in codes[args.worker::args.workers]:
                work(province,args.limit)
