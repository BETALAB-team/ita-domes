"""Simulate the 2021 ISTAT stock using survey dwellings and equipment."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.aux_functions import fascia_climatica, regioni
from funcs.era5_weather import epw_path
from funcs.province_assignment import assign


ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "resources"
FUELS = ("Electric", "NaturalGas", "LPG", "Biomass", "Gasoline", "DH", "Solar", "Unknown", "UnknownCentral", "Kerosene")
REPORTED_FUELS = {1: "NaturalGas", 2: "Gasoline", 3: "LPG", 4: "Electric", 5: "Biomass", 6: "Solar"}
HEAT_DEVICES = {3: "Electric", 4: "Electric", 5: "Biomass", 6: "Biomass", 7: "NaturalGas",
                8: "LPG", 9: "Electric", 10: "Electric", 11: "LPG", 12: "Kerosene"}
WATER_DEVICES = {3: "Electric", 4: "Electric", 5: "NaturalGas", 6: "Gasoline", 7: "LPG", 8: "Biomass"}
AREA = dict(enumerate([30, 45, 55, 65, 75, 85, 95, 105, 115, 125, 140, 160, 185, 225, 275, 325], 1))
ENVELOPE_AGE = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7}
FREQUENCY = {1: 6.5 / 7, 2: 4 / 7, 3: 1.5 / 7, 4: 24 / 365, 5: 5 / 365, 6: 0.0}
# GSE Rapporto Statistico 2021, table 4.3.2. Values are TJ in ISTAT region order.
GSE_BIOMASS_TJ = {
    1: 27280, 2: 1401, 3: 24497, 4: 5453 + 5742, 5: 27977, 6: 9470, 7: 5503,
    8: 13023, 9: 18408, 10: 9642, 11: 7877, 12: 20958, 13: 14445, 14: 3520,
    15: 25217, 16: 11489, 17: 6130, 18: 18721, 19: 5908, 20: 11549,
}


def dwelling_inputs(survey):
    """Translate 2021 geometry into the fields used by the existing 1C builder."""
    data = pd.DataFrame(index=survey.index)
    data["id"], data["reg"], data["coef_red"] = survey.id, survey.reg, survey.PESO
    data["q_1_1_sq1"] = survey.ncomp_mfr
    data["q_2_1"] = survey.v1_1.clip(upper=3)
    data["q_2_2"] = survey.v1_1.map({1: 2, 2: 2, 3: 2, 4: 3, 5: 4})
    data["floor_area_m2"] = survey.v1_7_mfr.map(AREA)
    data["q_2_7_class"] = 4  # Required by Archetypes, superseded by floor_area_m2.
    reported_age = survey.v1_2_new.where(survey.v1_2_new.isin(ENVELOPE_AGE))
    modes = reported_age.groupby([survey.reg, survey.v1_1]).transform(lambda s: s.mode().iloc[0])
    data["vintage_2021"] = reported_age.fillna(modes).astype(int)
    data["age_imputed"] = reported_age.isna()
    data["q_2_4_ric"] = data.vintage_2021.map(ENVELOPE_AGE)
    data["q_2_25"] = 3  # The public release omits wall material.
    data["q_2_26"] = data["q_3_19_7"] = survey.v3_14gh_new.eq(1).astype(int)

    window_area = np.zeros(len(survey))
    glazing_area = np.zeros(len(survey))
    window_ua = np.zeros(len(survey))
    window_solar = np.zeros(len(survey))
    for counts, doubles, single_u, double_u in ((11, 12, 4.9, 2.8), (14, 15, 5.7, 3.4), (17, 18, 4.9, 2.33)):
        total = survey[f"v1_{counts}e_mfr"].fillna(0)
        by_type = survey[[f"v1_{counts}{suffix}_mfr" for suffix in "abcd"]].fillna(0)
        area = by_type.to_numpy() @ np.array([1.2, 1.68, 1.8, 2.52])
        area = np.where(area > 0, area, total * 1.68)
        double_fraction = survey[f"v1_{doubles}_mfr"].fillna(0).div(total.replace(0, np.nan)).fillna(0).clip(0, 1)
        window_area += area
        glazing_area += area * double_fraction
        window_ua += area * (single_u + (double_u - single_u) * double_fraction)
        window_solar += area * (.82 - .12 * double_fraction)
    data["window_area_m2"] = np.where(window_area > 0, window_area, 3.36)
    data["window_u"] = np.divide(window_ua, window_area, out=np.full(len(survey), 3.4), where=window_area > 0)
    data["window_g"] = np.divide(window_solar, window_area, out=np.full(len(survey), .7), where=window_area > 0)
    data["double_glazed_fraction"] = glazing_area / data.window_area_m2
    data["win_id"] = 1  # Glazing properties are assigned from all reported frame types.
    for field in ("q_2_11_class", "q_2_15_class", "q_2_19_class", "q_2_29_9"):
        data[field] = 0

    orientations = survey[["v1_20a", "v1_20b", "v1_20c"]].to_numpy()
    exposed = np.stack([(orientations == side).any(axis=1) for side in range(1, 5)], axis=1)
    # Detached houses have four exposed sides. Fill missing orientations with
    # a reproducible rotation through the four compass directions.
    count = np.where(survey.v1_1.eq(1), 4, survey.v1_19.clip(1, 3)).astype(int)
    for offset in range(4):
        pending = np.flatnonzero(exposed.sum(axis=1) < count)
        exposed[pending, (survey.id.to_numpy()[pending] + offset) % 4] = True
    for side in range(4):
        data[f"q_2_29_{side + 1}"] = exposed[:, side].astype(int)
    if data[["floor_area_m2", "q_2_1", "q_2_2"]].isna().any().any():
        raise ValueError("Unmapped dwelling type or floor-area class in the 2021 survey")
    return data


def service_inputs(survey, area, parameters):
    """Build main/auxiliary systems and cooking energy from 2021 fields."""
    services = pd.DataFrame(index=survey.index)
    for prefix, kind, reported, central, autonomous, devices in (
        ("heat", survey.v3_0, survey.fonte_risc_prev, survey.v2_4a, survey.v2_4b, HEAT_DEVICES),
        ("dhw", survey.v4_0, survey.fonte_acqua_prev, survey.v2_10a_new, survey.v2_10b_new, WATER_DEVICES),
        ("heat_aux", survey.v3_10_new, None, survey.v2_4a, survey.v2_4b, HEAT_DEVICES),
        ("dhw_aux", survey.v4_12_new, None, survey.v2_10a_new, survey.v2_10b_new, WATER_DEVICES),
    ):
        fuel = kind.map(devices).fillna(central.map(REPORTED_FUELS).where(kind.eq(1)))
        fuel = fuel.fillna(autonomous.map(REPORTED_FUELS).where(kind.eq(2)))
        if reported is not None:
            fuel = reported.map(REPORTED_FUELS).fillna(fuel)
        fuel = fuel.fillna(pd.Series(np.where(kind.eq(1), "UnknownCentral", "Unknown"), index=survey.index))
        services[f"{prefix}_fuel"] = fuel.where(kind.notna(), "None")
        heat = prefix.startswith("heat")
        auxiliary = prefix.endswith("aux")
        hp_flag = survey.v3_2.eq(1) if heat else survey.v4_8_new.eq(1)
        hp = kind.isin([3, 9] if heat else [3]) | (hp_flag & (not auxiliary))
        vintage = survey.v3_5_mfr if heat else survey.v4_10_mfr
        if auxiliary:
            vintage = pd.Series(5, index=survey.index)
        boiler = vintage.map({1: .93, 2: .92, 3: .91, 4: .89, 5: .87, 6: .84, 7: .80}).fillna(.86)
        performance = pd.Series(1.0, index=survey.index)
        performance = performance.mask(fuel.isin(["NaturalGas", "LPG", "Gasoline", "Kerosene"]), boiler)
        performance = performance.mask(fuel.eq("Biomass"), .75)
        if heat:
            performance = performance.mask(kind.eq(5), .65).mask(kind.eq(6), .35)
        performance = performance.mask(fuel.eq("Electric") & hp, 3.2 if heat else 2.5)
        network = np.select([kind.eq(1), kind.eq(2)], [.88, .94], default=1.)
        services[f"{prefix}_performance"] = performance * network
    services["emitter_convective"] = np.where(survey.v3_4b.eq(1) & ~survey.v3_4a.eq(1), .99,
                                             np.where(survey.v3_4c.eq(1), .35,
                                                      np.where(survey.v3_0.isin([3, 4, 9, 10]), .99, .35)))
    litres = np.select([area.le(35), area.le(50), area.le(200)],
                       [50., 2.667 * area - 43.33, 1.067 * area + 36.67], default=250.)
    services["dhw_useful_kwh"] = np.where(survey.v2_5.eq(1), litres * .001162 * 25 * 330, 0.)
    services["dhw_aux_share"] = (survey.v4_13.map(FREQUENCY).fillna(0) / 2).where(survey.v4_12_new.notna(), 0)
    services["heat_solar_share"] = np.where(survey.v4_1_new.isin([1, 3]) & services.heat_fuel.ne("Solar"), .10, 0.)
    services["dhw_solar_share"] = np.where(survey.v4_1_new.isin([1, 2]) & services.dhw_fuel.ne("Solar"), .40, 0.)
    vintage = survey.v5_4_mfr
    services["cool_eer"] = vintage.map({1: 3.4, 2: 3.3, 3: 3.2, 4: 3.0, 5: 2.8, 6: 2.6, 7: 2.3}).fillna(2.8)
    services["cool_eer"] = services.cool_eer.where(~survey.v5_0.isin([3, 5]), 2.2)
    cooking = cooking_energy(survey, parameters["db_cookings"])
    return services, cooking


def cooking_energy(survey, table):
    hours = {1: 9, 2: 5, 3: 2.5, 4: 1, 5: .5}
    results = pd.DataFrame(0., index=survey.index, columns=list(FUELS))
    for code, fuel in {1: "NaturalGas", 2: "Electric", 3: "LPG", 4: "Biomass"}.items():
        hob = float(table.iloc[0 if code == 2 else 2, 0])
        oven = float(table.iloc[1 if code == 2 else 5, 0])
        hob_eff = float(table.iloc[{1: 2, 2: 0, 3: 3, 4: 4}[code], 1])
        oven_eff = .74 if code == 2 else .40
        hob_hours = survey.v7_26.map(hours).where(survey.v7_24.eq(code), 0).fillna(0)
        oven_hours = survey.v7_30.map(hours).where(survey.v7_29.eq(code), 0).fillna(0)
        results[fuel] = 47 * (hob * hob_hours / hob_eff + oven * oven_hours / oven_eff)
    return results


def operating_hours(data, columns, frequency, equipment):
    hours = data[columns].astype(float).where(data[columns].apply(lambda col: col.between(0, 8)))
    valid = hours.notna().all(axis=1) & frequency.between(1, 5)
    by_frequency = hours.loc[valid].groupby(frequency.loc[valid]).median()
    fallback = hours.loc[valid].median().fillna(0)
    for column in hours:
        hours[column] = hours[column].fillna(frequency.map(by_frequency[column])).fillna(fallback[column])
    return hours.where(equipment & frequency.ne(6), 0, axis=0).to_numpy()


def seasonal_operation(user, hours, frequency, season, seed, *, cooling=False, fractional=False):
    days = np.arange(365)
    start, stop = season
    eligible = days[(days >= start) & (days < stop)] if cooling else days[(days < start) | (days >= stop)]
    count = round(len(eligible) * FREQUENCY.get(frequency, 0))
    if frequency == 5:
        count = min(5, len(eligible))
    active = np.zeros((365, 24), dtype=bool)
    if count:
        selected = (np.arange(count) * len(eligible) // count + seed % len(eligible)) % len(eligible)
        if fractional:
            phase = np.random.default_rng(seed).random(3)
            cumulative = np.floor(np.arange(count + 1)[:, None] * hours + phase).astype(int)
            patterns, inverse = np.unique(np.diff(cumulative, axis=0), axis=0, return_inverse=True)
            daily = np.stack([user.create_prof(*block, seed) for block in patterns])
            active[np.sort(eligible[selected])] = daily[inverse]
        else:
            active[eligible[selected]] = user.create_prof(*hours, seed)
    return active.ravel()


def allocate_heat(load, main_on, aux_on, aux_available):
    """Allocate overlapping loads equally and keep off-cycle demand on the main system."""
    fraction = np.where(aux_available & aux_on, np.where(main_on, .5, 1.), 0.)
    auxiliary = load * fraction
    return load - auxiliary, auxiliary


@lru_cache(maxsize=None)
def envelope_prototype(number, insulation):
    from classes.Envelope import loadEnvelopes

    envelopes = loadEnvelopes(str(RESOURCES / "envelope_data/Buildings_Envelope"), number, insulation,
                              {"Wins": False, "Walls": False})
    return next(iter(envelopes.values()))


def build_envelopes(inputs):
    from classes.Archetype import Archetypes

    envelopes = {}
    for household_id in inputs.index:
        archetype = Archetypes(household_id, inputs)
        vintage = inputs.at[household_id, "vintage_2021"]
        number = {1: 55, 2: 49}.get(vintage, archetype.archID)
        envelopes[household_id] = envelope_prototype(number, archetype.insulator_layer)
    return envelopes


def archetype_inputs(source, survey, appliances):
    from funcs.he_group_swap import group_reference

    assignments, heating, electricity = group_reference(source, 2021)
    assignments = assignments.set_index("id")[["H_group", "E_group"]].reindex(survey.index)
    imputed = assignments.isna().any(axis=1)
    for column in assignments:
        common = assignments[column].groupby([survey.reg, survey.v1_1]).transform(
            lambda values: values.mode().iloc[0] if values.notna().any() else np.nan)
        assignments[column] = assignments[column].fillna(common).fillna(assignments[column].mode().iloc[0])
    blocks = assignments.join(heating, on="H_group")
    components = appliances.drop(columns="appliances_el_kWh")
    regional = components.mul(survey.PESO, axis=0).groupby(survey.reg).sum()
    shares = regional.div(regional.sum(axis=1), axis=0)
    target = assignments.E_group.map(electricity)
    reduced = shares.loc[survey.reg].set_axis(survey.index).mul(target, axis=0)
    reduced["appliances_el_kWh"] = target
    blocks["groups_imputed"] = imputed
    return blocks, reduced


def simulate_region(survey, inputs, services, appliances, cooking, provinces, weather_dir, year,
                    archetypes=None, prepared_weather=False, electricity_observer=None, thermal_observer=None):
    import pickle
    from types import SimpleNamespace

    from classes.EndUse import User, appliance_profile_weights
    from funcs.appliance_profiles_2021 import end_use_inputs
    from funcs.main_functions import process_building_data, simulate_hvac
    from eureca_building.weather import WeatherFile

    region = survey.reg.iloc[0]
    climate = fascia_climatica(region)
    weather = {"eureca_class": {}}
    for province in sorted(provinces.unique()):
        if prepared_weather:
            with (weather_dir / str(year) / f"{province}.pickle").open("rb") as stream:
                weather["eureca_class"][province] = pickle.load(stream)
        else:
            weather["eureca_class"][province] = WeatherFile(str(epw_path(weather_dir, year, province)), year=2023,
                time_steps=1, azimuth_subdivisions=8, height_subdivisions=4)
    envelopes = build_envelopes(inputs)
    gains = end_use_inputs(appliances)
    gains["Electric Cookings Demand (kWh/y)"] = cooking.Electric
    heating = operating_hours(survey, ["v3_8a", "v3_8b", "v3_8c"], survey.v3_7, survey.v3_0.notna())
    auxiliary = operating_hours(survey, ["v3_12a", "v3_12b", "v3_12c"], survey.v3_11, survey.v3_10_new.notna())
    cooling = operating_hours(survey, ["v5_7a", "v5_7b", "v5_7c"], survey.v5_6, survey.v5_0.notna())
    cooling_aux = operating_hours(survey, ["v5_10a", "v5_10b", "v5_10c"], survey.v5_9, survey.v5_8_new.notna())
    profile = appliance_profile_weights()
    daily_dhw = np.ones(8760) / 8760
    hourly = np.zeros((8760, 3))
    records = []
    reduced_records = []
    if archetypes is not None:
        group_hours, reduced_appliances = archetypes
        reduced_gains = end_use_inputs(reduced_appliances)
        reduced_gains["Electric Cookings Demand (kWh/y)"] = cooking.Electric
    for start in range(0, len(survey), 96):
        batch = survey.iloc[start:start + 96]
        users, schedules, reduced_usage = {}, {}, {}
        for position, (household_id, row) in enumerate(batch.iterrows(), start):
            user = User(str(household_id))
            user.substitute_istat_occupancy({"q_1_1_sq1": row.ncomp_mfr},
                                            primo_giorno=pd.Timestamp(year, 1, 1).weekday() + 1)
            user.substitute_istat_appliance(gains.loc[household_id])
            main = seasonal_operation(user, heating[position], row.v3_7, user.periodi_risc[climate], household_id)
            aux = seasonal_operation(user, auxiliary[position], row.v3_11, user.periodi_risc[climate], household_id + 97)
            cool = seasonal_operation(user, cooling[position], row.v5_6, user.periodi_raff[climate], household_id, cooling=True)
            cool_aux = seasonal_operation(user, cooling_aux[position], row.v5_9, user.periodi_raff[climate], household_id + 97,
                                          cooling=True)
            setback = 18. if row.v3_9a == 1 or row.v3_9b == 1 else 10.
            winter = np.repeat(np.r_[np.ones(user.periodi_risc[climate][0]),
                                     np.zeros(user.periodi_risc[climate][1] - user.periodi_risc[climate][0]),
                                     np.ones(365 - user.periodi_risc[climate][1])], 24)
            user.heatingTSP = np.where(main | aux, 21., setback * winter * (row.v3_0 > 0) * (row.v3_7 != 6))
            user.coolingTSP = np.minimum(np.where(cool, 25. if row.v5_0 == 1 else 26., 40.),
                                         np.where(cool_aux, 25. if row.v5_8_new == 1 else 26., 40.))
            users[household_id], schedules[household_id] = user, (main, aux, cool, cool_aux)
            if archetypes is not None:
                target = group_hours.loc[household_id, ["group_heat_am", "group_heat_pm", "group_heat_night"]].to_numpy(dtype=float)
                reduced_main = seasonal_operation(user, target, row.v3_7, user.periodi_risc[climate], household_id,
                                                  fractional=True)
                reduced_temp = np.where(reduced_main | aux, 21., setback * winter * (row.v3_0 > 0) * (row.v3_7 != 6))
                reduced_user = User(str(household_id))
                reduced_user.substitute_istat_appliance(reduced_gains.loc[household_id])
                reduced_usage[household_id] = (reduced_main, reduced_temp, reduced_user.appliances + reduced_user.lighting)
        building = process_building_data({"istat": inputs.loc[batch.index].copy()}, envelopes,
                                         {"DHW": SimpleNamespace(Qw_UNI11300=services.dhw_useful_kwh)}, users,
                                         province_by_region={regioni[region]: provinces.iloc[0]})
        for household_id, house in building.items():
            physical, system = inputs.loc[household_id], services.loc[household_id]
            house["Location"]["Provincia"] = provinces.at[household_id]
            house["Construction"].update(U_win=physical.window_u, g_win=physical.window_g, frame_factor=0.)
            house["Use_info"]["appliances"] = users[household_id].appliances + users[household_id].lighting
            # The sensible solver uses emitter fractions. The carrier ledger
            # below handles the main and auxiliary systems after simulation.
            hvac = {"heat_emission_temp": 55., "heat_emission_conv_frac": system.emitter_convective,
                    "cool_emission_temp": 12., "cooling system": "PDC aria",
                    "heating_fuel": system.heat_fuel, "dhw_heating_fuel": system.dhw_fuel,
                    "PDC": "", "dhw_PDC": "", "biomass": "Wood"}
            hvac.update({f"{prefix}eff_{term}": 1. for prefix in ("", "dhw_")
                         for term in ("emission", "regulation", "distribution", "generation")})
            house["Building_services"].update(hvac)
        if archetypes is not None:
            for household_id in batch.index:
                house = building[household_id]
                _, temperature, gains_profile = reduced_usage[household_id]
                building[-household_id] = {**house, "Use_info": {**house["Use_info"],
                    "appliances": gains_profile, "schedule_set_heating": temperature}}
        cache_options = {} if archetypes is None and thermal_observer is None else {
            "sensible_zone_cache": {}, "sensible_model_keys": {key: abs(key) for key in building}}
        output = simulate_hvac(building, weather, output_folder=None, model="1C", hourly_results=True,
                               sensible_only=True, fast_sensible_setup=(
                                   thermal_observer is not None or os.environ.get("ITADOMES_FAST_SENSIBLE") == "1"),
                               **cache_options)
        for key in building:
            household_id = abs(key)
            result = output[key]
            system = services.loc[household_id]
            raw = survey.loc[household_id]
            load = result["TZ sensible load [W]"].to_numpy() / 1000
            main, aux, cool, cool_aux = schedules[household_id]
            if key < 0:
                main = reduced_usage[household_id][0]
            if len(load) != 8760 or not np.isfinite(load).all():
                raise ValueError(f"Invalid thermal loads for household {household_id}")
            heat = np.maximum(load, 0) if raw.v3_0 > 0 else np.zeros_like(load)
            cold = np.maximum(-load, 0) * (cool | cool_aux)
            cool_power = cold / np.where(cool_aux & ~cool & (raw.v5_8_new in (3, 5)), 2.2, system.cool_eer)
            heat_main, heat_aux = allocate_heat(heat, main, aux, system.heat_aux_fuel != "None")
            carriers = cooking.loc[household_id].to_dict()
            appliance = (reduced_appliances if key < 0 else appliances).at[household_id, "appliances_el_kWh"]
            carriers["Electric"] += appliance + cool_power.sum()
            dhw = system.dhw_useful_kwh
            carriers["Solar"] += heat_main.sum() * system.heat_solar_share + dhw * system.dhw_solar_share
            heat_main *= 1 - system.heat_solar_share
            dhw *= 1 - system.dhw_solar_share
            for service, demand in (("heat", heat_main.sum()), ("heat_aux", heat_aux.sum()),
                                    ("dhw", dhw * (1 - system.dhw_aux_share)), ("dhw_aux", dhw * system.dhw_aux_share)):
                fuel = system[f"{service}_fuel"]
                if demand:
                    carriers["Unknown" if fuel == "None" else fuel] += demand / system[f"{service}_performance"]
            electric_heat = np.zeros(8760)
            for service, load in (("heat", heat_main), ("heat_aux", heat_aux)):
                if system[f"{service}_fuel"] == "Electric":
                    electric_heat += load / system[f"{service}_performance"]
            electric_dhw_kwh = sum(value / system[f"{service}_performance"] for service, value in
                                   (("dhw", dhw * (1 - system.dhw_aux_share)), ("dhw_aux", dhw * system.dhw_aux_share))
                                   if system[f"{service}_fuel"] == "Electric")
            electric = ((appliance + cooking.at[household_id, "Electric"]) * profile + cool_power
                        + electric_heat + daily_dhw * electric_dhw_kwh)
            if not np.isclose(electric.sum(), carriers["Electric"]):
                raise ValueError(f"Electricity ledger differs from hourly profile for {household_id}")
            if key > 0:
                hourly += np.column_stack((heat, cold, electric)) * raw.PESO
                if electricity_observer is not None:
                    electricity_observer(household_id, electric, cool_power, cool, cool_aux)
                if thermal_observer is not None:
                    prepared = cache_options["sensible_zone_cache"][provinces.at[household_id], household_id]
                    thermal_observer(household_id, prepared, building[key]["Use_info"],
                                     (main, aux, cool, cool_aux), electric, electric_heat, cold, cool_power)
            destination = records if key > 0 else reduced_records
            destination.append(dict(id=household_id, region=region, province=provinces.at[household_id], weight=raw.PESO,
                                heating_kwh=heat.sum(), heating_aux_kwh=heat_aux.sum(), cooling_kwh=cold.sum(),
                                dhw_kwh=system.dhw_useful_kwh,
                                appliance_kwh=appliance, cooking_kwh=cooking.loc[household_id].sum(),
                                heating_peak_kw=heat.max(), cooling_peak_kw=cold.max(), **carriers))
    return pd.DataFrame(records), hourly, pd.DataFrame(reduced_records)


def run(weather_dir, year, output, regions=None, limit_per_region=None, resume=False,
        archetype_source=None, prepared_weather=False, provinces_only=None):
    from funcs.appliance_profiles_2021 import estimate_appliances_2021
    from funcs.io_functions import read_appliances_data, read_istat_data
    from funcs import main_functions

    survey = read_istat_data(2021)["istat"]
    parameters = read_appliances_data(2021)
    inputs = dwelling_inputs(survey)
    equipment, cooking = service_inputs(survey, inputs.floor_area_m2, parameters)
    appliances = estimate_appliances_2021(survey, parameters)
    reduced = None if archetype_source is None else archetype_inputs(archetype_source, survey, appliances)
    census = pd.read_csv(RESOURCES / "istat_data/residential_buildings_census.csv", keep_default_na=False)
    selected = survey[["id", "reg", "PESO"]].reset_index(drop=True).rename(
        columns={"reg": "region", "PESO": "pair_weight"})
    selected = assign(selected, survey, census, 2021).set_index("id")
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "run_settings.json"
    settings = {"weather_year": year, "weather_directory": str(weather_dir.resolve()),
                "limit_per_region": limit_per_region}
    if archetype_source is not None:
        settings["archetype_source"] = str(archetype_source.resolve())
    if prepared_weather:
        settings["prepared_weather"] = True
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Run settings differ from the results in {output}")
    if not settings_path.exists():
        try:
            with settings_path.open("x", encoding="utf-8") as stream:
                json.dump(settings, stream, indent=2)
        except FileExistsError:
            pass
    if regions is not None:
        selected = selected[selected.region.isin(regions)]
    if provinces_only is not None:
        selected = selected[selected.province.isin(provinces_only)]
    if limit_per_region is not None:
        selected = selected.groupby("region").head(limit_per_region)
    if selected.empty:
        raise ValueError("No records selected")
    main_functions.pg = iter
    for region, group in selected.groupby("region"):
        ids = group.index
        result_path = output / f"households_{region:02}.csv"
        hourly_path = output / f"hourly_{region:02}.csv"
        reduced_path = output / f"he_households_{region:02}.csv"
        if resume and result_path.exists() and hourly_path.exists() and (reduced is None or reduced_path.exists()):
            previous = pd.read_csv(result_path, usecols=["id"])
            if previous.id.tolist() == ids.tolist() and len(pd.read_csv(hourly_path, usecols=["hour"])) == 8760:
                continue
        reduced_batch = None if reduced is None else tuple(frame.loc[ids] for frame in reduced)
        result, hourly, he = simulate_region(survey.loc[ids], inputs.loc[ids], equipment.loc[ids], appliances.loc[ids],
                                             cooking.loc[ids], group.province, weather_dir, year, reduced_batch,
                                             prepared_weather)
        result = result.join(inputs[["floor_area_m2", "vintage_2021", "age_imputed"]], on="id")
        result = result.join(equipment[["heat_fuel", "heat_aux_fuel", "dhw_fuel", "dhw_aux_fuel"]], on="id")
        result_temp, hourly_temp = result_path.with_suffix(".tmp"), hourly_path.with_suffix(".tmp")
        result.to_csv(result_temp, index=False)
        pd.DataFrame(hourly, columns=["heating_kw", "cooling_kw", "electric_kw"]).to_csv(
            hourly_temp, index_label="hour")
        hourly_temp.replace(hourly_path)
        if reduced is not None:
            he = he.join(reduced_batch[0][["H_group", "E_group", "groups_imputed"]], on="id")
            reduced_temp = reduced_path.with_suffix(".tmp")
            he.to_csv(reduced_temp, index=False)
            reduced_temp.replace(reduced_path)
        result_temp.replace(result_path)
        print(f"Completed {year}, {regioni[region]}, {len(result):,} households", flush=True)


def summarize(output, year, benchmark):
    """Check the completed national run and compare modelled carriers with Eurostat."""
    from funcs.clima_energy import GWH_PER_KTOE, eurostat_balance
    from funcs.io_functions import read_istat_data

    survey = read_istat_data(2021)["istat"]
    settings_path = output / "run_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8"))["weather_year"] != year:
        raise ValueError(f"Weather year differs from the results in {output}")
    regions = sorted(survey.reg.unique())
    households = pd.concat([pd.read_csv(output / f"households_{region:02}.csv", keep_default_na=False)
                            for region in regions], ignore_index=True).sort_values("id")
    np.testing.assert_array_equal(households.id, survey.index.sort_values())
    np.testing.assert_allclose(households.weight, survey.PESO.sort_index(), rtol=0, atol=1e-8)
    assert households.heating_aux_kwh.le(households.heating_kwh + 1e-8).all()
    assert households.loc[households.heat_fuel.eq("None"), "heating_kwh"].eq(0).all()
    metrics = [*FUELS, "heating_kwh", "heating_aux_kwh", "cooling_kwh", "dhw_kwh", "appliance_kwh", "cooking_kwh"]
    assert np.isfinite(households[metrics]).all().all() and households[metrics].ge(-1e-8).all().all()
    regional = households[metrics].mul(households.weight, axis=0).groupby(households.region).sum() / 1e6
    regional.insert(0, "household_weight", households.groupby("region").weight.sum())
    hourly_parts = [pd.read_csv(output / f"hourly_{region:02}.csv", index_col="hour") for region in regions]
    for region, hours in zip(regions, hourly_parts, strict=True):
        assert len(hours) == 8760 and hours.index.is_unique and np.isfinite(hours).all().all()
        expected = regional.loc[region, ["heating_kwh", "cooling_kwh", "Electric"]] * 1e6
        np.testing.assert_allclose(hours.sum(), expected, rtol=1e-10)
    hourly = sum(hourly_parts)
    values = regional[list(FUELS)].sum() / GWH_PER_KTOE
    comparison = values.rename("model_ktoe").to_frame().join(
        eurostat_balance(benchmark, [year]).loc[year].rename("balance_ktoe")
    )
    # District heat is not identifiable from the released household fields.
    comparison.loc["DH", "model_ktoe"] = np.nan
    comparison["difference_ktoe"] = comparison.model_ktoe - comparison.balance_ktoe
    comparison["difference_pct"] = 100 * comparison.difference_ktoe / comparison.balance_ktoe
    comparison["weather_year"] = year
    if year == 2021:
        biomass = pd.DataFrame({"model_ktoe": regional.Biomass / GWH_PER_KTOE,
                                "gse_ktoe": pd.Series(GSE_BIOMASS_TJ) / 41.868})
        biomass["difference_ktoe"] = biomass.model_ktoe - biomass.gse_ktoe
        biomass.insert(0, "region_name", biomass.index.map(regioni))
        biomass.to_csv(output / "regional_biomass_gse_2021.csv", index_label="region")
    prior_path = ROOT / "output/clima_hindcast_20261111/national_energy_carriers_2010_2025.csv"
    if prior_path.exists():
        prior = pd.read_csv(prior_path).query(
            "survey_year == 2021 and weather_year == @year and scenario == 'provincial' and approach == 'full'"
        )
        comparison["previous_full_ktoe"] = prior.set_index("carrier").model_ktoe
    households.to_csv(output / "households_2021.csv", index=False)
    regional.to_csv(output / "regional_energy_gwh.csv")
    hourly.to_csv(output / "national_hourly_kw.csv")
    comparison.to_csv(output / "national_carriers_ktoe.csv", index_label="carrier")
    benchmarked = comparison.dropna(subset=["model_ktoe", "balance_ktoe"])
    summary = {
        "weather_year": year,
        "household_records": len(households),
        "weighted_households": float(households.weight.sum()),
        "provinces": int(households.province.nunique()),
        "age_imputed_records": int(households.age_imputed.sum()),
        "useful_space_heat_gwh": float(regional.heating_kwh.sum()),
        "auxiliary_space_heat_gwh": float(regional.heating_aux_kwh.sum()),
        "coincident_heating_peak_gw": float(hourly.heating_kw.max() / 1e6),
        "coincident_cooling_peak_gw": float(hourly.cooling_kw.max() / 1e6),
        "coincident_electricity_peak_gw": float(hourly.electric_kw.max() / 1e6),
        "absolute_carrier_error_pct": float(100 * benchmarked.difference_ktoe.abs().sum() / benchmarked.balance_ktoe.sum()),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(comparison.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather-dir", type=Path, default=ROOT / "output/weather/era5_provinces_adjusted")
    parser.add_argument("--weather-year", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regions", type=int, nargs="+")
    parser.add_argument("--limit-per-region", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--archetype-source", type=Path)
    parser.add_argument("--prepared-weather", action="store_true")
    parser.add_argument("--cti-only", type=Path, help="Simulate only provinces with CTI weather in a native setup file")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--benchmark", type=Path,
                        default=ROOT / "output/clima_hindcast_20261111/eurostat_raw.json")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output, args.weather_year, args.benchmark)
    else:
        provinces = None
        if args.cti_only is not None:
            overrides = set(json.loads(args.cti_only.read_text(encoding="utf-8"))["replaced_from_CTI"]["2013"])
            provinces = {path.stem for path in (args.weather_dir / str(args.weather_year)).glob("*.pickle")} - overrides
        run(args.weather_dir, args.weather_year, args.output, args.regions, args.limit_per_region, args.resume,
            args.archetype_source, args.prepared_weather, provinces)
