"""Replay the 2021 Full stock with new appliance gains and room cooling schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.appliance_profiles_2021 import end_use_inputs, estimate_appliances_2021
from funcs.io_functions import read_appliances_data, read_istat_data
from funcs.sensitivity_2021 import MONTH_STARTS, ROOMS, YEAR, appliance_savings, compare
from funcs.stock_2021 import ROOT, allocate_heat, dwelling_inputs, service_inputs, simulate_region


FIELDS = ["baseline_electric", "baseline_cooling", "baseline_useful_cooling", "baseline_electric_heat"]
VARIANTS = (("appliance_only_electric", "rse"), ("cooling_only_electric", "one_room"),
            ("combined_electric", "combined"))
for field, name in VARIANTS:
    FIELDS.extend([field, f"{name}_cooling", f"{name}_useful_cooling", f"{name}_electric_heat"])


def room_schedules(schedules, main_kind, aux_kind, room_count):
    """Represent equal-area zones with disjoint room assignments when possible."""
    main, auxiliary = schedules
    if room_count == 1:
        return [(1., main, auxiliary, main | auxiliary)]
    main_room = main_kind in (2, 3, 4, 5) and main.any()
    aux_room = aux_kind in (2, 3, 4, 5) and auxiliary.any()
    main_whole = main if main_kind == 1 else np.zeros_like(main)
    aux_whole = auxiliary if aux_kind == 1 else np.zeros_like(auxiliary)
    rooms = []
    if main_room:
        rooms.append((1 / room_count, main, aux_whole, main | aux_whole))
    if aux_room:
        rooms.append((1 / room_count, main_whole, auxiliary, main_whole | auxiliary))
    fraction = (room_count - len(rooms)) / room_count
    if fraction:
        rooms.append((fraction, main_whole, aux_whole, main_whole | aux_whole))
    return rooms


def run_region(args):
    from classes.EndUse import User, appliance_profile_weights
    from funcs import main_functions
    from funcs.sensible_1c import replay_zone
    from eureca_building.config import CONFIG

    region, weather_dir, archived, output = args
    path = output / f"monthly_{region:02}.csv"
    if path.exists():
        return region
    main_functions.pg = iter
    survey = read_istat_data(YEAR, selected_regions=[region])["istat"].sort_index()
    baseline = pd.read_csv(archived / f"households_{region:02}.csv", index_col="id", keep_default_na=False).sort_index()
    np.testing.assert_array_equal(survey.index, baseline.index)
    np.testing.assert_allclose(survey.PESO, baseline.weight, atol=1e-8, rtol=0)
    inputs = dwelling_inputs(survey)
    params = read_appliances_data(YEAR)
    systems, cooking = service_inputs(survey, inputs.floor_area_m2, params)
    appliances = estimate_appliances_2021(survey, params)
    np.testing.assert_allclose(appliances.appliances_el_kWh, baseline.appliance_kwh)
    savings = appliance_savings(survey, appliances)
    corrected = appliances.copy()
    corrected["washing_kwh"] -= savings.washer
    corrected["dishwashing_kwh"] -= savings.dishwasher
    corrected["appliances_el_kWh"] = corrected.drop(columns="appliances_el_kWh").sum(axis=1)
    np.testing.assert_allclose(appliances.appliances_el_kWh - corrected.appliances_el_kWh,
                               savings.sum(axis=1), atol=1e-9)
    revised_gains = end_use_inputs(corrected)
    revised_gains["Electric Cookings Demand (kWh/y)"] = cooking.Electric
    rooms = survey.v1_8_mfr.map(ROOMS)
    assert rooms.notna().all()
    profile = appliance_profile_weights()
    province = baseline.province
    monthly = {code: np.zeros((12, len(FIELDS))) for code in province.unique()}

    def observe(key, prepared, usage, schedules, electric, electric_heat, useful_cooling, cooling):
        raw, system = survey.loc[key], systems.loc[key]
        main_heat, aux_heat, main_cool, aux_cool = schedules
        full_zone = [(1., main_cool, aux_cool, main_cool | aux_cool)]
        split = room_schedules((main_cool, aux_cool), raw.v5_0, raw.v5_8_new, rooms.at[key])
        user = User(str(key))
        user.substitute_istat_appliance(revised_gains.loc[key])
        lower_gains = user.appliances + user.lighting
        remaining = electric - electric_heat - cooling
        revised_remaining = remaining - savings.loc[key].sum() * profile

        def simulate(gains, zones, other_electricity):
            heat = np.zeros(8760)
            cold = np.zeros(8760)
            electricity = np.zeros(8760)
            for share, main, auxiliary, active in zones:
                target = np.minimum(np.where(main, 25. if raw.v5_0 == 1 else 26., 40.),
                                    np.where(auxiliary, 25. if raw.v5_8_new == 1 else 26., 40.))
                load = replay_zone(prepared, {**usage, "appliances": gains, "schedule_set_cooling": target}, CONFIG)
                heat += share * np.maximum(load, 0) / 1000
                delivered = share * np.maximum(-load, 0) / 1000 * active
                cold += delivered
                electricity += delivered / np.where(auxiliary & ~main & (raw.v5_8_new in (3, 5)),
                                                     2.2, system.cool_eer)
            heat *= raw.v3_0 > 0
            h_main, h_aux = allocate_heat(heat, main_heat, aux_heat, system.heat_aux_fuel != "None")
            heating_electricity = np.zeros_like(heat)
            if system.heat_fuel == "Electric":
                heating_electricity += h_main * (1 - system.heat_solar_share) / system.heat_performance
            if system.heat_aux_fuel == "Electric":
                heating_electricity += h_aux / system.heat_aux_performance
            return (other_electricity + heating_electricity + electricity, electricity, cold, heating_electricity)

        whole_rse = simulate(lower_gains, full_zone, revised_remaining)
        # A one-zone split indicates either whole-home cooling or a one-room unit in a one-room home.
        if len(split) == 1:
            room_case = (electric, cooling, useful_cooling, electric_heat)
            joint_case = whole_rse
        else:
            room_case = simulate(usage["appliances"], split, remaining)
            joint_case = simulate(lower_gains, split, revised_remaining)
        series = np.column_stack((electric, cooling, useful_cooling, electric_heat, *whole_rse, *room_case, *joint_case))
        monthly[province.at[key]] += np.add.reduceat(series, MONTH_STARTS, axis=0) * raw.PESO

    result, hourly, _ = simulate_region(survey, inputs, systems, appliances, cooking, province, weather_dir, YEAR,
                                        thermal_observer=observe)
    np.testing.assert_allclose(result.set_index("id").Electric.sort_index(), baseline.Electric, atol=1e-5, rtol=1e-8)
    np.testing.assert_allclose(hourly[:, 2], pd.read_csv(archived / f"hourly_{region:02}.csv").electric_kw,
                               atol=1e-3, rtol=1e-8)
    province_weights = baseline.groupby("province").weight.sum()
    totals = pd.concat([pd.DataFrame(values, columns=FIELDS).assign(
        region=region, province=code, month=range(1, 13), households=province_weights[code])
        for code, values in monthly.items()], ignore_index=True)
    assert np.isfinite(totals[FIELDS]).all().all()
    np.testing.assert_allclose(totals.baseline_electric.sum(), np.dot(baseline.Electric, baseline.weight))
    temporary = path.with_suffix(".tmp")
    totals.to_csv(temporary, index=False)
    temporary.replace(path)
    return region


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arera", type=Path, required=True)
    parser.add_argument("--weather", type=Path, default=ROOT / "output/weather/era5_provinces_adjusted")
    parser.add_argument("--archived", type=Path, default=ROOT / "output/native_2021/2021")
    parser.add_argument("--neb", type=Path, default=ROOT / "output/neb_comparison_20261113/national_carriers_2010_2025.csv")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(r, args.weather, args.archived, args.output) for r in range(1, 21)]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for region in executor.map(run_region, tasks):
            print(f"Verified baseline and replayed all three sensitivities for region {region}", flush=True)
    data = pd.concat([pd.read_csv(args.output / f"monthly_{r:02}.csv", keep_default_na=False) for r in range(1, 21)],
                     ignore_index=True)
    assert len(data) == 110 * 12 and not data.duplicated(["province", "month"]).any()
    data.to_csv(args.output / "monthly_model_electricity.csv", index=False)
    print(data[FIELDS].sum().div(1e9).round(5).to_string(), flush=True)
    compare(args.output, args.arera, args.neb)


if __name__ == "__main__":
    main()
