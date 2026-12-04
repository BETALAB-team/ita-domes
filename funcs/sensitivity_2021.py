"""Test appliance electricity per cycle and cooling coverage in the 2021 Full stock."""

import argparse
import calendar
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.appliance_profiles_2021 import estimate_appliances_2021
from funcs.io_functions import read_appliances_data, read_istat_data
from funcs.stock_2021 import ROOT, dwelling_inputs, service_inputs, simulate_region


YEAR = 2021
MONTH_STARTS = np.r_[0, np.cumsum([24 * calendar.monthrange(YEAR, month)[1] for month in range(1, 12)])]
ROOMS = {**{number: number for number in range(1, 16)}, 16: 18, 17: 23, 18: 26}
MEASURES = ["baseline_electric", "baseline_cooling", "one_room_cooling", "rse_washer_saving", "rse_dishwasher_saving"]
SCENARIOS = {
    "baseline_electric": "Original model",
    "appliance_only_electric": "RSE appliance cycles",
    "cooling_only_electric": "Single-room cooling",
    "combined_electric": "Both changes",
}


def appliance_savings(survey, appliances):
    regular = survey.v7_10.eq(1) & survey.v7_12b.ne(1)
    weekly = survey[["v7_13a", "v7_13b", "v7_13c"]].sum(axis=1).where(regular, 0)
    np.testing.assert_array_equal(weekly.loc[regular], survey.loc[regular, "v7_12a"])
    regular_washing = appliances.washing_kwh - survey.v7_15.eq(1)
    return pd.DataFrame({
        "washer": (regular_washing - 47 * weekly * .50).where(regular, 0),
        "dishwasher": appliances.dishwashing_kwh * (1 - .90 / 1.50),
    })


def run_region(arguments):
    region, weather_dir, archived, output = arguments
    from classes.EndUse import appliance_profile_weights
    from funcs import main_functions

    cache = output / f"monthly_{region:02}.csv"
    if cache.exists():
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
    rooms = survey.v1_8_mfr.map(ROOMS)
    if rooms.isna().any():
        raise ValueError("Unmapped ISTAT room-count category")
    month_share = np.add.reduceat(appliance_profile_weights(), MONTH_STARTS)
    monthly = {province: np.zeros((12, len(MEASURES))) for province in baseline.province.unique()}
    household_inputs = {
        key: (row.province, row.weight, rooms[key], survey.at[key, "v5_0"] == 1,
              survey.at[key, "v5_8_new"] == 1, savings.loc[key].to_numpy())
        for key, row in baseline[["province", "weight"]].iterrows()
    }

    def observe(key, electric, cooling, main_on, auxiliary_on):
        province, weight, room_count, main_whole, auxiliary_whole, saving = household_inputs[key]
        whole = (main_on & main_whole) | (auxiliary_on & auxiliary_whole)
        active_rooms = main_on.astype(int) + auxiliary_on
        # Area-proportional sensitivity. One equal-area room per active
        # single-room unit, up to two distinct rooms if both units operate.
        coverage = np.where(whole, 1., np.minimum(1., active_rooms / room_count))
        signals = np.column_stack((electric, cooling, cooling * coverage))
        monthly[province][:, :3] += np.add.reduceat(signals, MONTH_STARTS, axis=0) * weight
        monthly[province][:, 3:] += np.outer(month_share, saving) * weight

    result, hourly, _ = simulate_region(survey, inputs, systems, appliances, cooking, baseline.province,
                                        weather_dir, YEAR, electricity_observer=observe)
    electric = result.set_index("id").Electric.sort_index()
    np.testing.assert_allclose(electric, baseline.Electric, atol=1e-5, rtol=1e-8)
    archived_hourly = pd.read_csv(archived / f"hourly_{region:02}.csv").electric_kw
    np.testing.assert_allclose(hourly[:, 2], archived_hourly, atol=1e-3, rtol=1e-8)

    frames = []
    for province, matrix in monthly.items():
        frame = pd.DataFrame(matrix, columns=MEASURES).assign(
            region=region, province=province, month=range(1, 13),
            households=baseline.loc[baseline.province.eq(province), "weight"].sum(),
        )
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True)
    assert (results.one_room_cooling <= results.baseline_cooling + 1e-6).all()
    np.testing.assert_allclose(results.baseline_electric.sum(), np.dot(baseline.Electric, baseline.weight))
    temporary = cache.with_suffix(".tmp")
    results.to_csv(temporary, index=False)
    temporary.replace(cache)
    return region


def summarize(output):
    frames = [pd.read_csv(output / f"monthly_{region:02}.csv", keep_default_na=False) for region in range(1, 21)]
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(["province", "month"]).any()
    cooling_saving = data.baseline_cooling - data.one_room_cooling
    appliance_saving = data.rse_washer_saving + data.rse_dishwasher_saving
    data["appliance_only_electric"] = data.baseline_electric - appliance_saving
    data["cooling_only_electric"] = data.baseline_electric - cooling_saving
    data["combined_electric"] = data.appliance_only_electric - cooling_saving
    data.to_csv(output / "monthly_model_electricity.csv", index=False)
    print(data.select_dtypes("number").drop(columns=["month", "region", "households"]).sum().div(1e9).to_string(), flush=True)


def compare(output, arera_file, neb_file):
    from funcs.clima_energy import GWH_PER_KTOE

    data = pd.read_csv(output / "monthly_model_electricity.csv", keep_default_na=False)
    totals = data.drop(columns=["province", "region"]).groupby("month").sum()
    national = pd.read_csv(neb_file, dtype={"model": str})
    matches = national.loc[(national.model == "2021") & (national.weather_year == YEAR) &
                           (national.scenario == "provincial") & (national.approach == "full") &
                           (national.carrier == "Electric")]
    assert len(matches) == 1
    benchmark = matches.iloc[0]
    np.testing.assert_allclose(totals.baseline_electric.sum() / (1e6 * GWH_PER_KTOE), benchmark.model_ktoe)
    annual = totals[list(SCENARIOS)].sum() / (1e6 * GWH_PER_KTOE)
    cooling_cases = ["baseline_cooling", "rse_cooling", "one_room_cooling", "combined_cooling"]
    if "rse_cooling" not in totals:
        cooling_cases = ["baseline_cooling", "baseline_cooling", "one_room_cooling", "one_room_cooling"]
    cooling = totals[cooling_cases].sum() / (1e6 * GWH_PER_KTOE)
    result = pd.DataFrame({
        "scenario": SCENARIOS.values(),
        "modeled_ktoe": annual.to_numpy(),
        "NEB_ktoe": benchmark.balance_ktoe,
        "change_from_baseline_ktoe": (annual - annual.iloc[0]).to_numpy(),
        "NEB_gap_ktoe": (annual - benchmark.balance_ktoe).to_numpy(),
        "NEB_gap_percent": (100 * (annual / benchmark.balance_ktoe - 1)).to_numpy(),
        "modeled_cooling_ktoe": cooling.to_numpy(),
    })
    result.to_csv(output / "annual_neb_comparison.csv", index=False)
    print(result.round(2).to_string(index=False), flush=True)

    arera = pd.read_csv(arera_file, sep="\t", decimal=",")
    dates = pd.Timestamp("1960-01-01") + pd.to_timedelta(arera.Annomese, unit="D")
    np.testing.assert_array_equal(dates, pd.date_range("2021-01-01", periods=12, freq="MS"))
    monthly = totals[list(SCENARIOS)].div(totals.households, axis=0)
    monthly["arera_all_domestic"] = arera["Prelievo medio"].to_numpy()
    monthly.to_csv(output / "monthly_arera_comparison.csv")
    days = pd.Series({month: calendar.monthrange(YEAR, month)[1] for month in monthly.index})
    shoulder = [4, 5, 9, 10]
    summer = [6, 7, 8]
    daily = monthly.div(days, axis=0)
    anomalies = daily - monthly.loc[shoulder].sum() / days.loc[shoulder].sum()
    summer_uplift = monthly.loc[summer].sum() / days.loc[summer].sum() - monthly.loc[shoulder].sum() / days.loc[shoulder].sum()
    seasonal_rmse = (anomalies.sub(anomalies.arera_all_domestic, axis=0).pow(2).loc[summer].mean()).pow(.5)
    seasonal = pd.DataFrame({"summer_uplift_kwh_per_day": summer_uplift, "summer_shape_rmse_kwh_per_day": seasonal_rmse})
    seasonal.to_csv(output / "summer_arera_comparison.csv")
    print(seasonal.round(4).to_string(), flush=True)

    import matplotlib.pyplot as plt

    variants = {
        "arera_all_domestic": ("ARERA domestic meters", "#222222", "o"),
        "baseline_electric": (SCENARIOS["baseline_electric"], "#355E8B", None),
        "cooling_only_electric": (SCENARIOS["cooling_only_electric"], "#A04C32", None),
    }
    if "combined_cooling" in totals:
        variants["combined_electric"] = (SCENARIOS["combined_electric"], "#20776B", None)
    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained")
    for key, (label, color, marker) in variants.items():
        axes[0].plot(daily.index, daily[key], label=label, color=color, marker=marker, markersize=3.5)
        axes[1].plot(anomalies.index, anomalies[key], color=color, marker=marker, markersize=3.5)
    axes[0].set(title="Monthly electricity", ylabel="kWh/day per household or meter")
    axes[1].set(title="Change from spring/autumn baseline", ylabel="kWh/day above baseline")
    axes[1].axhline(0, lw=.8, color="#9B9B9B")
    for axis in axes:
        axis.set_xticks(range(1, 13), calendar.month_abbr[1:], rotation=45)
        axis.axvspan(5.5, 8.5, alpha=.12, color="#C89642", lw=0)
        axis.grid(axis="y", alpha=.22)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(output / "arera_cooling_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weather", type=Path, default=ROOT / "output/weather/era5_provinces_adjusted")
    parser.add_argument("--archived", type=Path, default=ROOT / "output/native_2021/2021")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--regions", type=int, nargs="+", default=list(range(1, 21)))
    parser.add_argument("--arera", type=Path, help="Compare completed runs to the exported ARERA monthly TSV")
    parser.add_argument("--neb", type=Path, default=ROOT / "output/neb_comparison_20261113/national_carriers_2010_2025.csv")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.arera is not None:
        compare(args.output, args.arera, args.neb)
        return
    tasks = [(region, args.weather, args.archived, args.output) for region in args.regions]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for region in executor.map(run_region, tasks):
            print(f"Verified 2021 baseline and calculated alternatives for region {region}", flush=True)
    if all((args.output / f"monthly_{region:02}.csv").exists() for region in range(1, 21)):
        summarize(args.output)


if __name__ == "__main__":
    main()
