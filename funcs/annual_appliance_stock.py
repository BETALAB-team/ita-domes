"""Apply year-specific appliance inputs to archived ITA-DOMES weather simulations."""

import argparse
import calendar
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.clima_energy import FUELS, GWH_PER_KTOE, static_inputs
from funcs.clima_hindcast import REUSED, YEARS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "output"
UNIT = GWH_PER_KTOE * 1e6
APPLIANCES = ["washer", "dishwasher"]
# EU Ecodesign review tables 4-6 (washers) and 4-7 (dishwashers), ECO case.
# Electricity in TWh and service in Mt of laundry or billions of place settings.
EIA = {
    "washer": ([36, 27, 23], [111, 121, 124], 0.50),
    "dishwasher": ([15, 18, 21], [132, 197, 257], 0.90),
}
ANCHOR = 2021


def appliance_rates():
    rates = pd.DataFrame(index=pd.Index(YEARS, name="weather_year"))
    for appliance, (electricity, service, rse) in EIA.items():
        intensity = np.array(electricity) / np.array(service)
        annual = np.interp(YEARS, [2010, 2020, 2030], intensity)
        rates[appliance] = annual / annual[YEARS.index(ANCHOR)] * rse
    return rates


def weights_2013(pairs, survey):
    population = survey.groupby("reg").coef_red.sum()
    expansion = population / pairs.groupby("region").pair_weight.sum()
    return pairs.pair_weight * pairs.region.map(expansion)


def a2013(survey, parameters):
    from classes.Appliances import annual_cycles_2013, loadAppliances_CE

    values, _ = loadAppliances_CE(survey.copy(), parameters["db_appliances"])
    regular = survey.q_8_14.ne(98) & survey.q_8_14.gt(0)
    return pd.DataFrame({
        "old_washer": (values.WashingMachine_demand - survey.q_8_17).where(regular, 0),
        "washer_cycles": (47 * survey.q_8_14).where(regular, 0),
        "old_dishwasher": values.Dishwasher_demand,
        "dishwasher_cycles": annual_cycles_2013(survey.q_8_26),
    })


def a2021(survey, parameters):
    from funcs.appliance_profiles_2021 import estimate_appliances_2021
    from funcs.sensitivity_2021 import appliance_savings

    values = estimate_appliances_2021(survey, parameters)
    regular = survey.v7_10.eq(1) & survey.v7_12b.ne(1)
    changes = pd.DataFrame({
        "old_washer": (values.washing_kwh - survey.v7_15.eq(1)).where(regular, 0),
        "washer_cycles": (47 * survey.v7_12a).where(regular, 0),
        "old_dishwasher": values.dishwashing_kwh,
        "dishwasher_cycles": values.dishwashing_kwh / 1.5,
    })
    np.testing.assert_allclose(delta(changes, appliance_rates().loc[ANCHOR]),
                               -appliance_savings(survey, values), atol=1e-10)
    return changes


def delta(inputs, rates):
    return pd.DataFrame({
        a: rates[a] * inputs[f"{a}_cycles"] - inputs[f"old_{a}"] for a in APPLIANCES
    }, index=inputs.index)


def load_2013(year):
    directory = (RUNS / "clima_provinces_20261111/2013_after" if year in REUSED[2013]
                 else RUNS / "clima_hindcast_20261111/provincial/2013")
    return pd.read_csv(directory / str(year) / "paired_results.csv",
                       index_col="id", keep_default_na=False).sort_index()


def load_2021(year, arm):
    directory = RUNS / "neb_comparison_20261113/2021" / str(year)
    if year == 2021 and arm == "full":
        directory = RUNS / "native_2021/2021"
    prefix = "households" if arm == "full" else "he_households"
    fields = ["id", "province", "region", "weight", "appliance_kwh", "cooling_kwh",
              *FUELS, "UnknownCentral"]
    return pd.concat([
        pd.read_csv(directory / f"{prefix}_{region:02d}.csv", usecols=fields, keep_default_na=False)
        for region in range(1, 21)
    ]).set_index("id").sort_index()


def legacy_ledger(pairs, static, cooking, arm):
    heat = pairs[f"{arm}_heating_kwh"] * static.heat_factor
    dhw = static.dhw_useful * static.dhw_factor
    final = pd.DataFrame(index=pairs.index)
    for fuel in FUELS:
        final[fuel] = heat.where(static.heat_fuel.eq(fuel), 0) + dhw.where(static.dhw_fuel.eq(fuel), 0)
        if fuel in cooking:
            final[fuel] += cooking[fuel]
    final["Electric"] += pairs[f"{arm}_appliance_kwh"] + pairs[f"{arm}_cooling_kwh"] / 2.2
    final["cooling_useful"] = pairs[f"{arm}_cooling_kwh"]
    return final


def aggregate(ledger, identity, changes, survey_year, year, arm):
    columns = [*FUELS, "cooling_useful", *APPLIANCES]
    weighted = ledger.join(changes)[columns].mul(identity.weight, axis=0)
    result = weighted.assign(households=identity.weight).groupby([identity.province, identity.region]).sum()
    result.index.names = ["province", "region"]
    return result.reset_index().assign(survey_year=survey_year, weather_year=year, approach=arm)


def grouped_changes(changes, region, weights, total):
    """Use regional end-use fractions, the allocation rule for the E-group total."""
    numerator = changes.mul(weights, axis=0).groupby(region).sum()
    denominator = total.mul(weights).groupby(region).sum()
    fractions = numerator.div(denominator, axis=0)
    return fractions


def try_fit_cooling():
    """Fit a bounded mix of the existing full-zone and one-room cooling runs."""
    coupled = RUNS / "sensitivity_2021_coupled_20261117"
    model = pd.read_csv(coupled / "monthly_model_electricity.csv", keep_default_na=False)
    arera = pd.read_csv(coupled / "arera_provinces/arera_provincial_monthly_comparison.csv",
                        keep_default_na=False)
    campaigns = {"All domestic meters": 0, "Resident meters, >1.5–3 kW": 1}
    arera["priority"] = arera.benchmark.map(campaigns)
    # The resident band supplies coverage. A separate all-meter-only fit is reported.
    preferred = arera.sort_values("priority").drop_duplicates(["province", "month"])
    data = model.merge(preferred[["province", "month", "benchmark", "arera_kwh_per_meter"]],
                       on=["province", "month"], validate="one_to_one")
    pairs = []
    for (province, region), frame in data.groupby(["province", "region"]):
        source = frame.set_index("month")
        m = source[["appliance_only_electric", "combined_electric"]].div(source.households, axis=0)
        m["arera"] = source.arera_kwh_per_meter
        days = pd.Series({month: calendar.monthrange(ANCHOR, month)[1] for month in m.index})
        shoulder = [4, 5, 9, 10]
        anomalies = m.div(days, axis=0) - m.loc[shoulder].sum() / days.loc[shoulder].sum()
        s = anomalies.loc[[6, 7, 8]].reset_index().assign(province=province, region=region,
                                                          benchmark=source.benchmark.iloc[0])
        pairs.append(s)
    summer = pd.concat(pairs, ignore_index=True)
    summer["split_delta"] = summer.combined_electric - summer.appliance_only_electric

    def fit(sample):
        direction = sample.split_delta
        target = sample.arera - sample.appliance_only_electric
        return float(np.clip(direction.dot(target) / direction.dot(direction), 0, 1))

    fitted = fit(summer)
    measured_only = fit(summer[summer.benchmark.eq("All domestic meters")])
    for region in summer.region.unique():
        other = summer.region.ne(region)
        summer.loc[~other, "held_out_split_weight"] = fit(summer.loc[other])
    summer["held_out_modeled"] = summer.appliance_only_electric + summer.held_out_split_weight * summer.split_delta
    summer["fitted_modeled"] = summer.appliance_only_electric + fitted * summer.split_delta
    summary = []
    for label, source in (("preferred_meter_group", summer),
                          ("all_domestic_meters", summer[summer.benchmark.eq("All domestic meters")])):
        for field in ["appliance_only_electric", "combined_electric", "fitted_modeled", "held_out_modeled"]:
            error = source[field] - source.arera
            summary.append(dict(comparison=label, case=field, provinces=source.province.nunique(),
                                bias_kwh_per_day=error.mean(), rmse_kwh_per_day=np.sqrt(np.mean(error ** 2))))
    profile = data.assign(
        modeled_appliance_only_kwh_per_household=data.appliance_only_electric / data.households,
        modeled_calibrated_kwh_per_household=(
            data.appliance_only_electric + fitted * (data.combined_electric - data.appliance_only_electric)
        ) / data.households,
        modeled_baseline_kwh_per_household=data.baseline_electric / data.households,
    )
    archive = model.groupby("province").sum(numeric_only=True)
    return fitted, measured_only, summer, pd.DataFrame(summary), profile, archive


def annual_tables(output):
    from funcs.io_functions import read_appliances_data, read_istat_data

    output.mkdir(parents=True, exist_ok=True)
    surveys = {wave: read_istat_data(wave)["istat"].sort_index() for wave in (2013, 2021)}
    inputs = {wave: builder(surveys[wave], read_appliances_data(wave))
              for wave, builder in ((2013, a2013), (2021, a2021))}
    for wave, values in inputs.items():
        if not np.isfinite(values.to_numpy()).all() or not values.drop(columns="old_washer").ge(0).all().all():
            raise ValueError(f"Invalid appliance data in the {wave} household survey")
    rates = appliance_rates()
    rates.to_csv(output / "annual_appliance_kwh_per_cycle.csv")

    base_2013 = load_2013(2013)
    systems = pd.read_csv(RUNS / "clima_provinces_20261111/matched_systems.csv", index_col=0,
                          keep_default_na=False)
    static, cooking = static_inputs(base_2013, 2013, surveys, systems, read_appliances_data(2013))
    key_2013 = base_2013[["province", "region"]].copy()
    key_2013["weight"] = weights_2013(base_2013, surveys[2013])
    reference_2021 = load_2021(2021, "full")
    key_2021 = reference_2021[["province", "region", "weight"]]
    np.testing.assert_allclose(key_2021.weight, surveys[2021].PESO.reindex(key_2021.index), atol=1e-8)
    fitted, all_only, summers, scores, monthly, anchor = try_fit_cooling()
    summers.to_csv(output / "arera_2021_regional_holdout.csv", index=False)
    scores.to_csv(output / "arera_2021_fit_summary.csv", index=False)
    monthly[["province", "region", "month", "benchmark", "arera_kwh_per_meter",
             "modeled_baseline_kwh_per_household", "modeled_appliance_only_kwh_per_household",
             "modeled_calibrated_kwh_per_household"]].to_csv(output / "arera_2021_monthly_fit.csv", index=False)
    print(f"ARERA split weight {fitted:.5f}; all-meter-only weight {all_only:.5f}", flush=True)

    annual = []
    reference_keys = ["province", "region", "pair_weight", "model_id"]
    for year, row in rates.iterrows():
        delta13 = delta(inputs[2013].loc[base_2013.index], row)
        delta21 = delta(inputs[2021].loc[reference_2021.index], row)
        fractions13 = grouped_changes(delta13, key_2013.region, key_2013.weight, base_2013.full_appliance_kwh)
        fractions21 = grouped_changes(delta21, key_2021.region, key_2021.weight, reference_2021.appliance_kwh)
        old = load_2013(year)
        pd.testing.assert_frame_equal(old[reference_keys], base_2013[reference_keys])
        for arm in ("full", "reduced"):
            new = load_2021(year, arm)
            pd.testing.assert_frame_equal(new[key_2021.columns], key_2021)
            old_change = (delta13 if arm == "full" else
                          fractions13.reindex(key_2013.region).set_axis(old.index).mul(old.reduced_appliance_kwh, axis=0))
            new_change = (delta21 if arm == "full" else
                          fractions21.reindex(key_2021.region).set_axis(new.index).mul(new.appliance_kwh, axis=0))
            new["DH"] += new.UnknownCentral
            new["cooling_useful"] = new.cooling_kwh
            annual.append(aggregate(legacy_ledger(old, static, cooking, arm), key_2013, old_change, 2013, year, arm))
            annual.append(aggregate(new, key_2021, new_change, 2021, year, arm))
        print(f"Aggregated the {year} weather runs", flush=True)

    combined = pd.concat(annual, ignore_index=True)
    assert len(combined) == len(YEARS) * 4 * 110
    combined["baseline_electric_kwh"] = combined.Electric
    combined["appliance_adjusted_electric_kwh"] = combined.Electric + combined[APPLIANCES].sum(axis=1)
    combined["cooling_adjusted_electric_kwh"] = np.nan
    eligible = combined.survey_year.eq(2021) & combined.approach.eq("full")
    target_rows = eligible & combined.weather_year.eq(ANCHOR)
    checked = combined.loc[target_rows].set_index("province").reindex(anchor.index)
    np.testing.assert_allclose(checked.baseline_electric_kwh, anchor.baseline_electric, atol=0.03)
    np.testing.assert_allclose(checked.cooling_useful, anchor.baseline_useful_cooling, atol=0.03)
    # Anchor uses the coupled replay. Other years transfer its provincial change in cooling
    # electricity per kWh of sensible cooling to each year's archived weather load.
    change_per_useful = (
        (anchor.combined_cooling - anchor.rse_cooling)
        .div(anchor.baseline_useful_cooling.where(anchor.baseline_useful_cooling.gt(0)))
        .fillna(0)
    )
    projected = eligible & ~target_rows
    combined.loc[projected, "cooling_adjusted_electric_kwh"] = (
        combined.loc[projected, "appliance_adjusted_electric_kwh"] + fitted
        * combined.loc[projected, "cooling_useful"]
        * combined.loc[projected, "province"].map(change_per_useful)
    )
    combined.loc[target_rows, "cooling_adjusted_electric_kwh"] = combined.loc[target_rows, "province"].map(
        anchor.appliance_only_electric + fitted * (anchor.combined_electric - anchor.appliance_only_electric)
    )
    combined["cooling_adjustment_method"] = ""
    combined.loc[projected, "cooling_adjustment_method"] = "2021 coefficient times annual sensible cooling"
    combined.loc[target_rows, "cooling_adjustment_method"] = "2021 coupled replay"
    combined = combined.rename(columns={"washer": "washer_change_kwh", "dishwasher": "dishwasher_change_kwh",
                                        "cooling_useful": "baseline_useful_cooling_kwh"}).drop(columns="Electric")
    combined.to_csv(output / "provincial_annual_energy.csv", index=False)

    baseline = pd.read_csv(RUNS / "neb_comparison_20261113/national_carriers_2010_2025.csv")
    baseline = baseline.loc[baseline.model.isin(["2013 after", "2021"])].copy()
    baseline["survey_year"] = baseline.model.map({"2013 after": 2013, "2021": 2021})
    keys = ["survey_year", "weather_year", "approach"]
    fields = ["washer_change_kwh", "dishwasher_change_kwh",
              "baseline_electric_kwh", "cooling_adjusted_electric_kwh", *[f for f in FUELS if f != "Electric"]]
    national = combined.groupby(keys)[fields].sum(min_count=1) / UNIT
    ledger = national[[*([f for f in FUELS if f != "Electric"]), "baseline_electric_kwh"]]
    for fuel in FUELS:
        check = baseline.loc[baseline.scenario.eq("provincial") & baseline.carrier.eq(fuel)].set_index(keys)
        actual = ledger["baseline_electric_kwh" if fuel == "Electric" else fuel]
        np.testing.assert_allclose(actual, check.model_ktoe.reindex(actual.index), atol=1e-6)
    assert len(baseline) == len(YEARS) * 2 * 4 * len(FUELS)
    national = national.rename(columns={"washer_change_kwh": "washer_delta_ktoe",
                                       "dishwasher_change_kwh": "dishwasher_delta_ktoe",
                                       "cooling_adjusted_electric_kwh": "appliance_and_cooling_ktoe"})
    national = national[["washer_delta_ktoe", "dishwasher_delta_ktoe", "appliance_and_cooling_ktoe"]]
    result = baseline.merge(national.reset_index(), on=keys, validate="many_to_one")
    electric = result.carrier.eq("Electric")
    result.loc[~electric, ["washer_delta_ktoe", "dishwasher_delta_ktoe"]] = 0
    result.loc[~(electric & result.scenario.eq("provincial")), "appliance_and_cooling_ktoe"] = np.nan
    result["appliance_adjusted_ktoe"] = result.model_ktoe + result.washer_delta_ktoe + result.dishwasher_delta_ktoe
    result["adjusted_neb_gap_ktoe"] = result.appliance_adjusted_ktoe - result.balance_ktoe
    result["combined_neb_gap_ktoe"] = result.appliance_and_cooling_ktoe - result.balance_ktoe
    result.to_csv(output / "national_annual_energy_and_neb.csv", index=False)
    result.loc[electric].to_csv(output / "national_annual_electricity.csv", index=False)
    pd.Series({"split_weight_preferred_meter_group": fitted, "split_weight_all_meter_subset": all_only},
              name="weight").to_csv(output / "arera_2021_fitted_cooling_weight.csv")
    return result, rates


def figures(result, rates, output):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), sharey=True, layout="constrained")
    for ax, wave in zip(axes, [2013, 2021]):
        values = result.query("survey_year == @wave and approach == 'full' and scenario == 'provincial' and carrier == 'Electric'")
        x = values.weather_year
        ax.plot(x, values.balance_ktoe, color="#252525", marker="o", markersize=3, label="NEB")
        ax.plot(x, values.model_ktoe, color="#456286", ls=":", label="Archived simulation")
        ax.plot(x, values.appliance_adjusted_ktoe, color="#14786f", label="Annual appliance efficiency")
        if wave == 2021:
            ax.plot(x, values.appliance_and_cooling_ktoe, "--", color="#9b502f", label="Appliances + ARERA cooling fit")
        ax.set(title=f"{wave} ISTAT households", xlabel="Weather year")
        ax.set_xticks(YEARS[::3])
        ax.grid(axis="y", alpha=0.22)
        ax.legend(loc="best", frameon=False, fontsize=8)
    axes[0].set_ylabel("Residential electricity (ktoe)")
    fig.savefig(output / "annual_electricity_vs_neb.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    rates.rename(columns={"washer": "Washing machine", "dishwasher": "Dishwasher"}).plot(
        ax=ax, color=["#456286", "#14786f"], linewidth=2)
    ax.axvline(ANCHOR, color="#8b8b8b", ls="--", lw=1)
    ax.set(title="Estimated electricity per cycle", xlabel="Year", ylabel="kWh/cycle")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(output / "annual_appliance_efficiency.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    values, efficiency = annual_tables(args.output)
    figures(values, efficiency, args.output)
