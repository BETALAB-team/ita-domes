"""Assemble the 2010–2025 national balance and fixed-stock scenario tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.clima_energy import FUELS, GWH_PER_KTOE, aggregate, static_inputs
from funcs.clima_hindcast import ALIGNMENT, ARM_LABELS, CTI_YEAR, REUSED, THERMAL, WEATHER_LABELS, YEARS, paired


MODELS = ("2013 before", "2013 after", "2021")
SCENARIOS = tuple((weather, arm) for weather in WEATHER_LABELS for arm in ARM_LABELS)
ROOT = Path(__file__).resolve().parents[1] / "output"


def benchmark(hindcast):
    data = pd.read_csv(hindcast / "national_energy_carriers_2010_2025.csv")
    fields = ["weather_year", "carrier", "balance_ktoe", "benchmark_source"]
    balance = data[fields].drop_duplicates().set_index(fields[:2]).sort_index()
    assert balance.index.is_unique and len(balance) == len(YEARS) * len(FUELS)
    return data, balance


def old_2013(work, previous, hindcast, archived, overrides):
    from funcs.io_functions import read_appliances_data, read_istat_data

    survey = read_istat_data(2013)["istat"]
    weights = survey.groupby("reg").coef_red.sum()
    systems = pd.read_csv(previous / "matched_systems.csv", index_col=0, keep_default_na=False)
    parameters = read_appliances_data(2013)
    original = paired(hindcast / "cti/2013", 2013)
    static, cooking = static_inputs(original, 2013, {2013: survey}, systems, parameters)
    use_cti = ~original.province.isin(overrides)
    from classes.Appliances import annual_cycles_2013

    raw = survey.loc[original.index]
    delta = 47 * raw.q_8_22 - annual_cycles_2013(raw.q_8_22)
    delta += 1.5 * (47 * raw.q_8_26 - annual_cycles_2013(raw.q_8_26))
    regional_multiplier = weights / original.groupby("region").pair_weight.sum()
    full_delta = (delta * original.pair_weight * original.region.map(regional_multiplier)).sum() / (1e6 * GWH_PER_KTOE)
    np.testing.assert_allclose(full_delta, 791.8923118473926, atol=1e-6)
    cti_path = work / "2013_before" / str(CTI_YEAR)
    cti = paired(cti_path, 2013) if (cti_path / "metadata.json").exists() else None
    if cti is not None:
        pd.testing.assert_frame_equal(cti[ALIGNMENT], original[ALIGNMENT])
    for year in YEARS:
        path = (previous / "2013_before" if year in REUSED[2013] else work / "2013_before") / str(year)
        provincial = paired(path, 2013) if (path / "metadata.json").exists() else None
        hybrid = None
        if provincial is not None:
            pd.testing.assert_frame_equal(provincial[ALIGNMENT], original[ALIGNMENT])
            if cti is not None:
                hybrid = provincial.copy()
                hybrid.loc[use_cti, THERMAL] = cti.loc[use_cti, THERMAL]
        for scenario, inputs in (("provincial", provincial), ("era5_30", hybrid)):
            full = archived.loc[(year, scenario, "full"), "model_ktoe"].reindex(FUELS).copy()
            full.Electric += full_delta
            if inputs is not None:
                check = aggregate(inputs, static, cooking, weights, "full")[list(FUELS)].sum() / GWH_PER_KTOE
                np.testing.assert_allclose(full, check, atol=1e-7)
            yield from model_rows(MODELS[0], year, scenario, "full", full)
            reduced = (pd.Series(np.nan, index=list(FUELS)) if inputs is None else
                       aggregate(inputs, static, cooking, weights, "reduced")[list(FUELS)].sum() / GWH_PER_KTOE)
            yield from model_rows(MODELS[0], year, scenario, "reduced", reduced)


def new_2021(work, native, overrides):
    from funcs.io_functions import read_istat_data

    survey = read_istat_data(2021)["istat"].sort_index()
    regions = sorted(survey.reg.unique())
    identity = ["id", "region", "province", "weight"]
    energy_columns = [*FUELS, "UnknownCentral"]

    def load(year, arm, include_regions=regions, *, use_verified_baseline=True):
        prefix = "he_households" if arm == "reduced" else "households"
        directory = work / "2021" / str(year)
        if year == 2021 and arm == "full" and use_verified_baseline:
            directory = native
        paths = [directory / f"{prefix}_{region:02}.csv" for region in include_regions]
        if not all(path.exists() for path in paths):
            return None
        return pd.concat([pd.read_csv(path, keep_default_na=False, usecols=identity + energy_columns)
                          for path in paths], ignore_index=True).set_index("id").sort_index()

    reference = load(2021, "full")
    np.testing.assert_array_equal(reference.index, survey.index)
    np.testing.assert_allclose(reference.weight, survey.PESO, rtol=0, atol=1e-8)
    replay = load(2021, "full", use_verified_baseline=False)
    if replay is not None:
        pd.testing.assert_frame_equal(replay, reference, check_exact=False, atol=1e-7, rtol=1e-9)
    cti_ids = reference.index[~reference.province.isin(overrides)]
    cti_regions = set(reference.loc[cti_ids, "region"])
    cti = {arm: load(CTI_YEAR, arm, sorted(cti_regions)) for arm in ARM_LABELS}
    for part in cti.values():
        if part is not None:
            pd.testing.assert_frame_equal(part[identity[1:]], reference.loc[cti_ids, identity[1:]])
    for year in YEARS:
        for arm in ARM_LABELS:
            provincial = load(year, arm)
            hybrid = None
            if provincial is not None:
                pd.testing.assert_frame_equal(provincial[identity[1:]], reference[identity[1:]])
                if cti[arm] is not None:
                    hybrid = provincial.copy()
                    hybrid.loc[cti_ids, energy_columns] = cti[arm].loc[cti_ids, energy_columns]
            for scenario, inputs in (("provincial", provincial), ("era5_30", hybrid)):
                if inputs is None:
                    values = pd.Series(np.nan, index=list(FUELS))
                else:
                    energy = inputs[energy_columns]
                    assert np.isfinite(energy).all().all() and energy.ge(0).all().all()
                    values = energy.mul(inputs.weight, axis=0).sum() / (GWH_PER_KTOE * 1e6)
                    # Follow the 2013 convention for central systems with unknown fuel.
                    values["DH"] += values.pop("UnknownCentral")
                yield from model_rows(MODELS[2], year, scenario, arm, values)


def model_rows(model, year, scenario, arm, values):
    for carrier, value in values.items():
        yield {"model": model, "weather_year": year, "scenario": scenario, "approach": arm,
               "carrier": carrier, "model_ktoe": value}


def assemble(work, previous, hindcast, native, native_setup, *, require_complete=False):
    overrides = set(json.loads(native_setup.read_text(encoding="utf-8"))["replaced_from_CTI"]["2013"])
    assert len(overrides) == 30
    data, balance = benchmark(hindcast)
    after = data.loc[data.survey_year.eq(2013)].copy().assign(model=MODELS[1])
    archived = after.set_index(["weather_year", "scenario", "approach", "carrier"]).sort_index()
    columns = ["model", "weather_year", "scenario", "approach", "carrier", "model_ktoe"]
    rows = pd.concat([pd.DataFrame(old_2013(work, previous, hindcast, archived, overrides)),
                      after[columns], pd.DataFrame(new_2021(work, native, overrides))], ignore_index=True)
    keys = columns[:-1]
    assert not rows.duplicated(keys).any() and len(rows) == 3 * len(YEARS) * len(SCENARIOS) * len(FUELS)
    rows = rows.join(balance, on=["weather_year", "carrier"], validate="many_to_one")
    if require_complete and rows.model_ktoe.isna().any():
        missing = rows.loc[rows.model_ktoe.isna(), keys[:-1]].drop_duplicates()
        raise ValueError("National simulations still pending:\n" + missing.to_string(index=False))
    rows["difference_ktoe"] = rows.model_ktoe - rows.balance_ktoe
    rows["difference_pct"] = 100 * rows.difference_ktoe / rows.balance_ktoe
    rows.to_csv(work / "national_carriers_2010_2025.csv", index=False)
    rows.to_json(work / "national_carriers_2010_2025.json", orient="records", double_precision=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--previous", type=Path, default=ROOT / "clima_provinces_20261111")
    parser.add_argument("--hindcast", type=Path, default=ROOT / "clima_hindcast_20261111")
    parser.add_argument("--native", type=Path, default=ROOT / "native_2021/2021")
    parser.add_argument("--native-setup", type=Path, default=ROOT / "clima_native_replication_20261111/setup.json")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    assemble(args.work, args.previous, args.hindcast, args.native, args.native_setup,
             require_complete=args.require_complete)
