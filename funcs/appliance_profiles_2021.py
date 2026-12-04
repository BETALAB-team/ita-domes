"""Map the 2021 ISTAT appliance questionnaire to ita-domes end-use inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.datasets import survey_path


SURVEY_FIELDS = [
    "ID_RECORD", "ncomp_mfr", "v7_1a", "v7_1b", "v7_5", "v7_6", "v7_7", "v7_8", "v7_9",
    "v7_10", "v7_12b", "v7_13a", "v7_13b", "v7_13c", "v7_15", "v7_16", "v7_18a", "v7_18b",
    "v7_19", "v7_21a", "v7_21b", "v7_32", "v7_34", "v7_35", "v7_36", "v7_37", "v7_38",
]
EFFICIENCY_BY_AGE = {1: 27.5, 2: 49.5, 3: 49.5, 4: 65., 5: 85., 6: 85., 7: 102.5, 8: 65.}
FRIDGE_CAPACITY = {1: (150, 19, 5, .233, 245), 2: (250, 50, 0, .233, 245),
                   3: (400, 100, -6, .643, 191), 4: (600, 200, -12, .450, 245)}


def estimate_appliances_2021(survey, reference_parameters):
    from classes.Appliances import loadLittleAppliances
    reference = pd.read_csv(survey_path(2013), sep=";").set_index("id", drop=False)
    weight = reference.coef_red
    d = survey[SURVEY_FIELDS].apply(pd.to_numeric, errors="coerce")
    result = pd.DataFrame(index=pd.Index(d.ID_RECORD.to_numpy(dtype=int), name="id"))
    d = d.set_index("ID_RECORD")

    # The 2021 release records bulb counts but no hours per bulb category.
    power = reference_parameters["db_lights"].iloc[:2, 0].astype(float)
    result["lighting_kwh"] = 0.
    for i, (prefix, bulb) in enumerate((("q_7_2", "v7_1a"), ("q_7_4", "v7_1b"))):
        counts = reference[[prefix + block for block in "ABC"]]
        hours = ((counts * np.array([3, 7, 14])).sum(axis=1) * weight).sum() / (counts.sum(axis=1) * weight).sum()
        result["lighting_kwh"] += 330 * power.iloc[i] * d[bulb] * hours

    small, _ = loadLittleAppliances(reference.copy(), reference_parameters["db_little_appliances"])
    result["small_appliances_kwh"] = np.average(small.little_appliances_demand, weights=weight)

    owners = reference.q_8_2.gt(0) & reference.q_8_5.isin(FRIDGE_CAPACITY)
    shares = reference.loc[owners].groupby("q_8_5").coef_red.sum() / weight[owners].sum()
    multiplicity = np.average(reference.loc[owners, "q_8_2"].map({1: 1., 2: 1.3}).fillna(1.5),
                              weights=weight[owners])
    age = d.v7_6.map(EFFICIENCY_BY_AGE)
    box = d.v7_7.eq(1)
    fridge = 0.
    for capacity, share in shares.items():
        volume, box_volume, temperature, slope, intercept = FRIDGE_CAPACITY[capacity]
        volume_equivalent = ((volume - box * box_volume) * (25 - temperature) + box * box_volume * 43) / 20
        fridge += share * multiplicity * (volume_equivalent * slope + intercept + 50 * box) * age / 100
    freezer = (220 * 43 / 20 * .472 + 286) * d.v7_9.map(EFFICIENCY_BY_AGE) / 100
    result["refrigeration_kwh"] = (330 / 365 * (fridge.where(d.v7_5.eq(1), 0)
                                                 + freezer.where(d.v7_8.eq(1), 0))).round(1)

    # The audited 2021 reference uses 18 cycles per year for its less-than-weekly response.
    occasional = 18
    cycles = d[["v7_13a", "v7_13b", "v7_13c"]]
    wash = 47 * 1.8 * (cycles * np.array([.3, 1., 2.56])).sum(axis=1, min_count=3)
    result["washing_kwh"] = wash.where(d.v7_12b.ne(1), occasional * 1.8).where(d.v7_10.eq(1), 0) + d.v7_15.eq(1)
    result["drying_kwh"] = (47 * d.v7_18a).where(d.v7_18b.ne(1), occasional).where(d.v7_16.eq(1), 0)
    result["dishwashing_kwh"] = (47 * 1.5 * d.v7_21a).where(d.v7_21b.ne(1), 1.5 * occasional).where(d.v7_19.eq(1), 0)

    screens = reference_parameters["db_TVs"]
    powers = pd.to_numeric(screens.iloc[:4, 0])
    standby = pd.to_numeric(screens.iloc[:4, 1])
    order = {1: 2, 2: 3, 3: 1, 4: 0}
    power = d.v7_34.map({**{key: powers.iloc[i] for key, i in order.items()}, 5: powers.mean()})
    sb = d.v7_34.map({**{key: standby.iloc[i] for key, i in order.items()}, 5: standby.mean()})
    hours = d.v7_35.map({1: 1.5, 2: 3., 3: 5., 4: 8., 5: 12.})
    result["tv_kwh"] = (330 * (hours * power + (24 - hours) * sb)).where(d.v7_32.eq(1), 0).round(1)
    desktop, portable = (float(screens.iloc[i, 0]) for i in (5, 6))
    pc = d.v7_38.map({1: desktop, 2: portable, 3: (desktop + portable) / 2})
    result["computers_kwh"] = (d.v7_37 * pc).where(d.v7_36.eq(1), 0).round(1)
    result["standby_kwh"] = float(reference_parameters["db_standby"].iloc[0, 0]) * d.ncomp_mfr
    result["appliances_el_kWh"] = result.sum(axis=1, min_count=len(result.columns))
    if not result.index.is_unique or not np.isfinite(result).all().all() or not result.ge(0).all().all():
        raise ValueError("The 2021 appliance input produced invalid IDs or end-use totals")
    return result


def end_use_inputs(components):
    big = components[["washing_kwh", "drying_kwh", "dishwashing_kwh"]].sum(axis=1)
    screens = components.tv_kwh + components.computers_kwh
    return pd.DataFrame({
        "Lights Demand (kWh/y)": components.lighting_kwh,
        "Little Appliances Demand (kWh/y)": components.small_appliances_kwh,
        "Refrigerators Demand CE (kWh/y)": components.refrigeration_kwh,
        "Refrigerators Demand MOIRAE (kWh/y)": components.refrigeration_kwh,
        "Big Appliances Demand CE (kWh/y)": big,
        "Big Appliances Demand MOIRAE (kWh/y)": big,
        "TVs & PCs Demand (kWh/y)": screens,
        "Standby appliances (kWh/y)": components.standby_kwh,
        "Electric Cookings Demand (kWh/y)": 0.,
    })


def export_profiles(output):
    from classes.EndUse import appliance_profile_weights
    from funcs.io_functions import read_appliances_data, read_istat_data
    from funcs.main_functions import simulate_appliances

    survey = read_istat_data(2021)
    components = simulate_appliances(read_appliances_data(2021), survey)["end_uses"]
    weights = appliance_profile_weights()
    # The 2021 pilot includes lighting gains. These are zone inputs before
    # EUReCA applies its existing 0.99 fraction-to-zone coefficient.
    gain = (components.lighting_kwh + components.small_appliances_kwh + components.refrigeration_kwh
            + .1 * components[["washing_kwh", "drying_kwh", "dishwashing_kwh"]].sum(axis=1)
            + components.tv_kwh + components.computers_kwh)
    output.mkdir(parents=True, exist_ok=True)
    components.assign(internal_gains_kwh=gain).to_csv(output / "household_appliances_2021.csv")
    pd.DataFrame({"hour_of_year": np.arange(1, len(weights)+1),
                  "share_of_annual_energy": weights}).to_csv(output / "standard_hourly_shape.csv", index=False)
    print(f"Exported {len(components):,} household profiles to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    export_profiles(parser.parse_args().output)
