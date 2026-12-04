"""Survey-based hourly secondary biomass inputs for the 2013 stock."""

from pathlib import Path

import numpy as np
import pandas as pd

from funcs.datasets import survey_path
from funcs.aux_functions import fascia_climatica

ROOT = Path(__file__).resolve().parents[1]
SPACE_HEATING = "ABCDF"


def biomass_users(survey):
    wood = survey.q_6_3.eq(1) & survey[[f"q_6_10{x}" for x in SPACE_HEATING]].eq(1).any(axis=1)
    pellet = survey.q_6_12.eq(1) & survey[[f"q_6_16{x}" for x in SPACE_HEATING]].eq(1).any(axis=1)
    return pd.DataFrame({"wood": wood, "pellet": pellet})


def reference_inputs(survey):
    hours = survey[["q_3_11A", "q_3_11B", "q_3_11C"]].astype(float)
    valid = hours.sum(axis=1).gt(0) & hours.le(8).all(axis=1)
    fallback = hours.loc[valid].groupby(survey.loc[valid, "reg"]).median()
    fallback = fallback.reindex(survey.reg.unique()).fillna(hours.loc[valid].median()).fillna(
        pd.Series([3., 3., 2.], index=hours.columns)
    )
    generation = pd.read_excel(
        ROOT / "resources/HVAC_data/Impianti.xlsx",
        sheet_name="Generation_eta", skiprows=3, index_col=[0, 1], usecols="A:D"
    )
    coefficients = generation.loc["biomass", "AF 94"]
    efficiency = float((coefficients["c1"] + coefficients["c2"] * np.log10(20.)) / 100)
    if not 0 < efficiency <= 1:
        raise ValueError("Invalid secondary stove efficiency")
    return fallback, efficiency


def configure_household(row, house, references, overlap_share=.5):
    from classes.EndUse import User
    from funcs.stock_2021 import seasonal_operation

    services = house["Building_services"]
    known_fuels = {"NaturalGas", "Gasoline", "LPG", "Electric", "DH", "Oil", "Coke"}
    if services["heating_fuel"] not in known_fuels:
        return None, None
    wood = row.q_6_3 == 1 and any(row[f"q_6_10{x}"] == 1 for x in SPACE_HEATING)
    pellet = row.q_6_12 == 1 and any(row[f"q_6_16{x}"] == 1 for x in SPACE_HEATING)
    if not (wood or pellet):
        return None, None
    if not 0 <= overlap_share <= 1:
        raise ValueError("The simultaneous secondary heat share must be between zero and one")
    fallback, stove_efficiency = references
    main_hours = row[["q_3_11A", "q_3_11B", "q_3_11C"]].to_numpy(dtype=float)
    if main_hours.sum() <= 0 or not np.isfinite(main_hours).all():
        main_hours = fallback.loc[row.reg].to_numpy(dtype=float)
    if main_hours.sum() <= 0:
        main_hours = np.array([3., 3., 2.])
    reported_hours = float(row.q_3_16)
    hours_imputed = not (np.isfinite(reported_hours) and 0 < reported_hours <= 24)
    daily_hours = float(main_hours.sum()) if hours_imputed else reported_hours
    # Retain the main system's reported distribution across the three daily blocks.
    blocks = main_hours * daily_hours / main_hours.sum()
    for _ in range(3):
        excess = np.maximum(blocks - 8., 0.).sum()
        blocks = np.minimum(blocks, 8.)
        capacity = 8. - blocks
        if excess > 0 and capacity.sum() > 0:
            blocks += excess * capacity / capacity.sum()
    frequency = int(row.q_3_15) if np.isfinite(row.q_3_15) else 0
    frequency_imputed = frequency not in range(1, 6)
    if frequency_imputed:
        frequency = int(row.q_3_10) if row.q_3_10 in range(1, 6) else 1
    user = User(str(row.name))
    active = seasonal_operation(
        user, blocks, frequency, user.periodi_risc[fascia_climatica(row.reg)],
        int(row.name), fractional=True
    )
    main_on = np.asarray(house["Use_info"]["schedule_set_heating"]) >= 21.
    allocation = active.astype(float) * np.where(main_on, overlap_share, 1.)
    rooms_imputed = not (np.isfinite(row.q_2_8) and row.q_2_8 >= 1)
    rooms = 3. if rooms_imputed else float(row.q_2_8)
    wood_whole = any(row[f"q_6_10{x}"] == 1 for x in "BDF")
    pellet_whole = any(row[f"q_6_16{x}"] == 1 for x in "BDF")
    wood_coverage = (1. if wood_whole else 1 / rooms) if wood else 0.
    pellet_coverage = (1. if pellet_whole else 1 / rooms) if pellet else 0.
    # Equal useful-heat shares when both secondary fuels are reported.
    fuel_count = int(wood) + int(pellet)
    wood_efficiency = .5 if row.q_6_10A == 1 and row.q_6_10C != 1 and not wood_whole else stove_efficiency
    config = {
        "wood_fraction": allocation * wood_coverage / fuel_count,
        "pellet_fraction": allocation * pellet_coverage / fuel_count,
        "wood_efficiency": wood_efficiency,
        "pellet_efficiency": stove_efficiency,
    }
    audit = {
        "wood": wood, "pellet": pellet, "wood_coverage": wood_coverage,
        "pellet_coverage": pellet_coverage, "rooms": rooms, "rooms_imputed": rooms_imputed,
        "reported_auxiliary_hours": reported_hours, "auxiliary_hours": daily_hours,
        "hours_imputed": hours_imputed, "auxiliary_frequency": frequency,
        "frequency_imputed": frequency_imputed, "declared_auxiliary_use": int(row.q_3_14),
        "wood_efficiency": wood_efficiency, "pellet_efficiency": stove_efficiency,
        "auxiliary_operating_hours": int(active.sum()),
    }
    return config, audit


def configure_buildings(survey, buildings, overlap_share=.5):
    # A fixed reference keeps imputation consistent across simulation batches.
    reference_survey = pd.read_csv(
        survey_path(2013), sep=";",
        usecols=["reg", "q_3_11A", "q_3_11B", "q_3_11C"]
    )
    references = reference_inputs(reference_survey)
    audits = []
    for household_id, house in buildings.items():
        config, audit = configure_household(survey.loc[household_id], house, references, overlap_share)
        if config is not None:
            house["Building_services"]["secondary_biomass"] = config
            audits.append({"id": household_id, **audit})
    return pd.DataFrame(audits)
