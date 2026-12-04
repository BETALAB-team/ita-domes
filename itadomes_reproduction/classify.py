import json

import numpy as np
import pandas as pd

AGE_BOUNDS = np.asarray(
    [
        (0, 0),
        (0, 5),
        (6, 10),
        (11, 14),
        (15, 19),
        (20, 29),
        (30, 39),
        (40, 49),
        (50, 59),
        (60, 69),
        (70, 79),
        (80, 100),
    ]
)
MEMBERS = range(1, 6)
AGES = [f"eta_mfr{i}" for i in MEMBERS]
EDUCATION = [f"istr_mfr{i}" for i in MEMBERS]


def numeric(value):
    return pd.to_numeric(
        value.astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )


def classify(survey, centres):
    active = np.arange(5) < survey.ncomp_mfr.to_numpy()[:, None]
    age = survey[AGES].apply(numeric).fillna(0).to_numpy(int)
    edu = survey[EDUCATION].apply(numeric).fillna(0).to_numpy(int)
    weights = numeric(survey.PESO)
    valid = (
        survey.ncomp_mfr.between(1, 5)
        & ((age >= 1) & (age <= 11) | ~active).all(axis=1)
        & (np.isin(edu, [1, 3, 4, 6]) | ~active).all(axis=1)
        & weights.gt(0)
    )
    age, edu, active = age[valid], edu[valid], active[valid]
    midpoint = AGE_BOUNDS.mean(axis=1)[np.where(active, age, 0)]
    minimum = np.where(active, midpoint, np.inf).min(axis=1)
    maximum = midpoint.max(axis=1)
    members = survey.loc[valid, "ncomp_mfr"].to_numpy()
    schooling_years = np.select(
        [edu == 1, edu == 3, edu == 4, edu == 6], [12, 8, 12, 18]
    )
    age_class = np.where(midpoint < 15, 0, np.floor((midpoint - 15) / 10) * 10 + 15)
    potential = np.select(
        [age_class < limit for limit in (10, 15, 19, 23, 25, 29)],
        [0, 5, 8, 12, 16, 18],
        default=21,
    )
    ratio = np.divide(
        schooling_years, potential, out=np.ones_like(midpoint), where=potential > 0
    )
    schooling = (np.minimum(ratio, 1) * active).sum(axis=1) / members
    coordinates = np.column_stack(
        (
            (0.25 * minimum + 0.75 * maximum - 10 * members + 40.5) / 114.5,
            (0.33 * minimum + 0.66 * maximum + 10 * members - 30.79) / 91.05,
            schooling,
        )
    )
    region = survey.loc[valid, "REGIO"].astype(int).to_numpy() // 10
    labels = ((coordinates[:, None, :] - centres) ** 2).sum(axis=2).argmin(axis=1) + 1
    return pd.DataFrame(
        {
            "id": survey.loc[valid, "ID_RECORD"].to_numpy(),
            "region": region,
            "weight": weights[valid].to_numpy(),
            "archetype": labels,
        }
    )


def run(datasets, output):
    path = datasets / "archetypes"
    transfer = json.loads(
        (path / "archive_transfer_parameters.json").read_text(encoding="utf-8-sig")
    )
    centres = np.asarray(list(transfer["centers"].values()))
    new = pd.read_csv(
        datasets / "istat_microdata_2021.csv",
        sep=";",
        usecols=["ID_RECORD", "REGIO", "PESO", "ncomp_mfr", *AGES, *EDUCATION],
    )
    old = pd.read_csv(
        datasets / "istat_microdata_2013.csv",
        sep=";",
        usecols=["id", "reg", "coef_red", "q_1_1_sq1"],
    )
    labels = pd.read_csv(path / "historical_labels.csv", usecols=["identi", "segment"])
    old = old.merge(labels, left_on="id", right_on="identi", validate="one_to_one")
    old["weight"] = numeric(old.coef_red)
    old = old.loc[old.q_1_1_sq1.between(1, 5) & old.weight.gt(0)].copy()
    old["region"], old["archetype"] = old.reg, old.segment + 1
    assignments = classify(new, centres)
    if (len(old), len(assignments)) != (17756, 44880):
        raise ValueError(
            f"Archetype population differs from the manuscript: {len(old)}, {len(assignments)}."
        )

    def regional_distribution(frame):
        weights = (
            frame.groupby(["region", "archetype"]).weight.sum().unstack(fill_value=0)
        )
        return weights.div(weights.sum(axis=1), axis=0)

    changes = (regional_distribution(assignments) - regional_distribution(old)) * 100
    expected = pd.read_csv(datasets / "manuscript" / "regional_archetypes.csv")
    expected = expected.pivot(
        index="region", columns="archetype", values="weighted_change_pp"
    )
    pd.testing.assert_frame_equal(
        changes, expected, check_names=False, atol=1e-10, rtol=0
    )
    output.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output / "household_assignments_2021.csv", index=False)
    changes.rename(columns=lambda index: f"A{index}").to_csv(
        output / "regional_share_change_pp.csv"
    )
    print(
        f"{len(assignments):,} classified households and all 80 regional changes match the manuscript."
    )
