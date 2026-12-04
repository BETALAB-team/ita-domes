"""Assign weather provinces within survey regions using census stock shares."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from funcs.datasets import survey_path

from funcs.aux_functions import regioni


ROOT = Path(__file__).resolve().parents[1]
KNOWN = {41: "BZ", 42: "TN"}


def assign(pairs, raw, census, year):
    ids, geography = ("id", "reg_new") if year == 2013 else ("ID_RECORD", "REGIO")
    codes = raw.set_index(ids)[geography]
    census = census.assign(population=census.Numero_edifici * census.Persone_edificio)
    rng = np.random.default_rng(year)
    assigned = []
    for region, group in pairs.sort_values("id").groupby("region"):
        prior = census.loc[census.Regione.eq(regioni[region])].set_index("prov").population.sort_index()
        if prior.empty or not prior.gt(0).all() or not group.pair_weight.gt(0).all():
            raise ValueError(f"Missing positive survey or census weights for {region}")
        ordered = group.iloc[rng.permutation(len(group))].copy()
        weights = ordered.pair_weight
        share = prior / prior.sum()
        if region == 4:
            ordered["province"] = ordered.id.map(codes).map(KNOWN)
            ordered["assignment"] = "survey_autonomous_province"
        elif len(share) == 1:
            ordered["province"] = share.index[0]
            ordered["assignment"] = "single_province_region"
        else:
            positions = (weights.cumsum() - weights / 2) / weights.sum()
            ordered["province"] = share.index[np.searchsorted(share.cumsum().to_numpy(), positions)]
            ordered["assignment"] = "imputed_census_share"
            achieved = weights.groupby(ordered.province).sum().div(weights.sum()).reindex(share.index, fill_value=0)
            assert (achieved - share).abs().max() <= weights.max() / weights.sum() + 1e-12
        if not ordered.province.isin(prior.index).all():
            raise ValueError(f"Invalid province assignment in region {region}")
        ordered["census_population_share"] = ordered.province.map(share)
        assigned.append(ordered)
    out = pd.concat(assigned).sort_values("id")
    assert len(out) == len(pairs) and out.id.is_unique
    return out


def export(paired_root, output):
    census = pd.read_csv(ROOT / "resources/istat_data/residential_buildings_census.csv", keep_default_na=False)
    output.mkdir(parents=True, exist_ok=True)
    for year in (2013, 2021):
        pairs = pd.read_csv(paired_root / str(year) / "paired_results.csv",
                            usecols=["id", "region", "pair_weight"])
        fields = ["id", "reg_new"] if year == 2013 else ["ID_RECORD", "REGIO"]
        raw = pd.read_csv(survey_path(year), sep=";", usecols=fields)
        result = assign(pairs, raw, census, year)
        result.to_csv(output / f"province_assignments_{year}.csv", index=False)
        print(year, len(result), result.province.nunique(), result.assignment.value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.paired_root, args.output)
