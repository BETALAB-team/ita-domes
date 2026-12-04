import csv
from collections import defaultdict

from .report import verify_inputs, write_table


def run(dataset, output):
    verify_inputs(dataset)
    regional = defaultdict(dict)
    national = []
    with (dataset / "regional_archetypes.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        for record in csv.DictReader(stream):
            regional[int(record["region"])][int(record["archetype"])] = float(
                record["weighted_change_pp"]
            )
    with (dataset / "fixed_proxy_archetypes.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        national = list(csv.DictReader(stream))
    if len(regional) != 20 or any(
        len(row) != 4 or abs(sum(row.values())) > 1e-8 for row in regional.values()
    ):
        raise ValueError(
            "The manuscript archetype profiles must cover four groups in every region."
        )
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "2021_archetypes.csv", national, list(national[0]))
    write_table(
        output / "regional_share_change_pp.csv",
        [
            ("region", "A1", "A2", "A3", "A4"),
            *[
                (region, *(values[index] for index in range(1, 5)))
                for region, values in sorted(regional.items())
            ],
        ],
    )
