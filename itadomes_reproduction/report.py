import csv
import hashlib
import json
import shutil
from importlib.resources import files
from math import sqrt


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(dataset):
    profile = json.loads(
        files(__package__).joinpath("profile.json").read_text(encoding="utf-8")
    )
    problems = [
        name
        for name, expected in profile["files"].items()
        if not (dataset / name).is_file() or digest(dataset / name) != expected
    ]
    if problems:
        raise ValueError(
            f"Missing or modified manuscript inputs in {dataset}: {', '.join(problems)}"
        )
    return profile


def national_summary(case):
    years = case["benchmark_years"]
    reference = dict(zip(years, case["benchmark_targets"], strict=True))
    full = case["expected"]["Full"]["Provincial ERA5"]
    grouped = case["expected"]["HE"]["Provincial ERA5"]
    rows = []
    errors = []
    for index in (0, 1, 3, 2, 4):
        name = case["carriers"][index]
        for year, column in ((2013, 0), (2021, 8)):
            ref = reference[year][index]
            for arm, series in (("Full", full), ("H/E", grouped)):
                value = series[index][column]
                err = (value / ref - 1) * 100
                rows.append(
                    dict(
                        year=year,
                        carrier=name,
                        inputs=arm,
                        modeled_ktoe=value,
                        reference_ktoe=ref,
                        deviation_pct=err,
                    )
                )
                if year == 2021 and arm == "Full" and index in (0, 1, 3):
                    errors.append(err)
    change = [round(full[i][8] - full[i][0]) for i in (0, 1, 3)]
    rms = sqrt(sum(x * x for x in errors) / len(errors))
    temperatures = case["temperatures"]
    if (round(rms, 2), change, temperatures["nominal_heating_C"]) != (
        2.80,
        [601, -1678, -169],
        23.9,
    ):
        raise ValueError(
            "The archived carrier totals do not match the manuscript results."
        )
    return rows, {
        "anchor_year": case["selection"]["report"]["anchor_year"],
        "nominal_temperatures": temperatures,
        "relative_rms_deviation_pct": rms,
        "matched_change_ktoe": dict(
            zip(("electricity", "natural_gas", "biomass"), change, strict=True)
        ),
    }


def write_table(destination, rows, header=None):
    with destination.open("w", encoding="utf-8", newline="") as stream:
        if header is None:
            csv.writer(stream).writerows(rows)
        else:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)


def run(dataset, output, *, plots=True):
    profile = verify_inputs(dataset)
    case = read_json(dataset / "case.json")
    rows, summary = national_summary(case)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "national_carriers.csv", rows, list(rows[0]))
    archive = output / "manuscript"
    archive.mkdir(exist_ok=True)
    tables = read_json(dataset / "manuscript_tables.json")
    captions = read_json(dataset / "figure_captions.json")
    for number, table in zip(
        (1, 2, 3, 4, 5, 6, 7, "A1", "A2", "B1"), tables, strict=True
    ):
        write_table(archive / f"table_{number}.csv", table)
    write_json(archive / "figure_captions.json", captions)
    for figure in sorted((dataset / "reference_figures").glob("*")):
        shutil.copyfile(figure, archive / figure.name)
    if plots:
        from . import calendar_series, electricity, figures

        generated = output / "regenerated"
        generated.mkdir(exist_ok=True)
        groups, _, carriers, relative, _, end_uses = figures.load_results(dataset)
        geo = figures.geography(dataset)
        figures.workflow(generated)
        figures.regional_archetypes(geo, groups, generated)
        calendar_series.annual(case, generated)
        figures.relative_comparison(relative, generated)
        figures.pies(
            end_uses,
            figures.USES,
            ("Five carriers", "Electricity"),
            ["#3b5f7c", "#9d5243", "#a88542", "#748d77", "#8e81a0", "#c4b9a2"],
            "end_use_pies",
            "PJ",
            generated,
        )
        figures.pies(
            carriers,
            figures.CARRIERS,
            ("2013", "2021"),
            ["#a78e52", "#3b5f7c", "#748d77", "#9d5243", "#8e81a0"],
            "carrier_pies",
            "Mtoe",
            generated,
        )
        monthly, regions = electricity.load_electricity(dataset)
        electricity.monthly_chart(monthly, generated)
        electricity.region_maps(regions, geo, generated)
        write_json(
            generated / "summer_electricity.json",
            {"monthly": monthly, "regions": regions},
        )
    write_json(
        output / "reproduction.json",
        {
            "manuscript": profile["manuscript"],
            "manuscript_sha256": profile["manuscript_sha256"],
            **summary,
            "inputs": profile["files"],
            "outputs": {
                path.relative_to(output).as_posix(): digest(path)
                for path in sorted(output.rglob("*"))
                if path.is_file() and path.name != "reproduction.json"
            },
        },
    )
    return summary
