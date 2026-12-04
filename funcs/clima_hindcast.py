"""Compare fixed survey stocks with household energy balances for 2010–2025."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from funcs.clima_energy import FUELS, GWH_PER_KTOE, aggregate, eurostat_balance, static_inputs
from funcs.era5_weather import read_sites
from funcs.reduced_household_full import EXPECTED


YEARS = tuple(range(2010, 2026))
BIAS_YEARS = tuple(range(2010, 2025))
CTI_YEAR = 2001
REUSED = {2013: {2012, 2013, 2014}, 2021: {2020, 2021, 2022}}
THERMAL = [f"{arm}_{end_use}_kwh" for arm in ("full", "reduced") for end_use in ("heating", "cooling")]
ALIGNMENT = ["model_id", "region", "province", "pair_weight", "H_group", "E_group"]
COHORT_LABELS = {2013: "2013 corrected", 2021: "2021"}
ARM_LABELS = {"full": "Full household inputs", "reduced": "H/E user archetypes"}
WEATHER_LABELS = {"provincial": "Provincial ERA5", "era5_30": "ERA5 in 30 provinces with CTI elsewhere"}
MASE_2025 = {"Electric": 5604, "NaturalGas": 13051, "DH": 732}


def prepare_cti(native, output, sites):
    provinces = {site["province"] for site in read_sites(sites)}
    overrides = set(json.loads((native / "setup.json").read_text(encoding="utf-8"))["replaced_from_CTI"]["2013"])
    if len(overrides) != 30 or not overrides <= provinces:
        raise ValueError("The 2013 archive must contain the 30 station overrides")
    destination = output / str(CTI_YEAR)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for code in sorted(provinces):
        source = native / "2013" / f"{code}.pickle"
        path = destination / source.name
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            temporary.unlink(missing_ok=True)
            try:
                os.link(source, temporary)
            except OSError:
                shutil.copyfile(source, temporary)
            temporary.replace(path)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"Stale weather class for {code}")
        manifest.append({"province": code, "source": str(source), "cti_fallback": code not in overrides,
                         "sha256": digest})
    (output / f"manifest_{CTI_YEAR}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def paired(path, year):
    data = pd.read_csv(path / "paired_results.csv", index_col="id", keep_default_na=False).sort_index()
    assert len(data) == EXPECTED[year] and data.index.is_unique
    assert np.isfinite(data[THERMAL]).all().all()
    return data


def national(work, previous, native_setup):
    from funcs.io_functions import read_appliances_data, read_istat_data

    overrides = set(json.loads(native_setup.read_text(encoding="utf-8"))["replaced_from_CTI"]["2013"])
    assert len(overrides) == 30
    systems = pd.read_csv(previous / "matched_systems.csv", index_col=0, keep_default_na=False)
    parameters = read_appliances_data(2013)
    results = []
    for survey_year, prior in REUSED.items():
        survey = read_istat_data(survey_year)["istat"]
        weights = survey.groupby("reg")["coef_red" if survey_year == 2013 else "PESO"].sum()
        cti = paired(work / "cti" / str(survey_year), survey_year)
        static, cooking = static_inputs(cti, survey_year, {survey_year: survey}, systems, parameters)
        use_cti = ~cti.province.isin(overrides)
        assert cti.province.nunique() == 110 and cti.loc[~use_cti, "province"].nunique() == 30
        for weather_year in YEARS:
            if weather_year in prior:
                edition = "2013_after" if survey_year == 2013 else str(survey_year)
                run = previous / edition / str(weather_year)
            else:
                run = work / "provincial" / str(survey_year) / str(weather_year)
            provincial = paired(run, survey_year)
            pd.testing.assert_frame_equal(provincial[ALIGNMENT], cti[ALIGNMENT])
            hybrid = provincial.copy()
            hybrid.loc[use_cti, THERMAL] = cti.loc[use_cti, THERMAL]
            for scenario, inputs in (("provincial", provincial), ("era5_30", hybrid)):
                for arm in ARM_LABELS:
                    model = aggregate(inputs, static, cooking, weights, arm)[list(FUELS)].sum() / GWH_PER_KTOE
                    results.extend({"survey_year": survey_year, "weather_year": weather_year,
                                    "scenario": scenario, "approach": arm, "carrier": fuel, "model_ktoe": value}
                                   for fuel, value in model.items())
    models = pd.DataFrame(results)
    reference = eurostat_balance(work / "eurostat_raw.json", YEARS)
    sources = pd.DataFrame(np.where(reference.notna(), "Eurostat nrg_bal_c", ""),
                           index=reference.index, columns=reference.columns)
    for fuel, value in MASE_2025.items():
        if pd.isna(reference.at[2025, fuel]):
            reference.at[2025, fuel] = value
            sources.at[2025, fuel] = "MASE national energy balance, 2025, Table 21"
    reference = pd.concat(
        [frame.rename_axis(columns="carrier").stack(future_stack=True).rename(name)
         for frame, name in ((reference, "balance_ktoe"), (sources, "benchmark_source"))], axis=1).reset_index()
    output = models.merge(reference, on=["weather_year", "carrier"], validate="many_to_one")
    output["difference_ktoe"] = output.model_ktoe - output.balance_ktoe
    output["absolute_difference_ktoe"] = output.difference_ktoe.abs()
    assert len(output) == len(YEARS) * 8 * len(FUELS) and output.model_ktoe.ge(0).all()
    output.to_csv(work / "national_energy_carriers_2010_2025.csv", index=False)
    print(output.groupby(["survey_year", "scenario", "approach"]).absolute_difference_ktoe.mean())


def center_errors(data):
    keys = ["survey_year", "scenario", "approach", "carrier"]
    reference = data.loc[data.weather_year.isin(BIAS_YEARS)]
    groups = reference.groupby(keys)
    if len(groups) != len(COHORT_LABELS) * len(ARM_LABELS) * len(WEATHER_LABELS) * len(FUELS):
        raise ValueError("Expected a reference series for every setup and carrier")
    if reference.duplicated(keys + ["weather_year"]).any() or not groups.difference_ktoe.count().eq(len(BIAS_YEARS)).all():
        raise ValueError("Expected one benchmark error per setup, carrier, and year in 2010–2024")
    biases = groups.difference_ktoe.mean().rename("average_bias_ktoe")
    centered = data.join(biases, on=keys)
    centered["centered_error_ktoe"] = centered.difference_ktoe - centered.average_bias_ktoe
    centered["absolute_centered_error_ktoe"] = centered.centered_error_ktoe.abs()
    return centered


def render(work, output, *, centered=False):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    data = pd.read_csv(work / "national_energy_carriers_2010_2025.csv")
    assert data.weather_year.nunique() == len(YEARS)
    if centered:
        data = center_errors(data)
        color_metric = "absolute_centered_error_ktoe"
        cell_metric = "centered_error_ktoe"
        subtitle = "National household final energy errors after removing average bias (ktoe), 2010–2025"
        legend = "Absolute error after removing average bias (ktoe)"
        cell_note = "Cells show signed errors. Hatched cells have no comparable balance value."
        source_note = "Average error removed for each carrier over 2010–2024 (Eurostat). Available 2025 values from MASE Table 21."
    else:
        color_metric = "absolute_difference_ktoe"
        cell_metric = "model_ktoe"
        subtitle = "National household final energy (ktoe), 2010–2025"
        legend = "Absolute difference from the national balance (ktoe)"
        cell_note = "Cell labels show modelled final energy. Hatched cells have no comparable balance value."
        source_note = "Fixed survey stock. Eurostat through 2024. Available 2025 values from MASE Table 21."
    colors = ["#1a9850", "#91cf60", "#ffff66", "#fdae43", "#f26d36", "#df282a", "#910c22"]
    palette = ListedColormap(colors)
    palette.set_bad("#f1f1f1")
    breaks = [0, 100, 250, 500, 1_000, 2_000, 4_000,
              max(8_000, int(np.ceil(data[color_metric].max() / 1_000)) * 1_000 + 1)]
    labels = ["<100", "100–<250", "250–<500", "500–<1,000", "1,000–<2,000", "2,000–<4,000", "4,000+"]
    norm = BoundaryNorm(breaks, len(colors), clip=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "pdf.fonttype": 42, "figure.dpi": 120})
    output.parent.mkdir(parents=True, exist_ok=True)
    title = "ita-domes annual energy carrier comparison, 2010–2025"
    if centered:
        title += " (average bias removed)"
    with PdfPages(output, metadata={"Title": title}) as document:
        for survey_year, survey_label in COHORT_LABELS.items():
            for arm, arm_label in ARM_LABELS.items():
                for scenario, weather_label in WEATHER_LABELS.items():
                    d = data.loc[data.survey_year.eq(survey_year) & data.approach.eq(arm) & data.scenario.eq(scenario)]
                    gaps, values = (
                        d.pivot(index="carrier", columns="weather_year", values=metric).loc[list(FUELS), list(YEARS)]
                        for metric in (color_metric, cell_metric)
                    )
                    fig, axis = plt.subplots(figsize=(11.69, 8.27))
                    fig.subplots_adjust(left=.16, right=.96, bottom=.31, top=.72)
                    fig.text(.055, .91, f"{survey_label} survey  |  {arm_label}", fontsize=19, weight="bold")
                    fig.text(.055, .858, weather_label, fontsize=13)
                    fig.text(.055, .818, subtitle, fontsize=11)
                    axis.pcolormesh(np.ma.masked_invalid(gaps.to_numpy()), cmap=palette, norm=norm,
                                    edgecolors="white", linewidth=.65)
                    axis.set_xticks(np.arange(len(YEARS)) + .5, YEARS, fontsize=9)
                    axis.set_yticks(np.arange(len(FUELS)) + .5, FUELS.values(), fontsize=10)
                    axis.invert_yaxis()
                    axis.tick_params(length=0, pad=7, top=True, labeltop=True, bottom=False, labelbottom=False)
                    for edge in axis.spines.values():
                        edge.set_visible(False)
                    for row, column in np.ndindex(values.shape):
                        gap = gaps.iat[row, column]
                        if pd.isna(gap):
                            axis.add_patch(Rectangle((column, row), 1, 1, fill=False, hatch="///",
                                                     edgecolor="#c8c8c8", linewidth=0))
                        ink = "white" if gap >= 2_000 else "#171717"
                        value = values.iat[row, column]
                        if centered:
                            label = "" if pd.isna(value) else f"{round(value):+,}".replace("-", "−")
                            if label == "+0":
                                label = "0"
                        else:
                            label = f"{value:,.0f}"
                        axis.text(column+.5, row+.5, label,
                                  color=ink, fontsize=8, ha="center", va="center")
                    fig.text(.16, .25, legend, fontsize=10, weight="bold")
                    for j, (color, label) in enumerate(zip(colors, labels, strict=True)):
                        x = .16 + j * .113
                        fig.add_artist(Rectangle((x, .204), .106, .022, facecolor=color, transform=fig.transFigure))
                        fig.text(x+.053, .183, label, ha="center", fontsize=8)
                    fig.text(.16, .12, cell_note, fontsize=9)
                    fig.text(.16, .085, source_note, fontsize=9)
                    document.savefig(fig)
                    plt.close(fig)
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cti = commands.add_parser("prepare-cti")
    cti.add_argument("--native", type=Path, required=True)
    cti.add_argument("--output", type=Path, required=True)
    cti.add_argument("--sites", type=Path, required=True)
    totals = commands.add_parser("national")
    totals.add_argument("--work", type=Path, required=True)
    totals.add_argument("--previous", type=Path, required=True)
    totals.add_argument("--native-setup", type=Path, required=True)
    plot = commands.add_parser("render")
    plot.add_argument("--work", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    plot.add_argument("--centered", action="store_true", help="Remove each setup and carrier's mean error over 2010–2024")
    args = parser.parse_args()
    if args.command == "prepare-cti":
        prepare_cti(args.native, args.output, args.sites)
    elif args.command == "national":
        national(args.work, args.previous, args.native_setup)
    else:
        render(args.work, args.output, centered=args.centered)
