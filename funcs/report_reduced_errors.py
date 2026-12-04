"""Render page-matched distributions of signed full-cohort simulation errors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from funcs.report_paired_survey import M, REGIONS, W, WIDTH, YEARS, fonts, plot, plt, table, text
from matplotlib.ticker import FuncFormatter, MaxNLocator


METRICS = {
    "heating_kwh": ("Annual sensible heating error", "kWh per dwelling per year"),
    "cooling_kwh": ("Annual sensible cooling error", "kWh per dwelling per year"),
    "appliance_kwh": ("Annual appliance electricity error", "kWh per dwelling per year"),
    "peak_heating_kw": ("Dwelling heating peak error", "kW per dwelling"),
    "peak_cooling_kw": ("Dwelling cooling peak error", "kW per dwelling"),
}
GROUPS = {
    "region": dict(enumerate(REGIONS, 1)),
    "archetype": {f"A{i}": f"A{i}" for i in range(1, 5)},
    "H_group": {f"H{i}": f"H{i}" for i in range(1, 8)},
    "E_group": {f"E{i}": f"E{i}" for i in range(1, 6)},
}
EXPECTED = {2013: 14547, 2021: 42231}


def weighted_box(values, weights, label):
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    cumulative = np.cumsum(weights[order])
    quantiles = sorted_values[np.searchsorted(cumulative, cumulative[-1] * np.array([.05, .25, .5, .75, .95]))]
    low, q1, median, q3, high = quantiles
    return dict(label=label, whislo=low, q1=q1, med=median, q3=q3, whishi=high,
                mean=np.average(values, weights=weights))


def distributions(data, percentage=False):
    result = {}
    cohorts = {}
    for metric in METRICS:
        error = f"error_{metric}"
        np.testing.assert_allclose(data[error], data[f"reduced_{metric}"] - data[f"full_{metric}"], atol=1e-8)
        if not np.isfinite(data[error]).all():
            raise ValueError(f"Invalid {error} values")
        frame = data
        if percentage:
            baseline = data[f"full_{metric}"]
            eligible = baseline.gt(0)
            if "cooling" in metric:
                eligible &= data.cooling_active
            frame = data.loc[eligible].copy()
            frame[error] = 100 * frame[error] / frame[f"full_{metric}"]
        cohorts[metric] = frame[["survey_year", "pair_weight", error]]
        breakdowns = ["region", "archetype"]
        if metric == "heating_kwh":
            breakdowns.append("H_group")
        if metric == "appliance_kwh":
            breakdowns.append("E_group")
        for breakdown in breakdowns:
            panels = {}
            for year, year_data in frame.groupby("survey_year"):
                parts = dict(tuple(year_data.groupby(breakdown)))
                panels[year] = [
                    weighted_box(parts[key][error].to_numpy(), parts[key].pair_weight.to_numpy(), label)
                    for key, label in GROUPS[breakdown].items() if key in parts
                ]
                if len(panels[year]) != (4 if (breakdown == "H_group" and year == 2021) else len(GROUPS[breakdown])):
                    raise ValueError(f"Incomplete {breakdown} coverage in {year}")
            result[metric, breakdown] = panels
    return result, cohorts


def axis_ticks(panels, metric, percentage=False):
    if percentage:
        values = [box[key] for (name, _), years in panels.items() if name == metric
                  for boxes in years.values() for box in boxes for key in ("whislo", "whishi")]
        return MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]).tick_values(
            min(min(values), 0) * 1.05, max(max(values), 0) * 1.05)
    maximum = max(abs(box[key]) for (name, _), years in panels.items() if name == metric
                  for boxes in years.values() for box in boxes for key in ("whislo", "whishi", "mean"))
    extent = 1.05 * maximum if maximum else 1.
    return MaxNLocator(nbins=7, symmetric=True, steps=[1, 2, 2.5, 5, 10]).tick_values(-extent, extent)


def draw_panel(pdf, boxes, ticks, unit, y, height, *, tall=False, rows=None, percentage=False):
    fig, ax = plt.subplots(figsize=(7, height / 72))
    fig.subplots_adjust(left=.24, right=.957, top=.975, bottom=.13 if tall else .27)
    ax.axvline(0., linestyle="--", color=".43", linewidth=.8, zorder=1)
    ax.bxp(boxes, orientation="horizontal", widths=.49, patch_artist=True,
           showfliers=False, showmeans=not percentage,
           boxprops={"facecolor": ".84", "edgecolor": ".23", "linewidth": .75},
           medianprops={"color": "black", "linewidth": 1.15},
           whiskerprops={"color": ".28", "linewidth": .7},
           capprops={"color": ".28", "linewidth": .7},
           meanprops={"marker": "D", "markerfacecolor": ".22", "markeredgecolor": "white",
                      "markeredgewidth": .5, "markersize": 4.1})
    xlabel = "Percentage error relative to full (%)" if percentage else f"Reduced minus full ({unit})"
    ax.set(xticks=ticks, xlim=(ticks[0], ticks[-1]),
           ylim=((rows or len(boxes))+.55, .45), xlabel=xlabel)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.tick_params(axis="y", labelsize=8.6, length=0, pad=5)
    ax.grid(axis="x", color=".88", linewidth=.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    plot(pdf, fig, y, height)


def header(pdf, year, page, title, *, percentage=False, population=None, total=None, boxes=True):
    text(pdf, "ita-domes | Full-cohort H/E comparison", M, 803, 10, "Italic")
    text(pdf, f"{year} survey / {YEARS[year]} weather", W-M, 803, 11, "Bold", "right")
    pdf.setLineWidth(.45)
    pdf.line(M, 793, W-M, 793)
    text(pdf, title, M, 756, 20, "Bold")
    if population is None:
        population = f"{EXPECTED[year]:,} eligible households"
    text(pdf, f"{population} | ISTAT-weighted distributions", M, 736, 10)
    if percentage:
        if boxes:
            text(pdf, "Boxes P25-P75 | Centre line median | Whiskers P5-P95", M, 88, 9, "Italic")
            text(pdf, "Percentage error = 100 x (reduced - full) / full.", M, 73, 9, "Italic")
        text(pdf, "Percentage summaries use positive full-run values. Cooling uses cooling-active households.", M, 57, 9, "Italic")
    else:
        text(pdf, "Boxes P25-P75 | Centre line median | Whiskers P5-P95 | Diamond weighted mean", M, 75, 9, "Italic")
        text(pdf, "Positive error indicates a higher value under reduced inputs.", M, 60, 9, "Italic")
    text(pdf, "Paired 1C simulations | Per-dwelling errors", M, 28, 9)
    text(pdf, f"{page} / {total or (7 if percentage else 6)}", W-M, 28, 9, align="right")


def band_page(pdf, year, cohorts, page=7, total=7):
    header(pdf, year, page, "Household shares by absolute percentage error", percentage=True,
           population="Metric-specific household counts", total=total, boxes=False)
    labels = ["Annual heating", "Annual cooling", "Appliance electricity", "Heating peak", "Cooling peak"]
    bands = ["0-5%", ">5 to 10%", ">10 to 20%", ">20%"]
    colors = [".23", ".46", ".69", ".88"]
    shares, rows = [], []
    for metric, label in zip(METRICS, labels, strict=True):
        frame = cohorts[metric].loc[cohorts[metric].survey_year.eq(year)]
        membership = np.searchsorted([5, 10, 20], frame[f"error_{metric}"].abs(), side="left")
        weighted_share = 100 * np.bincount(membership, weights=frame.pair_weight, minlength=4) / frame.pair_weight.sum()
        np.testing.assert_allclose(weighted_share.sum(), 100)
        shares.append(weighted_share)
        rows.append([label, f"{len(frame):,}", *(f"{value:.1f}%" for value in weighted_share)])
    shares = np.array(shares)
    text(pdf, "(a) Distribution across error bands", M, 708, 11, "Bold")
    fig, ax = plt.subplots(figsize=(7, 3.55))
    fig.subplots_adjust(left=.235, right=.96, top=.84, bottom=.19)
    left = np.zeros(len(labels))
    for values, band, color in zip(shares.T, bands, colors, strict=True):
        bars = ax.barh(labels, values, left=left, height=.55, label=band, color=color, edgecolor=".3", linewidth=.5)
        for bar, start, value in zip(bars, left, values, strict=True):
            if value >= 7:
                ax.text(start + value/2, bar.get_y()+bar.get_height()/2, f"{value:.1f}%",
                        ha="center", va="center", fontsize=8, color="white" if color in colors[:2] else "black")
        left += values
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xticks=range(0,101,20), xlabel="Weighted share of households (%)")
    ax.tick_params(axis="both", labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, frameon=False, fontsize=8.5)
    plot(pdf, fig, 379, 270)
    text(pdf, "(b) Weighted shares and household counts", M, 345, 11, "Bold")
    table(pdf, 328, ["Outcome", "Households", *bands], rows, [126, 76, 70, 76, 82, WIDTH-430],
          line=25, size=10)


def distribution_pages(pdf, year, panels, cohorts, ticks, percentage, *, offset=0, total=None):
    total = total or (7 if percentage else 6)
    for page, (metric, (title, unit)) in enumerate(METRICS.items(), 1):
        population = None
        if percentage:
            count = cohorts[metric].survey_year.eq(year).sum()
            group = "cooling-active households" if "cooling" in metric else "households"
            population = f"{count:,} {group} with positive full-run values"
            title = title.replace(" error", " percentage error")
        header(pdf, year, offset+page, title, percentage=percentage, population=population, total=total)
        text(pdf, "(a) Region", M, 708, 11, "Bold")
        draw_panel(pdf, panels[metric, "region"][year], ticks[metric], unit, 300, 397,
                   tall=True, percentage=percentage)
        text(pdf, "(b) Household archetype", M, 280, 11, "Bold")
        draw_panel(pdf, panels[metric, "archetype"][year], ticks[metric], unit, 112, 157, percentage=percentage)
        pdf.showPage()
    title = "Percentage errors by heating and electricity group" if percentage else "Errors by heating and electricity group"
    header(pdf, year, offset+6, title, percentage=percentage, total=total)
    text(pdf, f"(a) Annual heating | {'H1-H7' if year == 2013 else 'H1-H4'}", M, 708, 11, "Bold")
    draw_panel(pdf, panels["heating_kwh", "H_group"][year], ticks["heating_kwh"],
               METRICS["heating_kwh"][1], 446, 245, rows=7, percentage=percentage)
    text(pdf, "(b) Annual appliance electricity | E1-E5", M, 404, 11, "Bold")
    draw_panel(pdf, panels["appliance_kwh", "E_group"][year], ticks["appliance_kwh"],
               METRICS["appliance_kwh"][1], 147, 239, percentage=percentage)
    text(pdf, "Group definitions follow the lookup for each survey year.", M, 106 if percentage else 104, 9, "Italic")
    pdf.showPage()
    if percentage:
        band_page(pdf, year, cohorts, offset+7, total)
        pdf.showPage()


def build(dataset, output, percentage=False):
    cols = ["survey_year", "id", "pair_weight", *GROUPS,
            *(f"{arm}_{metric}" for metric in METRICS for arm in ("full", "reduced", "error"))]
    if percentage:
        cols.append("cooling_active")
    data = pd.read_csv(dataset, usecols=cols)
    if (data.duplicated(["survey_year", "id"]).any() or data.survey_year.value_counts().to_dict() != EXPECTED
            or not np.isfinite(data.pair_weight).all() or not data.pair_weight.gt(0).all()):
        raise ValueError("Expected unique, positively weighted full-cohort pairs for both surveys")
    panels, cohorts = distributions(data, percentage)
    ticks = {metric: axis_ticks(panels, metric, percentage) for metric in METRICS}
    output.mkdir(parents=True, exist_ok=True)
    fonts()
    for year in YEARS:
        edition = "percentage_error_distributions" if percentage else "error_distributions"
        path = output / f"ita_domes_{year}_{edition}.pdf"
        pdf = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        pdf.setTitle(f"ita-domes {year} full-cohort error distributions")
        distribution_pages(pdf, year, panels, cohorts, ticks, percentage)
        pdf.save()
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/pdf"))
    parser.add_argument("--percentage", action="store_true", help="Render relative errors and household error bands")
    args = parser.parse_args()
    build(args.dataset, args.output, args.percentage)
