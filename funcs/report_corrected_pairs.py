"""Package the cycle-corrected full-cohort dataset and matched print editions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from funcs.paired_survey_pilot import APPLIANCES
from funcs.report_paired_survey import M, W, WIDTH, YEARS, fonts, plot, plt, table, text
from funcs.report_reduced_errors import EXPECTED, axis_ticks, distribution_pages, distributions


TOTAL_PAGES = 15
ROWS = {
    "heating_kwh": "Annual sensible heating (kWh)",
    "cooling_kwh": "Annual sensible cooling (kWh)",
    "appliance_kwh": "Annual appliance electricity (kWh)",
    "peak_heating_kw": "Mean dwelling heating peak (kW)",
    "peak_cooling_kw": "Mean dwelling cooling peak (kW)",
    "coincident_peak_heating_kw": "Coincident heating peak (kW)",
    "coincident_peak_cooling_kw": "Coincident cooling peak (kW)",
}


def package(run, prior):
    old = pd.read_csv(prior / "all_eligible_paired_results.csv")
    tables, summaries, hourly, electric = [], {}, {}, {}
    for year, count in EXPECTED.items():
        folder = run / str(year)
        data = old.loc[old.survey_year.eq(year)].set_index("id").sort_index()
        results = pd.read_csv(folder / "paired_results.csv").set_index("id").sort_index()
        assert len(results) == count and results.index.is_unique and results.index.equals(data.index)
        for key in ("model_id", "region", "H_group", "E_group"):
            pd.testing.assert_series_equal(results[key], data[key])
        np.testing.assert_allclose(results.pair_weight, data.pair_weight)
        shift = results.full_appliance_kwh - data.full_appliance_kwh
        if year == 2021:
            metrics = [col for col in results if col.startswith(("full_", "reduced_", "error_"))]
            np.testing.assert_allclose(results[metrics], data[metrics], rtol=1e-9, atol=1e-8)
        else:
            assert int(shift.lt(-1e-8).sum()) == 879 and shift.le(1e-8).all()
        data["full_big_kwh"] += shift
        data["cycle_code_correction_kwh"] = shift
        metrics = [col for col in results if col.startswith(("full_", "reduced_", "error_"))]
        data[metrics] = results[metrics]
        mix = pd.read_csv(folder / "regional_appliance_mix.csv", index_col="region")
        for key in APPLIANCES:
            data[f"reduced_{key}_kwh"] = data.reduced_appliance_kwh * data.region.map(mix[key])
        for arm in ("full", "reduced"):
            np.testing.assert_allclose(data[[f"{arm}_{key}_kwh" for key in APPLIANCES]].sum(axis=1),
                                       data[f"{arm}_appliance_kwh"])
        summaries[year] = pd.read_csv(folder / "summary.csv", index_col="metric")
        hourly[year] = pd.read_csv(folder / "weighted_hourly.csv", index_col="simulation_hour", parse_dates=True)
        assert len(hourly[year]) == 8760
        for outcome in ("heating", "cooling"):
            cols = [f"{arm}_{outcome}_kw" for arm in ("full", "reduced")]
            np.testing.assert_allclose(hourly[year][cols].sum(), summaries[year].loc[f"{outcome}_kwh", ["full", "reduced"]])
            np.testing.assert_allclose(hourly[year][cols].max(),
                                       summaries[year].loc[f"coincident_peak_{outcome}_kw", ["full", "reduced"]])
        before = pd.read_csv(prior / str(year) / "electricity_group_annual.csv", index_col=0)
        after = pd.read_csv(folder / "electricity_group_annual.csv", index_col=0)
        assert before.index.tolist() == after.index.tolist()
        electric[year] = before.join(after, lsuffix="_before", rsuffix="_after")
        tables.append(data.reset_index())
    dataset = pd.concat(tables, ignore_index=True)
    keys = ["survey_year", "weather_year", "id"]
    assert not dataset.duplicated(["survey_year", "id"]).any()
    dataset[keys + [col for col in dataset if col not in keys]].to_csv(
        run / "all_eligible_paired_results.csv", index=False)
    pd.concat([frame.assign(survey_year=year) for year, frame in summaries.items()]).to_csv(
        run / "summary_both_years.csv")
    return dataset, summaries, hourly, electric


def header(pdf, year, page, title):
    text(pdf, "ita-domes | Appliance input review", M, 803, 10, "Italic")
    text(pdf, f"{year} survey / {YEARS[year]} weather", W-M, 803, 11, "Bold", "right")
    pdf.setLineWidth(.45)
    pdf.line(M, 793, W-M, 793)
    text(pdf, title, M, 756, 20, "Bold")
    text(pdf, f"{EXPECTED[year]:,} eligible pairs | ISTAT weights", M, 735, 10)
    text(pdf, "Paired 1C simulations | Modelled demand", M, 28, 9)
    text(pdf, f"{page} / {TOTAL_PAGES}", W-M, 28, 9, align="right")


def results_page(pdf, year, summary, electric):
    header(pdf, year, 1, "Full and reduced demand after appliance review")
    text(pdf, "Table 1. Survey-weighted outcomes per dwelling", M, 705, 11, "Bold")
    rows = []
    for metric, label in ROWS.items():
        r = summary.loc[metric]
        digits = 2 if metric.endswith("_kw") else 1
        rows.append([label, f"{r.full:,.{digits}f}", f"{r.reduced:,.{digits}f}", f"{r.bias_pct:+.2f}%"])
    table(pdf, 689, ["Outcome", "Full", "Reduced", "Change"], rows,
          [235, 91, 91, WIDTH-417], line=23)
    text(pdf, "Table 2. E-group appliance electricity targets (kWh/year)", M, 464, 11, "Bold")
    rows = [[group, f"{row.group_appliance_kwh_before:,.1f}", f"{row.group_appliance_kwh_after:,.1f}"]
            for group, row in electric.iterrows()]
    table(pdf, 447, ["Group", "Prior lookup", "Lookup used in this run"], rows,
          [136, 173, WIDTH-309], line=23)
    text(pdf, "Table 3. Appliance input settings", M, 272, 11, "Bold")
    if year == 2013:
        rows = [["Survey coding", "Dryer and dishwasher code 98 modelled at 12 cycles/year (upper bound)"],
                ["Reduced appliance total", "E means recalculated within the original E groups"],
                ["Physical models", "Archived dwelling model for each household"]]
    else:
        rows = [["Survey coding", "2021 questionnaire with 18 cycles/year for less-than-weekly use"],
                ["Reduced appliance total", "Compact E-group means from the 2021 lookup"],
                ["Physical models", "Matched 2013 dwelling models"]]
    table(pdf, 255, ["Item", "Setting"], rows, [149, WIDTH-149], line=23, size=10)
    text(pdf, "Coincident peak: maximum of the weighted hourly load per dwelling.", M, 76, 9, "Italic")


def peak_page(pdf, year, hourly, radius, limit):
    header(pdf, year, 2, "Hourly heating loads around the coincident peak")
    hours = np.arange(-radius, radius + 1)
    center = hourly.full_heating_kw.idxmax()
    window = hourly.reindex(center + pd.to_timedelta(hours, unit="h"))
    assert window.notna().all().all()
    text(pdf, "Fig. 1. Survey-weighted full and reduced heating load", M, 703, 11, "Bold")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    fig.subplots_adjust(left=.14, right=.96, top=.94, bottom=.16)
    ax.axvline(0, color=".68", linewidth=.8, linestyle=":")
    rows = []
    for column, label, color, style, mark in (
            ("full_heating_kw", "Full", ".08", "-", "o"),
            ("reduced_heating_kw", "Reduced", ".35", "--", "D")):
        series = hourly[column]
        peak = series.idxmax()
        offset = int((peak-center) / pd.Timedelta(hours=1))
        assert -radius <= offset <= radius
        ax.plot(hours, window[column], color=color, linestyle=style, linewidth=1.05, label=label)
        ax.plot(offset, series.max(), marker=mark, color=color, markersize=4)
        rows.append([label, peak.strftime("%d %b %H:%M"), f"{offset:+d}" if offset else "0", f"{series.max():.3f}"])
    ticks = range(-radius, radius+1, 24)
    ax.set(xlim=(-radius, radius), ylim=(0, limit), xticks=ticks, xticklabels=[str(t) for t in ticks],
           ylabel="Sensible heating (kW per dwelling)", xlabel="Hours from full-run coincident peak")
    ax.grid(axis="y", color=".87", linewidth=.55)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    plot(pdf, fig, 294, 379)
    text(pdf, "Table 4. Heating peak timing and magnitude", M, 262, 11, "Bold")
    table(pdf, 244, ["Input set", "Weather day and time", "Hour offset", "Peak (kW)"],
          rows, [112, 155, 113, WIDTH-380], line=23)


def build(run, prior, output):
    dataset, summary, hourly, electric = package(run, prior)
    panels = [distributions(dataset, relative) for relative in (False, True)]
    axes = [{key: axis_ticks(boxes, key, relative) for key in ROWS if key.startswith(
        ("heating_", "cooling_", "appliance_", "peak_"))} for relative, (boxes, _) in zip((False, True), panels, strict=True)]
    offsets = [abs((frame.reduced_heating_kw.idxmax() - frame.full_heating_kw.idxmax()) / pd.Timedelta(hours=1))
               for frame in hourly.values()]
    radius = 24 * max(3, int(np.ceil(max(offsets) / 24)) + 1)
    limit = np.ceil(1.08 * max(frame[["full_heating_kw", "reduced_heating_kw"]].max().max()
                              for frame in hourly.values()))
    output.mkdir(parents=True, exist_ok=True)
    fonts()
    for year in YEARS:
        path = output / f"ita_domes_{year}_appliance_review.pdf"
        pdf = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        pdf.setTitle(f"ita-domes {year} appliance review")
        results_page(pdf, year, summary[year], electric[year])
        pdf.showPage()
        peak_page(pdf, year, hourly[year], radius, limit)
        pdf.showPage()
        for relative, offset, (boxes, cohorts), ticks in zip((False, True), (2, 8), panels, axes, strict=True):
            distribution_pages(pdf, year, boxes, cohorts, ticks, relative, offset=offset, total=TOTAL_PAGES)
        pdf.save()
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/pdf"))
    args = parser.parse_args()
    build(args.run, args.prior, args.output)
