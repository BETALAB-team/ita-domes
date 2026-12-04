"""Render two page-matched A4 reports from a completed ita-domes pilot."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

W, H = A4
M = 43
WIDTH = W - 2 * M
YEARS = {2013: 2012, 2021: 2020}
ARCH = [1, 2, 3, 4]
REGIONS = ["Piemonte", "Valle d'Aosta", "Lombardia", "Trentino-Alto Adige", "Veneto",
           "Friuli-Venezia Giulia", "Liguria", "Emilia-Romagna", "Toscana", "Umbria",
           "Marche", "Lazio", "Abruzzo", "Molise", "Campania", "Puglia",
           "Basilicata", "Calabria", "Sicilia", "Sardegna"]
OUTCOMES = {"heating_kwh": "Annual sensible heating", "cooling_kwh": "Annual sensible cooling",
            "appliance_kwh": "Annual appliance electricity"}
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.linewidth": .6})


def fonts():
    folder = Path("C:/Windows/Fonts")
    for name, file in (("Roman", "times.ttf"), ("Bold", "timesbd.ttf"), ("Italic", "timesi.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(folder / file)))


def text(pdf, value, x, y, size=11, font="Roman", align="left"):
    pdf.setFont(font, size)
    method = {"left": pdf.drawString, "center": pdf.drawCentredString, "right": pdf.drawRightString}[align]
    method(x, y, str(value))


def page(pdf, year, number, title, total=6):
    text(pdf, "ita-domes | Paired survey pilot", M, 803, 10, "Italic")
    text(pdf, f"{year} survey / {YEARS[year]} weather", W-M, 803, 11, "Bold", "right")
    pdf.setLineWidth(.45)
    pdf.line(M, 793, W-M, 793)
    text(pdf, title, M, 758, 20, "Bold")
    text(pdf, "Controlled reference dwelling | Modelled results", M, 28, 9)
    text(pdf, f"{number} / {total}", W-M, 28, 9, align="right")


def table(pdf, top, headers, rows, widths, line=19, size=10.5):
    assert abs(sum(widths) - WIDTH) < .01
    pdf.setLineWidth(.75)
    pdf.line(M, top, W-M, top)
    for i, values in enumerate([headers, *rows]):
        x = M
        y = top - (i + .70) * line
        for j, (value, width) in enumerate(zip(values, widths, strict=True)):
            face = "Bold" if i == 0 else "Roman"
            assert pdf.stringWidth(str(value), face, size) < width - 7, value
            text(pdf, value, x+3 if j == 0 else x+width/2, y, size, face, "left" if j == 0 else "center")
            x += width
        if i == 0:
            pdf.setLineWidth(.35)
            pdf.line(M, top-line, W-M, top-line)
    pdf.setLineWidth(.75)
    bottom = top-(len(rows)+1)*line
    pdf.line(M, bottom, W-M, bottom)
    return bottom


def plot(pdf, fig, bottom, height):
    with BytesIO() as stream:
        fig.savefig(stream, format="png", dpi=260, facecolor="white")
        stream.seek(0)
        img = ImageReader(stream)
        iw, ih = img.getSize()
        ratio = min(WIDTH/iw, height/ih)
        pdf.drawImage(img, (W-iw*ratio)/2, bottom+(height-ih*ratio)/2, iw*ratio, ih*ratio)
    plt.close(fig)


def weighted(frame, value):
    return np.average(frame[value], weights=frame.cell_weight)


def group_means(frame, value, group):
    return frame.groupby(group).apply(lambda d: weighted(d, value), include_groups=False)


def climate_data(weather, year):
    manifest = json.loads((weather / f"manifest_{year}.json").read_text())
    sites = {x["region"]: x for x in manifest}
    rows = []
    from funcs.aux_functions import regioni
    for code, name in regioni.items():
        site = sites[name]
        data = pd.read_csv(weather / site["epw"], header=None, skiprows=8, usecols=[1, 2, 6, 13])
        data.columns = ["month", "day", "temperature", "ghi"]
        daily = data.groupby(["month", "day"]).temperature.mean()
        rows.append({"region": code, "province": site["province"], "temperature": data.temperature.mean(),
                     "hdd": (18-daily).clip(lower=0).sum(), "cdd": (daily-26).clip(lower=0).sum(),
                     "ghi": data.ghi.sum()/1000})
    return pd.DataFrame(rows)


def cohort(pdf, data, area):
    text(pdf, "Table 1. Input profiles and eligible survey support", M, 721, 11, "Bold")
    rows = []
    for group, cell in data.groupby("archetype"):
        rows.append([f"A{group}", f"{cell.cell_n.sum():,}", f"{len(cell)}",
                     f"{100*cell.cell_weight.sum()/data.cell_weight.sum():.1f}%",
                     f"{weighted(cell,'members'):.2f}", f"{weighted(cell,'reported_heat_hours'):.2f}",
                     f"{100*weighted(cell,'cooling_active'):.1f}%"])
    table(pdf, 706, ["Archetype", "Survey n", "Runs", "Weight share", "Members", "Heat h/day", "Cooling use"],
          rows, [80, 68, 48, 79, 65, 80, WIDTH-420], line=29)
    fig, ax = plt.subplots(figsize=(6.7, 3), layout="constrained")
    shares = data.groupby("archetype").cell_weight.sum()
    ax.bar(range(4), 100*shares/shares.sum(), color=".55", edgecolor="black", width=.62)
    ax.set(xticks=range(4), xticklabels=[f"A{i}" for i in ARCH], ylim=(0, 100),
           ylabel="Weighted household share (%)")
    ax.grid(axis="y", color=".87", linewidth=.5)
    ax.set_axisbelow(True)
    plot(pdf, fig, 290, 220)
    text(pdf, "Fig. 1. Archetype shares within the eligible survey domain.", M, 275, 10)
    rows = [
        ["Physical dwelling", f"{area:g} m² Veneto reference, fixed across all cases"],
        ["Simulation", f"{len(data)} annual EUReCA 1C runs across 80 region/archetype cells"],
        ["Weather", "ERA5 point series, one province per region, 8,760 hours"],
        ["Household inputs", "One real profile per populated cell and cooling-use stratum"],
        ["Eligibility", "1–5 members, frequent heating, frequent or no cooling"],
        ["Heating / cooling", "Shared 21/10 °C heating rule and 26 °C active cooling"],
        ["Weighting", "ISTAT weight sums within eligible region/archetype cells"],
        ["Comparison", "Weather and household profile changes combined"],
    ]
    text(pdf, "Table 2. Case definition", M, 250, 11, "Bold")
    table(pdf, 237, ["Item", "Specification"], rows, [117, WIDTH-117], line=18, size=10)
    text(pdf, "Members and heat hours are profile means. Cooling share uses eligible household weights.", M, 62, 9, "Italic")
    text(pdf, "Each value represents the common reference dwelling.", M, 49, 9, "Italic")


def climate_page(pdf, climate, hdd_max):
    text(pdf, "Table 3. Annual weather at the assigned provincial sites", M, 721, 11, "Bold")
    rows = [[REGIONS[r.region-1], r.province, f"{r.temperature:.1f}", f"{r.hdd:,.0f}", f"{r.cdd:,.0f}",
             f"{r.ghi:,.0f}"] for r in climate.itertuples()]
    table(pdf, 706, ["Region", "Province", "Mean °C", "HDD18", "CDD26", "GHI kWh/m²"],
          rows, [136, 60, 70, 70, 70, WIDTH-406], line=17)
    fig, ax = plt.subplots(figsize=(7, 2.35), layout="constrained")
    ax.bar(range(20), climate.hdd, color=".55", edgecolor="black", linewidth=.45)
    ax.set(xticks=range(20), xticklabels=climate.province, ylabel="HDD18 (°C·day)", ylim=(0, hdd_max))
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", color=".87", linewidth=.5)
    ax.set_axisbelow(True)
    plot(pdf, fig, 105, 220)
    text(pdf, "Fig. 2. Heating degree days by assigned weather province.", M, 90, 10)
    text(pdf, "HDD18 and CDD26 use daily mean temperature. GHI is global horizontal irradiation.", M, 73, 9, "Italic")
    text(pdf, "Source: Copernicus ERA5 via Open-Meteo. February 29 omitted.", M, 58, 9, "Italic")


def monthly_page(pdf, monthly, limits):
    values = {key: group_means(monthly, key, "month") for key in ("heating_kwh", "cooling_kwh")}
    for index, (key, series) in enumerate(values.items()):
        fig, ax = plt.subplots(figsize=(7.1, 2.5), layout="constrained")
        ax.plot(series.index, series, color="black", marker="o" if index == 0 else "s",
                linewidth=1.1, markersize=4)
        ax.set(xticks=range(1,13), xticklabels=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
               ylim=(0,limits[key]), ylabel=f"{'Heating' if index==0 else 'Cooling'} (kWh)")
        ax.grid(axis="y", color=".85", linewidth=.5)
        plot(pdf, fig, 497-index*202, 198)
    text(pdf, "Fig. 3. Weighted monthly sensible demand per simulated dwelling.", M, 280, 10)
    rows = [[str(month), f"{values['heating_kwh'].loc[month]:,.0f}", f"{values['cooling_kwh'].loc[month]:,.0f}"]
            for month in range(1, 13)]
    table(pdf, 263, ["Month", "Sensible heating (kWh)", "Sensible cooling (kWh)"], rows,
          [91, (WIDTH-91)/2, (WIDTH-91)/2], line=14, size=10)
    text(pdf, "Hourly sensible loads are split by sign before integration. Axes match across editions.", M, 62, 9, "Italic")


def outcome_page(pdf, data, key, index, limit):
    pivot = group_means(data, key, ["region", "archetype"]).unstack("archetype")
    regional = group_means(data, key, "region")
    rows = [[REGIONS[region-1], *[f"{pivot.loc[region, a]:,.0f}" for a in ARCH],
             f"{regional.loc[region]:,.0f}"] for region in range(1,21)]
    means = group_means(data, key, "archetype").reindex(ARCH)
    rows.append(["All pilot regions", *[f"{x:,.0f}" for x in means], f"{weighted(data,key):,.0f}"])
    text(pdf, f"Table {index}. {OUTCOMES[key]} by region and archetype (kWh)", M, 721, 11, "Bold")
    table(pdf, 706, ["Region", "A1", "A2", "A3", "A4", "Weighted mean"], rows,
          [136, 67, 67, 67, 67, WIDTH-404], line=17)
    fig, ax = plt.subplots(figsize=(6.75, 2.5), layout="constrained")
    ax.bar(range(4), means, color=[".30",".45",".60",".75"], edgecolor="black", linewidth=.6, width=.58)
    ax.set(xticks=range(4), xticklabels=[f"A{x}" for x in ARCH], ylabel="kWh per year", ylim=(0,limit))
    ax.grid(axis="y", color=".87", linewidth=.5)
    ax.set_axisbelow(True)
    plot(pdf, fig, 108, 190)
    text(pdf, f"Fig. {index}. Survey-weighted pilot means by household archetype.", M, 91, 10)
    note = ("Annual appliance estimate uses common 2013 reference parameters and the survey's use inputs."
            if key=="appliance_kwh" else "Annual useful thermal demand at the building zone.")
    text(pdf, note, M, 72, 9, "Italic")


def he_results(run):
    summary = pd.read_csv(run / "summary.csv").set_index(["year", "metric"])
    hourly = {}
    for year in YEARS:
        frame = pd.read_csv(run / f"weighted_hourly_{year}.csv", parse_dates=["simulation_hour"])
        frame = frame.set_index("simulation_hour")
        assert len(frame) == 8760 and (frame.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
        for outcome in ("heating", "cooling"):
            series = frame[[f"base_{outcome}_kw", f"group_{outcome}_kw"]]
            np.testing.assert_allclose(series.sum(), summary.loc[(year, f"{outcome}_kwh"), ["baseline", "group"]])
            np.testing.assert_allclose(
                series.max(), summary.loc[(year, f"coincident_peak_{outcome}_kw"), ["baseline", "group"]])
        hourly[year] = frame[["base_heating_kw", "group_heating_kw"]]
    steps = [2000, 200, 500]
    limits = {
        key: (step * math.ceil(1.08 * summary.xs(key, level="metric")[["baseline", "group"]].max().max() / step), step)
        for key, step in zip(OUTCOMES, steps, strict=True)
    }
    peak_limit = 2 * math.ceil(1.06 * max(frame.max().max() for frame in hourly.values()) / 2)
    return summary, hourly, limits, peak_limit


def he_annual_page(pdf, summary, limits):
    text(pdf, "Table 7. Annual results by input set (kWh per dwelling)", M, 721, 11, "Bold")
    labels = ["Sensible heating", "Sensible cooling", "Appliance electricity"]
    rows = []
    for key, label in zip(OUTCOMES, labels, strict=True):
        r = summary.loc[key]
        rows.append([label, f"{r.baseline:,.1f}", f"{r.group:,.1f}", f"{r.change_pct:+.1f}%",
                     f"{r.paired_mean_absolute_change:,.1f}"])
    table(pdf, 706, ["Outcome", "Household", "H/E", "Change", "Mean absolute change"],
          rows, [144, 85, 78, 74, WIDTH-381], line=23)

    fig, axes = plt.subplots(3, 1, figsize=(7, 6.15))
    fig.subplots_adjust(left=.17, right=.94, top=.92, bottom=.12, hspace=.85)
    for ax, (key, label) in zip(axes, zip(OUTCOMES, labels, strict=True), strict=True):
        r = summary.loc[key]
        bars = ax.barh([1, 0], [r.baseline, r.group], height=.55, color=[".30", "white"],
                       edgecolor="black", linewidth=.65)
        bars[1].set_hatch("////")
        limit, step = limits[key]
        ax.set(xlim=(0, limit), xticks=range(0, limit+1, step), ylim=(-.52, 1.52),
               yticks=[1, 0], yticklabels=["Household", "H/E"])
        ax.set_title(label, loc="left", fontsize=10, pad=5)
        ax.grid(axis="x", color=".87", linewidth=.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Annual energy per dwelling (kWh)")
    plot(pdf, fig, 139, 437)
    text(pdf, "Fig. 7. Survey-weighted annual energy under household and H/E inputs.", M, 143, 10)


def he_peak_page(pdf, summary, hourly, limit):
    text(pdf, "Table 8. Hourly thermal peaks by input set (kW per dwelling)", M, 721, 11, "Bold")
    labels = {
        "peak_heating_kw": "Mean dwelling heating peak",
        "coincident_peak_heating_kw": "Coincident heating peak",
        "peak_cooling_kw": "Mean dwelling cooling peak",
        "coincident_peak_cooling_kw": "Coincident cooling peak",
    }
    rows = []
    for key, label in labels.items():
        r = summary.loc[key]
        rows.append([label, f"{r.baseline:.4f}", f"{r.group:.4f}", f"{r.change_pct:+.2f}%"])
    table(pdf, 706, ["Outcome", "Household", "H/E", "Change"],
          rows, [212, 100, 95, WIDTH-407], line=21)

    center = hourly["base_heating_kw"].idxmax()
    hours = np.arange(-24, 25)
    window = hourly.reindex(center + pd.to_timedelta(hours, unit="h"))
    assert window.notna().all().all()
    fig, ax = plt.subplots(figsize=(7, 4.15))
    fig.subplots_adjust(left=.12, right=.965, top=.94, bottom=.17)
    ax.axvline(0, color=".55", linewidth=.7, linestyle=":", zorder=0)
    ax.plot(hours, window.base_heating_kw, color="black", linewidth=1.45, label="Household")
    ax.plot(hours, window.group_heating_kw, color=".29", linewidth=1.45, linestyle="--", label="H/E")
    ticks = range(-24, 25, 6)
    ax.set(xlim=(-24, 24), ylim=(0, limit), xticks=ticks, xticklabels=[str(tick) for tick in ticks],
           yticks=range(0, limit+1, 2),
           xlabel="Hours from household heating peak", ylabel="Weighted sensible heating (kW per dwelling)")
    ax.grid(axis="y", color=".87", linewidth=.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    plot(pdf, fig, 249, 307)
    text(pdf, "Fig. 8. Weighted hourly heating load within 24 hours of the household peak.", M, 235, 10)
    text(pdf, "Table 9. Annual coincident heating peak timing", M, 183, 11, "Bold")
    rows = []
    for column, label in zip(hourly, ["Household", "H/E"], strict=True):
        peak = hourly[column].idxmax()
        offset = int((peak-center) / pd.Timedelta(hours=1))
        rows.append([label, peak.strftime("%d %b, %H:%M"), f"{offset:+d}" if offset else "0"])
    table(pdf, 168, ["Input set", "Day and time (model clock)", "Hours from household peak"],
          rows, [120, 181, WIDTH-301], line=20)


def build(run, weather, output, he_run=None):
    fonts()
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((run / "run_metadata.json").read_text())
    annual = {y: pd.read_csv(run / f"annual_{y}.csv") for y in YEARS}
    monthly = {y: pd.read_csv(run / f"monthly_{y}.csv") for y in YEARS}
    climate = {y: climate_data(weather, w) for y, w in YEARS.items()}
    for year, data in annual.items():
        count = metadata["runs_per_wave"][str(year)]
        case_key = ["region", "archetype", "cooling_active"]
        assert len(data) == count and not data.duplicated(case_key).any()
        assert data[["region","archetype"]].drop_duplicates().shape[0] == 80
        assert len(monthly[year]) == 12 * count
        assert not monthly[year].duplicated(case_key + ["month"]).any()
        check = monthly[year].groupby(case_key)[["heating_kwh", "cooling_kwh"]].sum()
        assert np.allclose(check, data.set_index(case_key)[check.columns].sort_index())
        assert np.isfinite(data[list(OUTCOMES)]).all().all() and data[list(OUTCOMES)].ge(0).all().all()
    hdd_max = math.ceil(max(d.hdd.max() for d in climate.values()) / 500) * 500
    monthly_limits = {k: max(50, math.ceil(1.08 * max(group_means(d,k,"month").max() for d in monthly.values())/50)*50)
                      for k in ("heating_kwh","cooling_kwh")}
    annual_limits = {k: max(100, math.ceil(1.08 * max(group_means(d,k,"archetype").max() for d in annual.values())/100)*100)
                     for k in OUTCOMES}
    total = 8 if he_run else 6
    if he_run:
        he_summary, he_hourly, he_limits, he_peak_limit = he_results(he_run)
    for year in YEARS:
        path = output / f"ita_domes_{year}_paired_pilot.pdf"
        pdf = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        pdf.setTitle(f"ita-domes {year} paired pilot")
        page(pdf, year, 1, "Survey profiles and simulation design", total)
        cohort(pdf, annual[year], metadata["reference_floor_area_m2"])
        pdf.showPage()
        page(pdf, year, 2, "Regional weather inputs", total)
        climate_page(pdf, climate[year], hdd_max)
        pdf.showPage()
        page(pdf, year, 3, "Monthly heating and cooling", total)
        monthly_page(pdf, monthly[year], monthly_limits)
        pdf.showPage()
        for index, (key, title) in enumerate(OUTCOMES.items(), 4):
            page(pdf, year, index, title, total)
            outcome_page(pdf, annual[year], key, index, annual_limits[key])
            pdf.showPage()
        if he_run:
            page(pdf, year, 7, "Annual demand under household and H/E inputs", total)
            he_annual_page(pdf, he_summary.loc[year], he_limits)
            pdf.showPage()
            page(pdf, year, 8, "Hourly heating loads around the peak", total)
            he_peak_page(pdf, he_summary.loc[year], he_hourly[year], he_peak_limit)
            pdf.showPage()
        pdf.save()
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--weather", type=Path, default=Path("output/weather/era5"))
    parser.add_argument("--output", type=Path, default=Path("output/pdf"))
    parser.add_argument("--he-run", type=Path, help="Completed H/E group swap results")
    args = parser.parse_args()
    build(args.run, args.weather, args.output, args.he_run)
