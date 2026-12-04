"""Render three matched replications of the CLIMA ita-domes tables and figures."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import PathPatch
from matplotlib.path import Path as DrawPath
from matplotlib.ticker import MaxNLocator
from reportlab.lib.colors import black
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

from funcs.clima_energy import EDITIONS, FUELS, GWH_PER_KTOE, USES, weather_run
from funcs.report_paired_survey import M, W, WIDTH, fonts, plot, plt, table, text


TOTAL = 15
TABLE_ONE = {
    2013: [
        ("Building type", "Single-family, multifamily or terraced, or apartment block (<10, 10-27, >27 units)"),
        ("Construction period", "Before 1900, 1900-1949, decades from 1950 to 1999, or 2000 onward"),
        ("Exterior wall construction", "Concrete, stone, masonry, or wood"),
        ("Wall insulation", "Present or absent, with a separate recent-improvement response"),
        ("Window-frame material", "Wood, metal, or PVC, with counts by type"),
        ("Surface exposure", "North, east, south, and west indicators"),
        ("Apartment position", "Basement, ground/mezzanine, intermediate, or top floor"),
        ("Floor area", "10-19, 20-39, 40-59, 60-89, 90-119, 120-149, or 150+ m²"),
    ],
    2021: [
        ("Building type", "Survey dwelling category, harmonised to the five types used for model matching"),
        ("Construction period", "Survey year bands converted to construction-age midpoints for matching"),
        ("Exterior wall construction", "Exterior wall layers inherited from the matched 2013 dwelling"),
        ("Wall insulation", "Survey insulation information. Model insulation inherited from the matched dwelling"),
        ("Window-frame material", "Wood, aluminium, or PVC. Model window properties inherited from the matched dwelling"),
        ("Surface exposure", "Orientation and exposed surfaces inherited from the matched dwelling"),
        ("Apartment position", "Floor position inherited from the matched dwelling"),
        ("Floor area", "Survey floor-area class midpoint used to select a 2013 dwelling"),
    ],
}
TABLE_TWO = [
    ("Lighting", "Traditional and energy-saving bulbs", "Electricity"),
    ("Small appliances", "Vacuum, iron, food preparation, microwave", "Electricity"),
    ("Refrigeration", "Refrigerators and freezers", "Electricity"),
    ("Large appliances", "Washers, dryers and dishwashers", "Electricity"),
    ("Screens", "Televisions and computers", "Electricity"),
    ("Standby", "Standby allowance for other devices", "Electricity"),
    ("Cooking", "Hobs and ovens", "Electricity, gas, LPG, biomass"),
    ("Domestic hot water", "Hot-water demand and system losses", "Electricity and heating fuels"),
]
PUBLISHED = [
    ("Electricity", 5760, 5759, 5525, 5752),
    ("Natural gas", 18073, 18090, 15151, 17115),
    ("LPG", 1192, 1552, 1080, 1472),
    ("Biomass", 6633, 6265, 5676, 6036),
    ("Gas oil and diesel", 1506, 682, 1158, 640),
    ("District heat", 931, 86, 818, 76),
]


def header(pdf, edition, page, title):
    text(pdf, "ita-domes | CLIMA regional energy replication", M, 806, 10, "Italic")
    text(pdf, edition, W-M, 806, 11, "Bold", "right")
    pdf.setLineWidth(.45)
    pdf.line(M, 794, W-M, 794)
    text(pdf, title, M, 757, 19, "Bold")
    text(pdf, f"{page} / {TOTAL}", W-M, 27, 9, align="right")


def wrapped_table(pdf, top, headings, rows, widths):
    styles = [ParagraphStyle(font, fontName=font, fontSize=9.5, leading=12) for font in ("Bold", "Roman")]
    content = [[Paragraph(item.replace("&", "&amp;").replace("<", "&lt;"), styles[min(i, 1)])
                for item in row] for i, row in enumerate([headings, *rows])]
    grid = Table(content, colWidths=widths, style=TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 0), (-1, 0), .75, black), ("LINEBELOW", (0, 0), (-1, 0), .35, black),
        ("LINEBELOW", (0, -1), (-1, -1), .75, black),
    ]))
    _, height = grid.wrapOn(pdf, WIDTH, 600)
    grid.drawOn(pdf, M, top-height)
    return top-height


def inputs_page(pdf, year, edition, count):
    header(pdf, edition, 1, "Building and appliance inputs")
    text(pdf, f"{count:,} eligible household pairs | Full inputs and H/E archetypes", M, 731, 10)
    text(pdf, "Table 1. Summary of survey questions and model inputs", M, 698, 11, "Bold")
    bottom = wrapped_table(pdf, 684, ["Survey characteristic", "Categories or model inputs"],
                           TABLE_ONE[year], [159, WIDTH-159])
    text(pdf, "Table 2. Description of energy-consuming domestic devices", M, bottom-32, 11, "Bold")
    bottom = wrapped_table(pdf, bottom-46, ["Category", "Devices or system", "Energy carriers"],
                           TABLE_TWO, [108, 205, WIDTH-313])
    text(pdf, "H/E assigns H-group heating hours and E-group appliance electricity.", M, bottom-28, 9, "Italic")
    text(pdf, "Both approaches share the dwelling, weather file and household cooling schedule.",
         M, bottom-43, 9, "Italic")
    pdf.showPage()


def national_page(pdf, edition, years, national, benchmark):
    header(pdf, edition, 2, "Final energy by carrier")
    text(pdf, "Table 3. National energy balance and ita-domes results (ktoe)", M, 718, 11, "Bold")
    for offset, year in enumerate(years):
        top = 680 - offset*176
        text(pdf, f"{year} weather and national balance", M, top+12, 10.5, "Bold")
        full = national.loc[(year, "full"), list(FUELS)] / GWH_PER_KTOE
        reduced = national.loc[(year, "reduced"), list(FUELS)] / GWH_PER_KTOE
        reference = benchmark.loc[year]
        rows = [
            [label, f"{reference[fuel]:,.0f}", f"{full[fuel]:,.0f}", f"{reduced[fuel]:,.0f}",
             f"{100*(full[fuel]/reference[fuel]-1):+.1f}%",
             f"{100*(reduced[fuel]/reference[fuel]-1):+.1f}%",
             f"{100*(reduced[fuel]/full[fuel]-1):+.1f}%" if full[fuel] else "-"]
            for fuel, label in FUELS.items()
        ]
        table(pdf, top, ["Carrier", "Balance", "Full", "H/E", "Full vs balance", "H/E vs balance", "H/E vs full"],
              rows, [117, 54, 54, 52, 79, 79, WIDTH-435], line=18, size=9.5)
    text(pdf, "Benchmark: Eurostat complete energy balances, household final consumption, Italy.",
         M, 117, 9, "Italic")
    text(pdf, "Gas oil and diesel corresponds to the paper's Gasoline row. Biomass includes charcoal in the balance.",
         M, 102, 9, "Italic")
    text(pdf, "DHW is included in carrier totals. Solar, other fuels and unassigned demand sit outside the six rows.",
         M, 87, 9, "Italic")
    reference = benchmark.loc[list(years), list(FUELS)]
    errors = []
    for arm in ("full", "reduced"):
        estimate = national.xs(arm, level="approach")[list(FUELS)] / GWH_PER_KTOE
        errors.append(100 * estimate.sub(reference).abs().to_numpy().sum() / reference.to_numpy().sum())
    text(pdf, f"Three-year absolute deviation weighted by balance totals: Full {errors[0]:.1f}%, H/E {errors[1]:.1f}%.",
         M, 66, 9, "Italic")
    pdf.showPage()


def reference_page(pdf, key, edition, years, work, paired_root, province_weather=False):
    header(pdf, edition, 3, "Published benchmark and paired outcomes")
    text(pdf, "Published Table 3. National energy balance and original ita-domes results (ktoe)",
         M, 714, 11, "Bold")
    table(pdf, 697, ["Carrier", "2013 balance", "2013 model", "2014 balance", "2014 model"],
          [[name, *(f"{x:,}" for x in values)] for name, *values in PUBLISHED],
          [157, 88, 88, 88, WIDTH-421], line=19, size=10)
    text(pdf, "The publication combined typical weather with station observations for 30 provinces.",
         M, 544, 9, "Italic")
    text(pdf, "Paired outcomes under each ERA5 weather year", M, 511, 11, "Bold")
    rows = []
    for weather_year in years:
        path = weather_run(work, paired_root, key, weather_year, province_weather)
        summary = pd.read_csv(path / "summary.csv", index_col="metric")
        for metric, name in (("heating_kwh", "Annual sensible heating (kWh)"),
                             ("cooling_kwh", "Annual sensible cooling (kWh)"),
                             ("appliance_kwh", "Annual appliance electricity (kWh)"),
                             ("coincident_peak_heating_kw", "Coincident heating peak (kW)")):
            r = summary.loc[metric]
            digits = 2 if metric.endswith("_kw") else 1
            rows.append([str(weather_year), name, f"{r.full:,.{digits}f}", f"{r.reduced:,.{digits}f}", f"{r.bias_pct:+.2f}%"])
    table(pdf, 495, ["Weather", "Outcome per dwelling", "Full", "H/E", "H/E vs full"],
          rows, [65, 170, 90, 90, WIDTH-415], line=16, size=10)
    notes = [
        "Annual paired outcomes are ISTAT-weighted means. Peak is the maximum of the weighted hourly load.",
        "National and regional totals expand eligible weights to each region's full survey household total.",
        ("Provincial ERA5 is from Earthmover, with a 6.5 °C/km elevation adjustment. February 29 is omitted."
         if province_weather else "ERA5 uses one representative province per region and omits 29 February."),
        "Cooling electricity uses sensible load divided by 2.2 and includes load at the 40 °C off setpoint.",
        "Heating and DHW use 2013 system efficiencies. Electricity uses a COP of 3.2 for heat pumps.",
        "Cooking uses the same frequency-to-hours mapping and device powers for both surveys.",
    ]
    if province_weather:
        notes[3:3] = [
            "Province is observed for Bolzano and Trento, implied in Valle d'Aosta and imputed elsewhere.",
            "Imputation uses a census population proxy. Heating and cooling seasons follow regional climate zones.",
        ]
    if key == "2021":
        notes += [
            "2021 uses matched 2013 dwellings. Heating and DHW carriers use reported 2021 values where available.",
            "Fuel switches use 2013 median efficiencies for the reported carrier where available.",
        ]
    else:
        if key == "2013_before":
            notes.append("The legacy run counts dryer and dishwasher code 98 as 98 cycles per week.")
        else:
            notes.append("The corrected run treats code 98 as 12 cycles per year and recalculates the original E-group means.")
    for j, note in enumerate(notes):
        text(pdf, note, M, 264-j*(12 if province_weather else 14), 9, "Italic")
    if province_weather:
        sample = pd.read_csv(work / "province_heating_diagnostics.csv", keep_default_na=False)
        sample = sample.loc[sample.edition.eq(key) & sample.province.isin(["BL", "PD"])]
        veneto = sample.set_index(["weather_year", "province"])
        counts = veneto.loc[years[0]].loc[["BL", "PD"], "pairs"]
        text(pdf, f"Belluno / Padova heating check (n = {counts.iloc[0]} / {counts.iloc[1]})", M, 137, 10, "Bold")
        metrics = ("hdd18", "full_reported_heating_hours", "reduced_heating_hours",
                   "full_heating_kwh", "reduced_heating_kwh")
        rows = []
        for year in years:
            values = veneto.loc[year].loc[["BL", "PD"]]
            rows.append([str(year), *[" / ".join(f"{v:,.{digits}f}" for v in values[field])
                                      for field, digits in zip(metrics, (0, 2, 2, 0, 0), strict=True)]])
        table(pdf, 126, ["Weather", "HDD (18 °C)", "Reported h/day", "H-group h/day", "Full heat (kWh)",
                         "H/E heat (kWh)"], rows, [49, 91, 86, 86, 96, WIDTH-408], line=14, size=9)
        text(pdf, "Values are in Belluno / Padova order. Heating demand is the weighted mean per dwelling.",
             M, 56, 8, "Italic")
    pdf.showPage()


def read_regions(shapefile_path):
    with shapefile.Reader(str(shapefile_path)) as reader:
        records = {}
        for shape_record in reader.iterShapeRecords():
            region = int(shape_record.record["COD_REG"])
            shape = shape_record.shape
            points = np.asarray(shape.points)
            codes = np.full(len(points), DrawPath.LINETO, dtype=np.uint8)
            starts = np.asarray(shape.parts, dtype=int)
            codes[starts] = DrawPath.MOVETO
            codes[np.r_[starts[1:], len(points)]-1] = DrawPath.CLOSEPOLY
            records[region] = DrawPath(points, codes)
        assert set(records) == set(range(1, 21))
        return records, reader.bbox


def map_page(pdf, edition, page, number, year, arm, regional, extents, shapes, bbox, province_weather=False):
    if number == 1:
        title = "Regional distribution of energy consumption by end use"
        metrics = USES
    else:
        title = "Regional distribution of energy consumption by carrier"
        metrics = {key: FUELS[key] for key in ("Electric", "NaturalGas", "Biomass", "LPG")}
    header(pdf, edition, page, title)
    weather = "provincial ERA5" if province_weather else "ERA5"
    approach = "Full household inputs" if arm == "full" else "H/E user archetypes"
    text(pdf, f"{year} {weather} weather | {approach}", M, 732, 10)
    fig, axes = plt.subplots(2, 2, figsize=(7, 7.8))
    fig.subplots_adjust(left=.04, right=.94, top=.95, bottom=.035, hspace=.17, wspace=.22)
    x0, y0, x1, y1 = bbox
    for letter, ax, (metric, label) in zip("abcd", axes.flat, metrics.items(), strict=True):
        collection = PatchCollection([PathPatch(shape) for shape in shapes.values()],
                                     cmap="OrRd", norm=Normalize(0, extents[metric]),
                                     edgecolor=".68", linewidth=.24)
        collection.set_array(regional.loc[list(shapes), metric].to_numpy())
        ax.add_collection(collection)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
        ax.set_axis_off()
        ax.set_title(f"{label} (GWh)", fontsize=9, pad=3)
        ax.text(0, -.02, f"({letter})", transform=ax.transAxes, fontsize=10)
        scale = fig.colorbar(collection, ax=ax, fraction=.048, pad=.035, shrink=.89)
        scale.locator = MaxNLocator(nbins=5, integer=True)
        scale.update_ticks()
        scale.ax.tick_params(labelsize=7)
    plot(pdf, fig, 130, 582)
    caption = {1: "(a) Space heating, (b) space cooling, (c) electrical appliances, (d) cooking.",
               2: "(a) Electricity, (b) natural gas, (c) biomass, (d) LPG."}
    text(pdf, f"Fig. {number}. {caption[number]}", M, 105, 10)
    text(pdf, "The colour scale for each outcome is shared across all weather years, editions and approaches.",
         M, 87, 9, "Italic")
    pdf.showPage()


def render(work, paired_root, boundaries, output, province_weather=False):
    energy = pd.read_csv(work / "regional_final_energy_gwh.csv")
    benchmark = pd.read_csv(work / "benchmark_ktoe.csv", index_col="weather_year")
    shapes, bbox = read_regions(boundaries)
    metrics = list(USES) + list(FUELS)
    assert np.isfinite(energy[metrics]).all().all() and energy[metrics].ge(0).all().all()
    assert len(energy) == 3*3*2*20
    extents = {m: MaxNLocator(nbins=5, integer=True).tick_values(0, energy[m].max())[-1] for m in metrics}
    output.mkdir(parents=True, exist_ok=True)
    fonts()
    for key, (survey, years, edition, _) in EDITIONS.items():
        source = energy.loc[energy.edition.eq(key)]
        national = source.groupby(["weather_year", "approach"])[metrics].sum()
        paired = pd.read_csv(weather_run(work, paired_root, key, years[0], province_weather) / "paired_results.csv",
                             usecols=["id"])
        tag = "provincial_" if province_weather else ""
        path = output / f"ita_domes_clima_{tag}{key}.pdf"
        pdf = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        pdf.setTitle(f"ita-domes | CLIMA regional energy replication | {edition}")
        inputs_page(pdf, survey, edition, len(paired))
        national_page(pdf, edition, years, national, benchmark)
        reference_page(pdf, key, edition, years, work, paired_root, province_weather)
        page = 4
        for year in years:
            for number in (1, 2):
                for arm in ("full", "reduced"):
                    regional = source.loc[source.weather_year.eq(year) & source.approach.eq(arm)].set_index("region")
                    map_page(pdf, edition, page, number, year, arm, regional, extents, shapes, bbox, province_weather)
                    page += 1
        assert page == TOTAL+1
        pdf.save()
        print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--paired-root", type=Path, default=Path("output/reduced_household"))
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/pdf"))
    parser.add_argument("--province-weather", action="store_true")
    args = parser.parse_args()
    render(args.work, args.paired_root, args.boundaries, args.output, args.province_weather)
