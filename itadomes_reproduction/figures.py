import csv
import json
import math
import os
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shapefile
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import FixedLocator

FONT = (
    Path(os.environ.get("WINDIR", "/usr/share/fonts/truetype/msttcorefonts")) / "Fonts"
)
for filename in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    if (FONT / filename).is_file():
        fontManager.addfont(str(FONT / filename))
plt.rcParams.update(
    {
        "font.family": FontProperties(fname=FONT / "times.ttf").get_name()
        if (FONT / "times.ttf").is_file()
        else "DejaVu Serif",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "hatch.linewidth": 0.45,
    }
)

REGIONS = {
    1: "Piemonte",
    2: "Valle d’Aosta",
    3: "Lombardia",
    4: "Trentino-Alto Adige",
    5: "Veneto",
    6: "Friuli-Venezia Giulia",
    7: "Liguria",
    8: "Emilia-Romagna",
    9: "Toscana",
    10: "Umbria",
    11: "Marche",
    12: "Lazio",
    13: "Abruzzo",
    14: "Molise",
    15: "Campania",
    16: "Puglia",
    17: "Basilicata",
    18: "Calabria",
    19: "Sicilia",
    20: "Sardegna",
}
YEARS = (2013, 2021)
CARRIER_IDX = (0, 1, 3, 2, 4)
CARRIERS = ("Electricity", "Natural gas", "Biomass", "LPG", "Gas oil and diesel")
USES = (
    "Space heating",
    "Space cooling",
    "Water heating",
    "Cooking",
    "Lighting and appliances",
    "Other",
)
DIVERGE = LinearSegmentedColormap.from_list("signed", ["#984929", "#f7f5eb", "#274e72"])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "positive", ["#f3f2e8", "#79a0b6", "#1d4564"]
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def load_results(dataset):
    archetypes = {region: {} for region in REGIONS}
    for row in rows(dataset / "regional_archetypes.csv"):
        region, kind = int(row["region"]), int(row["archetype"])
        archetypes[region][kind] = float(row["weighted_change_pp"])
    assert all(
        len(values) == 4 and abs(sum(values.values())) < 1e-8
        for values in archetypes.values()
    )

    arera_source = dataset / "arera_holdout.csv"
    province_months = rows(arera_source)
    assert len({(r["province"], r["month"]) for r in province_months}) == 306
    meter = {}
    for region in REGIONS:
        records = [row for row in province_months if int(row["region"]) == region]
        if records:
            count = len({row["province"] for row in records})
            assert len(records) == 3 * count
            observed = mean(float(row["arera"]) for row in records)
            modeled = mean(float(row["combined_electric"]) for row in records)
            meter[region] = [count, observed, modeled, modeled - observed]
    assert sum(x[0] for x in meter.values()) == 102
    assert abs(sum(x[0] * x[-1] for x in meter.values()) / 102 - 0.29) < 0.005

    case = json.loads((dataset / "case.json").read_text(encoding="utf-8-sig"))
    full = np.asarray(case["expected"]["Full"]["Provincial ERA5"])
    grouped = np.asarray(case["expected"]["HE"]["Provincial ERA5"])
    simul = np.stack([full[:, [0, 8]], grouped[:, [0, 8]]])
    observed = np.asarray(
        [case["benchmark_targets"][case["benchmark_years"].index(y)] for y in YEARS]
    ).T
    relative = (simul - observed) / observed * 100
    changes = np.diff(np.concatenate((observed[np.newaxis], simul)), axis=2)[:, :, 0]
    changes /= np.concatenate((observed[np.newaxis], simul))[:, :, 0]
    carrier = simul[0, CARRIER_IDX, :].T
    assert np.allclose(
        carrier / carrier.sum(axis=1, keepdims=True) * 100,
        [[15.1, 58.2, 20.2, 4.5, 2.0], [17.4, 54.9, 20.3, 5.1, 2.2]],
        atol=0.052,
    )

    euro = json.loads(
        (dataset / "eurostat_end_use.json").read_text(encoding="utf-8-sig")
    )
    assert euro["id"] == ["freq", "nrg_bal", "siec", "unit", "geo", "time"]
    cats = euro["dimension"]["siec"]["category"]["index"]
    size = euro["size"][2]
    use_carriers = ("E7000", "G3000", "R5110-5150_W6000RI", "O4630", "O4671")
    earlier = [
        euro["value"].get(str((balance * size + cats["TOTAL"]) * 2))
        for balance in range(7)
    ]
    assert all(v in (None, 0) for v in earlier)
    blocks = []
    for code in use_carriers:
        sector = [
            euro["value"].get(str((balance * size + cats[code]) * 2 + 1), 0.0)
            for balance in range(7)
        ]
        assert math.isclose(sector[0], sum(sector[1:]), abs_tol=0.002)
        blocks.append(sector[1:])
    blocks = np.asarray(blocks)
    enduses = np.stack([blocks.sum(axis=0), blocks[0]])
    return archetypes, meter, carrier, relative, changes, enduses


def save(fig, name, output):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=450, facecolor="white")
    plt.close(fig)


def workflow(output):
    fig = plt.figure(figsize=(6.55, 4.0))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, width, height, label):
        ax.add_patch(
            Rectangle(
                (x - width / 2, y - height / 2),
                width,
                height,
                fill=False,
                edgecolor="0.16",
                linewidth=0.7,
            )
        )
        ax.text(x, y, label, ha="center", va="center", linespacing=1.12)

    def connector(start, end, arrow=True):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>" if arrow else "-",
                mutation_scale=8,
                linewidth=0.65,
                color="0.16",
                shrinkA=0,
                shrinkB=0,
            )
        )

    for x, label in [
        (0.171, "ISTAT household surveys\n2013 and 2021"),
        (0.50, "Calendar-year ERA5\n110 locations"),
        (0.829, "Appliance and system\nperformance by year"),
    ]:
        box(x, 0.88, 0.297, 0.126, label)
        connector((x, 0.817), (x, 0.755), arrow=False)
    connector((0.171, 0.755), (0.829, 0.755), arrow=False)
    connector((0.336, 0.755), (0.336, 0.691))
    box(
        0.336,
        0.625,
        0.62,
        0.132,
        "Full household inputs\nFit temperature offsets to 2021 national balances",
    )
    connector((0.336, 0.559), (0.336, 0.487))
    box(
        0.336,
        0.42,
        0.62,
        0.134,
        "Fixed offsets in both survey years\nFull and grouped heating/electricity inputs",
    )
    connector((0.336, 0.353), (0.336, 0.278), arrow=False)
    connector((0.171, 0.278), (0.50, 0.278), arrow=False)
    for x, label in [
        (0.171, "National carrier totals\nand between-year change"),
        (0.50, "Paired simulations\nfor individual contributions"),
    ]:
        connector((x, 0.278), (x, 0.191))
        box(x, 0.124, 0.297, 0.134, label)
    box(
        0.829,
        0.42,
        0.297,
        0.134,
        "Separate 2021 electricity\nsimulation and ARERA data",
    )
    connector((0.829, 0.353), (0.829, 0.191))
    box(
        0.829,
        0.124,
        0.297,
        0.134,
        "Summer use relative to baseline\nin matched provinces",
    )
    save(fig, "method_flow", output)


def geography(dataset):
    reader = shapefile.Reader(str(dataset / "regions.shp"), encoding="utf-8")
    shapes = {}
    for record in reader.iterShapeRecords():
        ident = int(record.record.as_dict()["COD_REG"])
        rings = [*record.shape.parts, len(record.shape.points)]
        vertices, codes = [], []
        for start, stop in zip(rings, rings[1:]):
            points = record.shape.points[start:stop]
            assert points[0] == points[-1]
            vertices.extend(points)
            codes.extend(
                [
                    PlotPath.MOVETO,
                    *([PlotPath.LINETO] * (len(points) - 2)),
                    PlotPath.CLOSEPOLY,
                ]
            )
        shapes[ident] = PlotPath(vertices, codes)
    assert shapes.keys() == REGIONS.keys(), shapes.keys()
    return shapes, reader.bbox


def map_panel(ax, geo, values, cmap, norm, title):
    shapes, (left, south, right, north) = geo
    for ident, path in shapes.items():
        missing = ident not in values
        ax.add_patch(
            PathPatch(
                path,
                facecolor="white" if missing else cmap(norm(values[ident])),
                edgecolor="#494744",
                linewidth=0.31,
                hatch="////" if missing else None,
            )
        )
    ax.set(
        xlim=(left - 14000, right + 14000),
        ylim=(south - 14000, north + 14000),
        aspect="equal",
    )
    ax.set_title(title, pad=2)
    ax.set_axis_off()


def colorbar(fig, position, cmap, norm, label, ticks):
    ax = fig.add_axes(position)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal"
    )
    bar.locator = FixedLocator(ticks)
    bar.update_ticks()
    bar.ax.tick_params(length=2.5, pad=2)
    bar.set_label(label, labelpad=2)


def regional_archetypes(geo, archetypes, output):
    extreme = max(
        abs(value) for by_kind in archetypes.values() for value in by_kind.values()
    )
    span = 5 * math.ceil(extreme / 5)
    norm = TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span)
    fig, axes = plt.subplots(1, 4, figsize=(6.55, 2.56))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.27, top=0.90, wspace=0.03)
    for kind, ax in enumerate(axes, 1):
        map_panel(
            ax,
            geo,
            {r: v[kind] for r, v in archetypes.items()},
            DIVERGE,
            norm,
            f"A{kind}",
        )
    colorbar(
        fig,
        (0.29, 0.145, 0.42, 0.037),
        DIVERGE,
        norm,
        "Change in household share (percentage points)",
        np.linspace(-span, span, 5),
    )
    save(fig, "regional_archetypes", output)


def format_share(values):
    return values / np.sum(values) * 100


def pies(data, categories, headings, colors, name, units, output):
    fig = plt.figure(figsize=(6.55, 2.42))
    # Separate numeric columns keep small slices readable in both survey years.
    for i, (values, title) in enumerate(zip(data, headings)):
        ax = fig.add_axes((0.028 + 0.258 * i, 0.193, 0.222, 0.68))
        ax.pie(
            values,
            startangle=90,
            counterclock=False,
            colors=colors,
            wedgeprops={"edgecolor": "white", "linewidth": 0.65},
            radius=0.99,
        )
        fig.text(
            0.139 + 0.258 * i, 0.932, title, ha="center", va="center", fontsize=10.4
        )
        fig.text(
            0.139 + 0.258 * i,
            0.106,
            f"{values.sum() / 1_000:,.2f} {units}",
            ha="center",
            va="center",
            fontsize=9.5,
        )
    y = 0.81
    for i, color in enumerate(colors):
        fig.patches.append(
            Rectangle(
                (0.525, y - 0.017),
                0.019,
                0.042,
                facecolor=color,
                edgecolor="0.25",
                linewidth=0.32,
                transform=fig.transFigure,
            )
        )
        fig.text(0.556, y, categories[i], va="center", ha="left", fontsize=9.4)
        for j in range(2):
            percentage = format_share(data[j])[i]
            fig.text(
                0.883 + 0.095 * j,
                y,
                f"{percentage:.1f}%",
                va="center",
                ha="right",
                fontsize=9.4,
            )
        y -= 0.116
    for i, title in enumerate(headings):
        fig.text(
            0.883 + 0.095 * i, 0.932, title, ha="right", va="center", fontsize=9.25
        )
    save(fig, name, output)


def relative_comparison(relative, output):
    indices = [0, 1, 3]
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.62), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.203, right=0.966, bottom=0.29, top=0.85, wspace=0.13)
    y = np.arange(len(indices))
    for year_index, ax in enumerate(axes):
        full = relative[0, indices, year_index]
        grouped = relative[1, indices, year_index]
        for j, (a, b) in enumerate(zip(full, grouped)):
            ax.plot([a, b], [j, j], color="0.49", lw=0.8, zorder=2)
        ax.axvspan(-5, 5, facecolor="0.95", zorder=0)
        ax.axvline(0, color="0.37", linewidth=0.65, zorder=1)
        ax.scatter(full, y, marker="o", c="0.12", s=24, label="Full", zorder=3)
        ax.scatter(
            grouped,
            y,
            marker="s",
            facecolors="white",
            edgecolors="0.12",
            linewidths=0.85,
            s=25,
            label="H/E",
            zorder=3,
        )
        ax.set(
            yticks=y,
            yticklabels=[CARRIERS[i] for i in range(3)],
            ylim=(2.54, -0.54),
            xlim=(-12, 12),
            xticks=[-10, -5, 0, 5, 10],
            title=str(YEARS[year_index]),
        )
        ax.tick_params(axis="y", length=0)
        ax.spines[["right", "top", "left"]].set_visible(False)
    fig.supxlabel(
        "Deviation from national reference (%)", x=0.585, y=0.152, fontsize=10
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.585, 0.006),
        ncol=2,
        handletextpad=0.3,
    )
    save(fig, "relative_model_deviation", output)
