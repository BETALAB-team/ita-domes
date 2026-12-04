import csv
import math
from calendar import monthrange
from collections import defaultdict
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from . import figures as plot

YEAR = 2021
SUMMER = (6, 7, 8)
SHOULDER = (4, 5, 9, 10)


def load_electricity(dataset):
    docs = defaultdict(dict)
    with (dataset / "arera_monthly.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        for r in csv.DictReader(source):
            key = int(r["region"]), r["province"]
            month = int(r["month"])
            assert month not in docs[key]
            docs[key][month] = (
                float(r["arera_kwh_per_meter"]),
                float(r["modeled_calibrated_kwh_per_household"]),
            )

    assert len(docs) == 102 and all(len(r) == 12 for r in docs.values())
    with (dataset / "arera_holdout.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        past = {
            (int(r["region"]), r["province"], int(r["month"])): (
                float(r["arera"]),
                float(r["combined_electric"]),
            )
            for r in csv.DictReader(source)
        }
    assert len(past) == 306
    monthly_by_period = defaultdict(list)
    season_by_region = defaultdict(list)
    days = {m: monthrange(YEAR, m)[1] for m in range(1, 13)}
    season_days = sum(days[m] for m in SUMMER)
    shoulder_days = sum(days[m] for m in SHOULDER)
    for (region, province), r in docs.items():
        baseline = tuple(
            sum(r[q][i] for q in SHOULDER) / shoulder_days for i in range(2)
        )
        for m in SUMMER:
            daily = tuple(v / days[m] for v in r[m])
            assert all(
                math.isclose(a - b, old, abs_tol=1e-10)
                for a, b, old in zip(
                    daily, baseline, past[region, province, m], strict=True
                )
            )
            monthly_by_period[m].append(daily)
        season_by_region[region].append(
            tuple(sum(r[m][i] for m in SUMMER) / season_days for i in range(2))
        )
    monthly = [
        [mean(x[i] for x in monthly_by_period[m]) for m in SUMMER] for i in range(2)
    ]
    regions = {
        k: (len(v), mean(x[0] for x in v), mean(x[1] for x in v))
        for k, v in season_by_region.items()
    }
    return monthly, regions


def monthly_chart(monthly, output):
    obs, sim = monthly
    low = math.floor(min(obs + sim) * 2) / 2
    high = math.ceil(max(obs + sim) * 2) / 2
    fig, ax = plt.subplots(figsize=(5.9, 2.75))
    ax.plot(
        SUMMER,
        obs,
        color="black",
        linewidth=1.1,
        marker="o",
        markersize=4.5,
        label="ARERA (per meter)",
    )
    ax.plot(
        SUMMER,
        sim,
        color="#505050",
        linewidth=1.1,
        linestyle="--",
        marker="s",
        markersize=4.5,
        markerfacecolor="white",
        label="Simulation (per household)",
    )
    ax.set(
        xticks=SUMMER,
        xticklabels=["June", "July", "August"],
        xlim=(5.82, 8.18),
        ylabel="Average daily electricity use (kWh/day)",
        ylim=(low - 0.1, high + 0.1),
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.tick_params(axis="both", direction="out", width=0.65, length=3)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncols=2,
        fontsize=9.3,
    )
    fig.subplots_adjust(left=0.15, bottom=0.15, right=0.985, top=0.86)
    plot.save(fig, "electricity_monthly", output)


def region_maps(regions, geo, output):
    low = math.floor(min(v for r in regions.values() for v in r[1:]))
    high = math.ceil(max(v for r in regions.values() for v in r[1:]))
    norm = Normalize(low, high)
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 3.28))
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.31, top=0.91, wspace=0.09)
    for i, label in enumerate(("ARERA (per meter)", "Simulation (per household)"), 1):
        plot.map_panel(
            axes[i - 1],
            geo,
            {r: v[i] for r, v in regions.items()},
            plot.SEQUENTIAL,
            norm,
            label,
        )
    plot.colorbar(
        fig,
        (0.25, 0.218, 0.50, 0.034),
        plot.SEQUENTIAL,
        norm,
        "Average daily electricity use in summer (kWh/day)",
        range(low, high + 1),
    )
    fig.legend(
        [Patch(facecolor="white", edgecolor="0.25", hatch="////", linewidth=0.50)],
        ["No matched ARERA provinces"],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        fontsize=9.5,
    )
    plot.save(fig, "electricity_regions", output)
