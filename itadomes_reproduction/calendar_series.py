import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .figures import save


def frame(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(axis="both", direction="out", width=0.65, length=3)


def annual(d, output):
    years = list(range(2013, 2023))
    reference = dict(zip(d["benchmark_years"], d["benchmark_targets"], strict=True))
    series = {
        (year, wave): values
        for year, wave, *values in d["annual"]["Full"]["Provincial ERA5"]
    }
    anchor = d["selection"]["report"]["anchor_year"]
    assert anchor == 2021
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.9), sharex=True)
    panels = [
        (0, "Electricity", (2500, 9500)),
        (1, "Natural gas", (10000, 24000)),
        (3, "Biomass", (3500, 10000)),
    ]
    for i, (ax, (carrier, name, limits)) in enumerate(zip(axes, panels, strict=True)):
        ax.axvline(anchor, color="#888888", linewidth=0.7, linestyle=":", zorder=0)
        values = [reference[y][carrier] for y in years]
        assert all(v is not None and limits[0] <= v <= limits[1] for v in values)
        ax.plot(
            years,
            values,
            "ko-",
            markersize=3.0,
            linewidth=1.0,
            label="Reference series",
        )
        for wave, pattern, grey in [(2013, "--", "#353535"), (2021, "-.", "#585858")]:
            values = [series[y, wave][carrier] for y in years]
            assert all(limits[0] <= v <= limits[1] for v in values)
            ax.plot(
                years,
                values,
                color=grey,
                linestyle=pattern,
                linewidth=1.15,
                label=f"{wave} ISTAT stock",
            )
        ax.set_title(f"({chr(97 + i)}) {name}", loc="left", pad=5)
        ax.set_ylim(limits)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlim(2012.8, 2022.2)
        frame(ax)
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.22),
        ncols=3,
        frameon=False,
        fontsize=9.3,
    )
    axes[-1].set_xticks(years)
    axes[-1].set_xlabel("Calendar year")
    fig.supylabel("Annual final energy (ktoe)", x=0.025, fontsize=10)
    fig.subplots_adjust(left=0.145, right=0.98, bottom=0.095, top=0.88, hspace=0.48)
    save(fig, "annual_2013_2022", output)
