"""Draw the figures of the README from the results, for light and dark pages.

Usage: python scripts/make_figures.py   (after scripts/evaluate.py)
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safebattery import controllers  # noqa: E402
from safebattery.battery import Battery  # noqa: E402
from safebattery.data import load_homes, load_tariffs  # noqa: E402
from safebattery.home import simulate  # noqa: E402
from safebattery.policy import Policy  # noqa: E402
from safebattery.safety import DATASHEET_ONLY, Margins, SafetyFilter  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#666666", grid="#e4e4e4", band="#eef3f9",
                  blue="#257de0", orange="#f47230", other="#b9bec6"),
    "dark": dict(surface="#0d1117", ink="#efefef", muted="#9c9c9c", grid="#2b3037", band="#17202b",
                 blue="#338ced", orange="#e76624", other="#59606b"),
}
SYMBOL = {"USD": "$", "EUR": "€"}


def read(name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def frame(ax, t, grid=True):
    ax.set_facecolor(t["surface"])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=t["muted"], labelsize=10)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis="y", color=t["grid"], linewidth=1)
    else:                    # bars with a number on each one need no axis
        ax.set_xticks([])


def bar(ax, y, value, color, height=0.42):
    """Horizontal bar: square at the start, rounded at the end."""
    low, high = ax.get_xlim()
    box = ax.get_window_extent()
    radius_x = 4 * ax.figure.dpi / 72 / box.width * (high - low)
    radius_y = 4 * ax.figure.dpi / 72 / box.height * abs(np.diff(ax.get_ylim())[0])
    ax.barh(y, max(value - radius_x, 0), height=height, color=color, linewidth=0)
    ax.add_patch(FancyBboxPatch(
        (value - 2 * radius_x, y - height / 2), 2 * radius_x, height, linewidth=0, facecolor=color,
        boxstyle=f"round,pad=0,rounding_size={radius_x}", mutation_aspect=radius_y / radius_x))


def savings(t):
    rows = read("savings.csv")
    tariffs = list(dict.fromkeys(r["tariff"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.75, bottom=0.03, wspace=0.09)
    for ax, tariff in zip(axes, tariffs):
        group = [r for r in rows if r["tariff"] == tariff]
        best, bars = float(group[-1]["saving_per_year"]), group[:-1]
        sign = SYMBOL[group[0]["currency"]]
        frame(ax, t, grid=False)
        ax.set_xlim(0, best * 1.17)
        ax.set_ylim(len(bars) - 0.45, -0.75)
        for i, r in enumerate(bars):
            value = float(r["saving_per_year"])
            bar(ax, i, value, t["blue"] if r["controller"] == "Neural network" else t["other"])
            ax.text(value - best * 0.02, i, f"{sign}{value:.0f}", va="center", ha="right", fontsize=11,
                    color="#ffffff" if r["controller"] == "Neural network" else t["ink"], fontweight="bold")
        ax.axvline(best, ymax=0.93, color=t["muted"], linewidth=1.5, dashes=(5, 3))
        ax.text(best, -0.62, f"Best possible {sign}{best:.0f}", ha="center", va="center", fontsize=10, color=t["muted"])
        ax.set_yticks(range(len(bars)), [r["controller"] for r in bars], fontsize=11, color=t["ink"])
        ax.set_title(f"{tariff}", loc="left", fontsize=11, color=t["ink"], pad=8)
    fig.text(0.012, 0.93, "Money saved per home in one year, five homes that no training has seen",
             fontsize=13, fontweight="bold", color=t["ink"])
    return fig


def traces():
    """Six days in one home with the worst battery that the margins allow."""
    battery, margins = Battery(), Margins()
    aged = battery.aged(margins.capacity_fade, margins.efficiency_error)
    homes, tariff = load_homes().select((6,)), load_tariffs()[0]
    network = controllers.neural(homes, tariff, Policy.load().quantized())
    runs = {
        name: simulate(homes, tariff, network, protect, battery, aged, margins.soc_error, seed=7).soc[0] * 100
        for name, protect in (
            ("Datasheet limits", SafetyFilter(battery, DATASHEET_ONLY).apply),
            ("Safety filter", SafetyFilter(battery, margins).apply))
    }
    outside = np.maximum(runs["Datasheet limits"] - 90, 10 - runs["Datasheet limits"]).clip(0)
    days = 6
    score = [outside[d * 24:(d + days) * 24].sum() for d in range(365 - days)]
    start = int(np.argmax(score)) * 24
    return {name: soc[start:start + days * 24] for name, soc in runs.items()}


def safety(t, data):
    rows = read("safety.csv")
    names = list(dict.fromkeys(r["protection"] for r in rows))
    share = {n: 100 * np.mean([float(r["share_outside"]) for r in rows
                               if r["protection"] == n and r["controller"] == "Neural network"]) for n in names}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), width_ratios=(2.5, 1))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.75, bottom=0.12, wspace=0.42)
    frame(left, t)
    hours = np.arange(len(data["Safety filter"])) / 24
    left.axhspan(10, 90, color=t["band"], linewidth=0)
    for name, color in (("Datasheet limits", "orange"), ("Safety filter", "blue")):
        left.plot(hours, data[name], color=t[color], linewidth=2, label=name, solid_joinstyle="round")
    left.set_xlim(0, hours[-1])
    left.set_ylim(-2, 101)
    left.set_yticks([0, 10, 50, 90, 100], ["0%", "10%", "50%", "90%", "100%"])
    left.set_xticks(np.arange(6) + 0.5, [f"Day {i}" for i in range(1, 7)])
    left.grid(False)
    left.legend(handles=[*left.lines, Patch(color=t["band"], label="Safe range")], loc="lower left",
                bbox_to_anchor=(-0.012, 0.99), ncols=3, frameon=False, fontsize=10.5, labelcolor=t["ink"],
                handlelength=1.3, columnspacing=1.6)
    right.set_title("Hours outside the safe range", loc="left", fontsize=11, color=t["ink"], pad=8)
    frame(right, t, grid=False)
    top = max(share.values())
    right.set_xlim(0, top * 1.28)
    right.set_ylim(2.6, -0.6)
    for i, name in enumerate(names):
        if share[name] > 0:
            bar(right, i, share[name], t[{"Datasheet limits": "orange"}.get(name, "other")], 0.36)
        right.text(share[name] + top * 0.03, i, f"{share[name]:.0f}%" if share[name] else "0 hours", va="center",
                   fontsize=11, fontweight="bold", color=t["ink"])
    right.set_yticks(range(3), ["No protection", *names[1:]], fontsize=11, color=t["ink"])
    fig.text(0.012, 0.93, "Charge level of an aged battery with a wrong sensor, controlled by the neural network",
             fontsize=13, fontweight="bold", color=t["ink"])
    return fig


def two_days(t, data):
    price, net, power, soc = data
    hours = np.arange(len(price) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.4), sharex=True, height_ratios=(1, 1.5, 1.5))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.07, hspace=0.42)

    def steps(values):
        return np.append(values, values[-1])

    titles = ("Price, $ per kWh", "Power, kW", "Charge level")
    for ax, title in zip(axes, titles):
        frame(ax, t)
        ax.set_title(title, loc="left", fontsize=11, color=t["ink"], pad=6)
        ax.set_xlim(0, len(price))
    axes[0].step(hours, steps(price), where="post", color=t["muted"], linewidth=2)
    axes[0].set_ylim(0, 0.6)
    axes[1].axhline(0, color=t["muted"], linewidth=1)
    axes[1].step(hours, steps(net), where="post", color=t["other"], linewidth=2, label="Home after solar")
    axes[1].step(hours, steps(power), where="post", color=t["blue"], linewidth=2, label="Battery (above zero: charging)")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncols=2, frameon=False, fontsize=10.5,
                   labelcolor=t["ink"], handlelength=1.3, borderaxespad=0)
    axes[2].axhspan(10, 90, color=t["band"], linewidth=0)
    axes[2].plot(np.arange(len(soc)), soc * 100, color=t["blue"], linewidth=2)
    axes[2].set_ylim(0, 100)
    axes[2].set_yticks([10, 50, 90], ["10%", "50%", "90%"])
    axes[2].set_xticks(range(0, len(price), 6), [f"{h % 24:02d}:00" for h in range(0, len(price), 6)])
    fig.text(0.012, 0.955, "Two days in a test home: the network fills the battery before the expensive hours",
             fontsize=13, fontweight="bold", color=t["ink"])
    return fig


def day_data(first_day=145, days=2):
    homes, tariff = load_homes().select((9,)), load_tariffs()[0]
    run = simulate(homes, tariff, controllers.neural(homes, tariff, Policy.load().quantized()), SafetyFilter().apply)
    start = int(np.flatnonzero(homes.hour == 0)[first_day])
    cut = slice(start, start + 24 * days)
    soc = np.concatenate([[run.soc[0, start - 1]], run.soc[0, cut]])
    return tariff.price[cut], homes.net[0, cut], run.power[0, cut], soc


def main():
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "figure.dpi": 100})
    trace, day = traces(), day_data()
    for theme, t in THEMES.items():
        for name, figure in (("savings", savings(t)), ("safety", safety(t, trace)), ("two-days", two_days(t, day))):
            figure.savefig(ROOT / "figures" / f"{name}-{theme}.png", dpi=200, facecolor=t["surface"])
            plt.close(figure)
            print(f"figures/{name}-{theme}.png")


if __name__ == "__main__":
    main()
