# -*- coding: utf-8 -*-
"""绘制 PBL@x (x=1,...,10) 方法比较折线图。"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/figures/pbl"

SYSTEM_NAME = "ZipMe"
FIGURE_SIZE = (5.6, 3.4)
DPI = 600
SHOW_GRID = True

X = np.arange(1, 11)

Y_LIM = (0, 100)
Y_TICK_STEP = 20


import pandas as pd

INPUT_CSV = Path(__file__).resolve().parents[1] / "outputs/paper/group_localization_metrics.csv"
SYSTEM_IDS = dict(
    BankAccountTP="bank",
    Elevator="elevator",
    Email="email",
    ExamDB="examdb",
    GPL="gpl",
    ZipMe="zipme",
)
_frame = pd.read_csv(INPUT_CSV)
_frame = _frame[(_frame.scenario == "multiple") & (_frame.system == SYSTEM_IDS[SYSTEM_NAME])]
DATA = {r.method: [getattr(r, f"pbl{k}_pct") for k in range(1, 11)] for r in _frame.itertuples()}


COLORS = {
    "JBI-FPPD": "#FA2E23",
    "Barinel": "#E97900",
    "Dstar": "#00A9D1",
    "Ochiai": "#8B4BA8",
    "Op2": "#E5B400",
    "Tarantula": "#25245B",
}


LINE_STYLES = {
    "JBI-FPPD": "-",
    "Barinel": "-",
    "Dstar": (0, (5, 2)),
    "Ochiai": (0, (3, 2, 1, 2)),
    "Op2": (0, (2, 2)),
    "Tarantula": (0, (4, 3)),
}


MARKERS = {
    "JBI-FPPD": "D",
    "Barinel": "s",
    "Dstar": "o",
    "Ochiai": "^",
    "Op2": "v",
    "Tarantula": "<",
}


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 16,
        "axes.titlesize": 18,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 10.5,
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "axes.linewidth": 1.2,
        "axes.edgecolor": "#222222",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "axes.labelpad": 5,
        "axes.titlepad": 4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": DPI,
    }
)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.20, top=0.90)

    handles = {}

    draw_order = ["Barinel", "Tarantula", "Op2", "Ochiai", "Dstar", "JBI-FPPD"]

    for method in draw_order:
        color = COLORS[method]

        markevery = {
            "Barinel": slice(0, None, 2),
            "Tarantula": slice(1, None, 2),
            "Dstar": slice(0, None, 2),
            "Ochiai": slice(1, None, 2),
        }.get(method, 1)

        width = {
            "JBI-FPPD": 2.8,
            "Barinel": 2.4,
            "Tarantula": 2.4,
            "Dstar": 2.5,
            "Ochiai": 2.5,
            "Op2": 2.5,
        }[method]

        msize = {
            "JBI-FPPD": 9.5,
            "Barinel": 8.8,
            "Tarantula": 8.8,
            "Dstar": 8.8,
            "Ochiai": 8.8,
            "Op2": 8.8,
        }[method]

        (line,) = ax.plot(
            X,
            DATA[method],
            color=color,
            linestyle=LINE_STYLES[method],
            linewidth=width,
            marker=MARKERS[method],
            markersize=msize,
            markerfacecolor=color,
            markeredgecolor=color,
            markeredgewidth=1.2,
            markevery=markevery,
            solid_capstyle="round",
            dash_capstyle="round",
            label=method,
            zorder=6 if method == "JBI-FPPD" else 4,
        )

        handles[method] = line

    ax.set_title(SYSTEM_NAME)
    ax.set_xlabel("The number of examined statement groups")
    ax.set_ylabel("PBL")

    ax.set_xlim(1, 10)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_xticks(np.arange(1, 11), minor=True)

    ax.set_ylim(*Y_LIM)
    ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_STEP))
    ax.yaxis.set_minor_locator(MultipleLocator(Y_TICK_STEP / 2))

    ax.set_axisbelow(True)
    if SHOW_GRID:
        ax.grid(
            axis="x",
            which="minor",
            linestyle=(0, (4, 4)),
            linewidth=0.8,
            color="#666666",
            alpha=0.9,
        )
    else:
        ax.grid(False)

    legend_order = ["Barinel", "Dstar", "Ochiai", "Op2", "Tarantula", "JBI-FPPD"]
    ax.legend(
        [handles[m] for m in legend_order],
        legend_order,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.00),
        ncol=1,
        frameon=False,
        handlelength=2.8,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.0,
    )

    safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in SYSTEM_NAME)
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            OUTPUT_DIR / f"pbl_{safe_name}.{suffix}",
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0,
            facecolor="white",
            transparent=False,
        )

    plt.close(fig)


if __name__ == "__main__":
    main()
