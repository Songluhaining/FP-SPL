# -*- coding: utf-8 -*-
"""分别绘制三个参数的敏感性折线图；所有数据及绘图参数均可直接修改。"""
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.transforms import Bbox


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/figures/parameters"
FIGURE_SIZE = (4.2, 3.2)
DPI = 600
Y_LIM = (88, 96)
Y_TICK_STEP = 2
LINE_WIDTH = 2.5
MARKER_SIZE = 7.5
MARKER_EDGE_WIDTH = 1.0
SHOW_GRID = True


DATA = {
    "prior_strength": {
        "xlabel": "Prior strength",
        "x": [],
        "f1": [],
        "color": "#0072B2",
        "marker": "o",
        "categorical": False,
    },
    "decision_threshold": {
        "xlabel": "Decision threshold",
        "x": [],
        "f1": [],
        "color": "#FA2E23",
        "marker": "s",
        "categorical": False,
    },
    "number_of_particles": {
        "xlabel": "Number of particles",
        "x": [],
        "f1": [],
        "color": "#009E73",
        "marker": "D",
        "categorical": True,
    },
}

import pandas as pd

INPUT_CSV = Path(__file__).resolve().parents[1] / "outputs/paper/parameter_curves.csv"
_parameter_frame = pd.read_csv(INPUT_CSV)
_parameter_frame = _parameter_frame[
    (_parameter_frame.scope == "all") & (_parameter_frame.system == "Total")
]
for _key, _parameter in {
    "prior_strength": "sparsity",
    "decision_threshold": "threshold",
    "number_of_particles": "particles",
}.items():
    if _key not in DATA:
        continue
    _part = _parameter_frame[_parameter_frame.parameter == _parameter]
    _curve = _part.groupby("value").f1.mean().sort_index()
    DATA[_key]["x"] = [int(v) if _parameter == "particles" else v for v in _curve.index]
    DATA[_key]["f1"] = _curve.tolist()


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.labelweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 12,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "axes.labelpad": 5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": DPI,
    }
)


def plot_one_parameter(name, config):
    values = np.asarray(config["x"], dtype=float)
    y = np.asarray(config["f1"], dtype=float) * 100
    if len(values) != len(y):
        raise ValueError(f"{name}: 参数取值与F1数量不一致")
    if not np.all((y >= Y_LIM[0]) & (y <= Y_LIM[1])):
        raise ValueError(f"{name}: 请扩大Y_LIM以显示全部数据")

    x = np.arange(len(values)) if config["categorical"] else values
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.20, top=0.97)

    ax.plot(
        x,
        y,
        color=config["color"],
        linestyle="-",
        linewidth=LINE_WIDTH,
        marker=config["marker"],
        markersize=MARKER_SIZE,
        markerfacecolor=config["color"],
        markeredgecolor="white",
        markeredgewidth=MARKER_EDGE_WIDTH,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3,
    )

    ax.set_xlabel(config["xlabel"])
    ax.set_ylabel("Average F1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in values])
    ax.margins(x=0.06)
    ax.set_ylim(*Y_LIM)
    ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_STEP))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))

    ax.set_axisbelow(True)
    if SHOW_GRID:
        ax.grid(axis="y", linestyle=(0, (4, 3)), linewidth=0.65, color="#D0D4D8", alpha=0.85)

    return fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figures = {name: plot_one_parameter(name, config) for name, config in DATA.items()}

    bounds = []
    for fig in figures.values():
        fig.canvas.draw()
        bounds.append(fig.get_tightbbox(fig.canvas.get_renderer()))
    common_bbox = Bbox.union(bounds)

    for name, fig in figures.items():
        for suffix in ("pdf", "png", "svg"):
            fig.savefig(
                OUTPUT_DIR / f"{name}.{suffix}",
                dpi=DPI,
                bbox_inches=common_bbox,
                pad_inches=0,
                facecolor="white",
                transparent=False,
            )
        plt.close(fig)


if __name__ == "__main__":
    main()
