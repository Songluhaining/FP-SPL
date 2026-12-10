# -*- coding: utf-8 -*-
"""
单独绘制汇总ROC曲线。修改下方参数后直接运行，不使用命令行解析。

micro：合并六系统共同有分数的配置，按配置加权；不是系统等权平均。
macro：先在系统内对可评价版本折等权平均，再对可评价系统等权平均。
当前ExamDB不能形成共同可评价折，因此macro实际包含5个系统。
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import roc_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "outputs/paper/single_curve_input.csv"
OUTPUT_DIR = ROOT / "outputs/figures/single"

AVERAGING = "micro"  # 'micro'或'macro'
SYSTEMS = ("bank", "elevator", "email", "examdb", "gpl", "zipme")
METHODS = ("CLAP", "PULP", "JBI-FPPD")  # PULP为等量代理负例版本


FIGURE_SIZE = (3.5, 3.25)  # 英寸；PR与ROC完全相同
AXES_POSITION = [0.18, 0.25, 0.79, 0.67]
LEGEND_POSITION = (0.5, 0.02)
DPI = 600


FONT_SIZE = 10
TITLE_SIZE = 12
LABEL_SIZE = 12
TICK_SIZE = 10
LEGEND_SIZE = 9

GRID_POINTS = 2001


PALETTE_ID = 2

PALETTES = {
    1: {"CLAP": "#D55E00", "PULP": "#AA3377", "JBI-FPPD": "#0072B2"},
    2: {"CLAP": "#7FC0FA", "PULP": "#607080", "JBI-FPPD": "#FA2E23"},
    3: {"CLAP": "#E64B35", "PULP": "#00A087", "JBI-FPPD": "#3C5488"},
    4: {"CLAP": "#E66101", "PULP": "#7B3294", "JBI-FPPD": "#0571B0"},
    5: {"CLAP": "#CC3311", "PULP": "#009988", "JBI-FPPD": "#2255CC"},
}

COLORS = PALETTES[PALETTE_ID]


LINE_STYLES = {"CLAP": (0, (4.5, 2.5)), "PULP": (0, (5, 2, 1.2, 2)), "JBI-FPPD": "-"}

LINE_WIDTHS = {"CLAP": 1.25, "PULP": 1.25, "JBI-FPPD": 1.5}

BASELINE_COLOR = "#909090"
SHOW_BASELINE = True
SHOW_GRID = False


SHOW_FILL = True
FILL_METHODS = METHODS
FILL_ALPHA = 0.15


USE_INDIVIDUAL_ALPHA = False

FILL_ALPHAS = {"CLAP": 0.15, "PULP": 0.15, "JBI-FPPD": 0.15}


def load_common_scores(path):
    data = pd.read_csv(path, low_memory=False)
    data = data[data.system.isin(SYSTEMS) & data.method.isin(METHODS)].copy()

    keys = ["system", "version", "configuration"]

    if set(data.system) != set(SYSTEMS):
        raise ValueError("输入缺少指定系统")

    if data.duplicated(keys + ["method"]).any():
        raise ValueError("同一方法的配置重复")

    if not data.groupby(keys).method.nunique().eq(len(METHODS)).all():
        raise ValueError("方法间配置不齐全")

    if not data.groupby(keys).label.nunique().eq(1).all():
        raise ValueError("同一配置标签不一致")

    if not data.label.isin([0, 1]).all():
        raise ValueError("标签须为0或1，其中1表示假通过")

    data["score"] = pd.to_numeric(data.score, errors="raise")

    keep = data.assign(finite=np.isfinite(data.score)).groupby(keys).finite.all()

    accepted = set(keep[keep].index)

    common = data[[tuple(k) in accepted for k in data[keys].to_numpy()]].copy()

    diagnostics = []

    for system in SYSTEMS:
        original = data[(data.system == system) & (data.method == METHODS[0])]

        chosen = common[(common.system == system) & (common.method == METHODS[0])]

        diagnostics.append(
            dict(
                system=system,
                candidates=len(original),
                common_scored=len(chosen),
                excluded_missing_scores=len(original) - len(chosen),
                original_positives=int(original.label.sum()),
                excluded_positives=int(original.label.sum() - chosen.label.sum()),
                positives=int(chosen.label.sum()),
            )
        )

    return common, diagnostics


def compute_curves(data, mode):
    if mode not in ("micro", "macro"):
        raise ValueError("AVERAGING只能是micro或macro")

    grid = np.linspace(0, 1, GRID_POINTS)

    results, summaries = {}, []

    for method in METHODS:
        chosen = data[data.method == method]

        if mode == "micro":
            if chosen.label.nunique() != 2:
                raise ValueError("合并后仍不足两个类别")

            x, y, _ = roc_curve(chosen.label, chosen.score, pos_label=1, drop_intermediate=False)

            area = float(roc_auc_score(chosen.label, chosen.score))

            systems = [s for s in SYSTEMS if chosen.system.eq(s).any()]

            n, folds = len(chosen), None

        else:
            if "fold" not in chosen.columns:
                raise ValueError("宏平均需要版本折fold列")

            curves, areas, systems, n, folds = [], [], [], 0, 0

            for system in SYSTEMS:
                local_curves, local_areas = [], []

                for _, part in chosen[chosen.system == system].groupby("fold"):
                    if part.label.nunique() != 2:
                        continue

                    a, b, _ = roc_curve(
                        part.label, part.score, pos_label=1, drop_intermediate=False
                    )

                    local_curves.append(np.interp(grid, a, b))

                    local_areas.append(roc_auc_score(part.label, part.score))

                    n += len(part)
                    folds += 1

                if local_curves:
                    systems.append(system)

                    curves.append(np.mean(local_curves, axis=0))

                    areas.append(float(np.mean(local_areas)))

            if not curves:
                raise ValueError("没有可评价系统")

            x = grid
            y = np.mean(curves, axis=0)
            area = float(np.mean(areas))

        results[method] = (x, y, area)

        summaries.append(
            dict(
                method=method,
                averaging=mode,
                systems=systems,
                system_count=len(systems),
                evaluated_configurations=n,
                evaluated_folds=folds,
                roc_auc=area,
            )
        )

    if len({tuple(r["systems"]) for r in summaries}) != 1:
        raise ValueError("方法间系统范围不一致")

    return results, summaries


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "font.weight": "normal",
            "axes.labelsize": LABEL_SIZE,
            "axes.titlesize": TITLE_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#222222",
            "axes.labelcolor": "#000000",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.labelpad": 4,
            "axes.titlepad": 5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.major.pad": 3.5,
            "ytick.major.pad": 3.5,
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "lines.solid_joinstyle": "round",
            "lines.dash_joinstyle": "round",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": "#000000",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": None,
        }
    )


def main():
    data, diagnostics = load_common_scores(INPUT_CSV)
    results, summaries = compute_curves(data, AVERAGING)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    set_plot_style()

    fig = plt.figure(figsize=FIGURE_SIZE)
    ax = fig.add_axes(AXES_POSITION)

    points = []

    if SHOW_FILL:
        fill_order = sorted(FILL_METHODS, key=lambda method: results[method][2], reverse=True)

        for method in fill_order:
            x, y, _ = results[method]

            alpha = FILL_ALPHAS[method] if USE_INDIVIDUAL_ALPHA else FILL_ALPHA

            ax.fill_between(
                x,
                0,
                y,
                color=COLORS[method],
                alpha=alpha,
                linewidth=0,
                edgecolor="none",
                label="_nolegend_",
                zorder=1,
            )

    if SHOW_BASELINE:
        ax.plot(
            [0, 1],
            [0, 1],
            color=BASELINE_COLOR,
            linestyle=(0, (6, 3)),
            linewidth=0.9,
            alpha=0.85,
            dash_capstyle="round",
            label="_nolegend_",
            zorder=2,
        )

    for method in METHODS:
        x, y, area = results[method]

        ax.plot(
            x,
            y,
            color=COLORS[method],
            linestyle=LINE_STYLES[method],
            linewidth=LINE_WIDTHS[method],
            alpha=1.0,
            label=method,
            zorder=4 if method == "JBI-FPPD" else 3,
        )

        points.extend(dict(method=method, fpr=float(a), tpr=float(b)) for a, b in zip(x, y))

    title = "Overall ROC Curves"

    ax.set(
        xlim=(0, 1.015),
        ylim=(0, 1.02),
        xlabel="False positive rate",
        ylabel="True positive rate",
        title=title,
    )

    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")

    ax.set_xlabel("False positive rate", fontsize=LABEL_SIZE, fontweight="bold")

    ax.set_ylabel("True positive rate", fontsize=LABEL_SIZE, fontweight="bold")

    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))

    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    ax.set_axisbelow(True)

    if SHOW_GRID:
        ax.grid(
            True, axis="both", linestyle=(0, (2, 3)), color="#D5D9DE", linewidth=0.45, alpha=0.65
        )

    else:
        ax.grid(False)

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=LEGEND_POSITION,
        ncol=3,
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=2.8,
        handletextpad=0.5,
        columnspacing=1.4,
        borderaxespad=0.0,
    )

    stem = f"roc_{AVERAGING}"

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            OUTPUT_DIR / f"{stem}.{suffix}",
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0,
            facecolor="white",
            transparent=False,
        )

    plt.close(fig)

    pd.DataFrame(points).to_csv(
        OUTPUT_DIR / f"{stem}_points.csv", index=False, encoding="utf-8-sig"
    )

    metadata = dict(
        positive_class="false-passing",
        input=str(INPUT_CSV),
        figure_inches=FIGURE_SIZE,
        dpi=DPI,
        diagnostics=diagnostics,
        results=summaries,
        note="Micro pools configurations, not equal system weights. Scores are archived and not cross-model calibrated. Macro excludes non-evaluable folds/systems and averages systems equally. No missing score is filled.",
    )

    (OUTPUT_DIR / f"{stem}_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
