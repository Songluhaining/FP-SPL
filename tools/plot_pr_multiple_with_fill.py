# -*- coding: utf-8 -*-
"""
单独绘制多缺陷案例的汇总曲线；全部参数直接在代码中设置。

micro：合并三种方法共同有连续分数的配置，不是系统等权平均。
macro：先合并每个系统的两缺陷和三缺陷配置，再对可评价系统等权平均。
ExamDB的CLAP连续分数缺失，且无假通过正例；不填造分数或曲线。
"""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from sklearn.metrics import precision_recall_curve, average_precision_score


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "outputs/paper/multiple_curve_input.csv"
OUTPUT_DIR = ROOT / "outputs/figures/multiple"

AVERAGING = "micro"  # 'micro'或'macro'
SYSTEMS = ("bank", "elevator", "email", "examdb", "gpl", "zipme")
METHODS = ("CLAP", "PULP", "JBI-FPPD")  # PULP为等量代理负例版本

FIGURE_SIZE = (3.5, 3.25)  # 英寸；PR与ROC完全相同
DPI = 600
AXES_POSITION = [0.18, 0.25, 0.79, 0.67]
LEGEND_POSITION = (0.5, 0.02)
GRID_POINTS = 2001

COLORS = {"CLAP": "#7FC0FA", "PULP": "#607080", "JBI-FPPD": "#FA2E23"}
LINE_STYLES = {"CLAP": (0, (4.5, 2.5)), "PULP": (0, (5, 2, 1.2, 2)), "JBI-FPPD": "-"}
LINE_WIDTHS = {"CLAP": 1.25, "PULP": 1.25, "JBI-FPPD": 1.5}
BASELINE_COLOR = "#909090"
SHOW_GRID = False


SHOW_FILL = True
FILL_METHODS = METHODS
FILL_ALPHA = 0.15
USE_INDIVIDUAL_ALPHA = False
FILL_ALPHAS = {"CLAP": 0.15, "PULP": 0.15, "JBI-FPPD": 0.15}


Y_LIM = (0.22, 1.02)


def load_common_scores(path):
    data = pd.read_csv(path, low_memory=False, float_precision="round_trip")
    data = data[data.system.isin(SYSTEMS) & data.method.isin(METHODS)].copy()

    keys = ["system", "stratum", "version", "configuration"]
    if set(data.stratum) != {2, 3}:
        raise ValueError("仅接受同时包含两缺陷和三缺陷的结果")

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


def step_precision(precision, recall, grid):
    r, p = recall[::-1], precision[::-1]
    indices = np.searchsorted(r, grid, side="left")
    return p[np.minimum(indices, len(p) - 1)]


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

            p, r, _ = precision_recall_curve(chosen.label, chosen.score, pos_label=1)
            x, y = r[::-1], p[::-1]
            area = float(average_precision_score(chosen.label, chosen.score))
            systems = [s for s in SYSTEMS if chosen.system.eq(s).any()]
            n, folds, baseline = len(chosen), None, float(chosen.label.mean())

        else:
            curves, areas, prevalences, systems, n = [], [], [], [], 0
            folds = None  # 不按版本折再平均；每个系统先合并两、三缺陷配置。
            for system in SYSTEMS:
                part = chosen[chosen.system == system]
                if part.label.nunique() != 2:
                    continue
                p, r, _ = precision_recall_curve(part.label, part.score, pos_label=1)
                curves.append(step_precision(p, r, grid))
                areas.append(float(average_precision_score(part.label, part.score)))
                prevalences.append(float(part.label.mean()))
                systems.append(system)
                n += len(part)
            if not curves:
                raise ValueError("没有可评价系统")
            x, y = grid, np.mean(curves, axis=0)
            area = float(np.mean(areas))
            baseline = float(np.mean(prevalences))

        results[method] = (x, y, area)
        summaries.append(
            dict(
                method=method,
                averaging=mode,
                systems=systems,
                system_count=len(systems),
                evaluated_configurations=n,
                evaluated_folds=folds,
                average_precision=area,
                prevalence_baseline=baseline,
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
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#222222",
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
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "lines.solid_joinstyle": "round",
            "lines.dash_joinstyle": "round",
            "savefig.bbox": None,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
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

    for method in METHODS:
        x, y, area = results[method]
        ax.plot(
            x,
            y,
            color=COLORS[method],
            linestyle=LINE_STYLES[method],
            linewidth=LINE_WIDTHS[method],
            label=method,
            zorder=4 if method == "JBI-FPPD" else 3,
        )
        points.extend(
            dict(method=method, recall=float(a), precision=float(b)) for a, b in zip(x, y)
        )

    baseline = summaries[0]["prevalence_baseline"]
    ax.axhline(
        baseline,
        color=BASELINE_COLOR,
        linestyle=(0, (6, 3)),
        linewidth=0.9,
        alpha=0.85,
        dash_capstyle="round",
        label="_nolegend_",
        zorder=2,
    )

    title = "Multiple-Fault PR Curves"

    ax.set(xlim=(0, 1.015), ylim=Y_LIM, xlabel="Recall", ylabel="Precision", title=title)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")

    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.arange(0.2, 1.01, 0.2))
    ax.set_ylim(Y_LIM)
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
        handlelength=2.8,
        handletextpad=0.5,
        columnspacing=1.4,
        borderaxespad=0.0,
    )

    stem = f"pr_multiple_{AVERAGING}"
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(
            OUTPUT_DIR / f"{stem}.{suffix}",
            dpi=DPI,
            bbox_inches=None,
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
        input_sha256=hashlib.sha256(INPUT_CSV.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        strata=[2, 3],
        pulp_setting="equal-sized proxy-negative sampling",
        figure_inches=FIGURE_SIZE,
        dpi=DPI,
        diagnostics=diagnostics,
        results=summaries,
        note="AP is average precision, not trapezoidal PR area. Micro pools commonly scored configurations. Macro pools two/three-fault configurations within each system, then equally averages evaluable systems. Scores are archived, not recalibrated; missing scores are not filled. Shading is visual only.",
    )

    (OUTPUT_DIR / f"{stem}_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
