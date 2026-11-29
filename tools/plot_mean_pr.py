"""单独绘制汇总精确率—召回率曲线；所有参数直接写在下方。

micro合并六系统配置；macro对可评价系统等权平均。正例均为假通过。
AP为平均精确率，不用线性连接PR点的梯形面积冒充AP。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

# ==================== 所有绘图参数均在这里设置 ====================
ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / 'experimental_results/paper_assets/single-current-20261129/roc_input.csv'
OUTPUT_DIR = ROOT / 'experimental_results/mean_curves/20261129'
AVERAGING = 'micro'                         # 'micro'或'macro'
SYSTEMS = ('bank', 'elevator', 'email', 'examdb', 'gpl', 'zipme')
METHODS = ('CLAP', 'PULP', 'JBI-FPPD')       # PULP为等量代理负例版本
FIGURE_SIZE = (3.5, 3.25)                   # 英寸；与ROC脚本完全相同
DPI = 400
FONT_SIZE = 9
LEGEND_SIZE = 8
GRID_POINTS = 2001
COLORS = {'CLAP': '#0072B2', 'PULP': '#D55E00', 'JBI-FPPD': '#009E73'}
LINE_STYLES = {'CLAP': '--', 'PULP': '-.', 'JBI-FPPD': '-'}
# ===============================================================


def load_common_scores(path):
    data = pd.read_csv(path, low_memory=False)
    data = data[data.system.isin(SYSTEMS) & data.method.isin(METHODS)].copy()
    keys = ['system', 'version', 'configuration']
    if set(data.system) != set(SYSTEMS): raise ValueError('输入缺少指定系统')
    if data.duplicated(keys + ['method']).any(): raise ValueError('同一方法的配置重复')
    if not data.groupby(keys).method.nunique().eq(len(METHODS)).all(): raise ValueError('方法间配置不齐全')
    if not data.groupby(keys).label.nunique().eq(1).all(): raise ValueError('同一配置标签不一致')
    if not data.label.isin([0, 1]).all(): raise ValueError('标签须为0或1，其中1表示假通过')
    data['score'] = pd.to_numeric(data.score, errors='raise')
    keep = data.assign(finite=np.isfinite(data.score)).groupby(keys).finite.all()
    accepted = set(keep[keep].index)
    common = data[[tuple(k) in accepted for k in data[keys].to_numpy()]].copy()
    diagnostics = []
    for system in SYSTEMS:
        original = data[(data.system == system) & (data.method == METHODS[0])]
        chosen = common[(common.system == system) & (common.method == METHODS[0])]
        diagnostics.append(dict(system=system, candidates=len(original), common_scored=len(chosen),
            excluded_missing_scores=len(original) - len(chosen), original_positives=int(original.label.sum()),
            excluded_positives=int(original.label.sum() - chosen.label.sum()), positives=int(chosen.label.sum())))
    return common, diagnostics


def step_precision(precision, recall, grid):
    # 将召回率反转成递增顺序；重复召回率保留右侧区间所需的首个精确率。
    r, p = recall[::-1], precision[::-1]
    indices = np.searchsorted(r, grid, side='left')
    return p[np.minimum(indices, len(p) - 1)]


def compute_curves(data, mode):
    if mode not in ('micro', 'macro'): raise ValueError('AVERAGING只能是micro或macro')
    grid = np.linspace(0, 1, GRID_POINTS)
    results, summaries = {}, []
    for method in METHODS:
        chosen = data[data.method == method]
        if mode == 'micro':
            if chosen.label.nunique() != 2: raise ValueError('合并后仍不足两个类别')
            p, r, _ = precision_recall_curve(chosen.label, chosen.score, pos_label=1)
            x, y = r[::-1], p[::-1]
            area = float(average_precision_score(chosen.label, chosen.score))
            systems = [s for s in SYSTEMS if chosen.system.eq(s).any()]
            n, folds, baseline = len(chosen), None, float(chosen.label.mean())
        else:
            if 'fold' not in chosen: raise ValueError('宏平均需要版本折fold列')
            curves, areas, prevalences, systems, n, folds = [], [], [], [], 0, 0
            for system in SYSTEMS:
                local_curves, local_areas, local_prevalences = [], [], []
                for _, part in chosen[chosen.system == system].groupby('fold'):
                    # 与ROC使用完全相同的可评价折范围。
                    if part.label.nunique() != 2: continue
                    p, r, _ = precision_recall_curve(part.label, part.score, pos_label=1)
                    local_curves.append(step_precision(p, r, grid))
                    local_areas.append(average_precision_score(part.label, part.score))
                    local_prevalences.append(float(part.label.mean()))
                    n += len(part); folds += 1
                if local_curves:
                    systems.append(system); curves.append(np.mean(local_curves, axis=0))
                    areas.append(float(np.mean(local_areas))); prevalences.append(float(np.mean(local_prevalences)))
            if not curves: raise ValueError('没有可评价系统')
            x, y, area, baseline = grid, np.mean(curves, axis=0), float(np.mean(areas)), float(np.mean(prevalences))
        results[method] = (x, y, area)
        summaries.append(dict(method=method, averaging=mode, systems=systems, system_count=len(systems),
            evaluated_configurations=n, evaluated_folds=folds, average_precision=area, prevalence_baseline=baseline))
    if len({tuple(r['systems']) for r in summaries}) != 1: raise ValueError('方法间系统范围不一致')
    return results, summaries


def main():
    data, diagnostics = load_common_scores(INPUT_CSV)
    results, summaries = compute_curves(data, AVERAGING)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': FONT_SIZE, 'axes.labelsize': FONT_SIZE, 'axes.titlesize': FONT_SIZE,
        'legend.fontsize': LEGEND_SIZE, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.linewidth': .7})
    fig = plt.figure(figsize=FIGURE_SIZE)
    ax = fig.add_axes([.18, .18, .77, .74])
    points = []
    for method in METHODS:
        x, y, area = results[method]
        ax.step(x, y, where='pre', color=COLORS[method], linestyle=LINE_STYLES[method], linewidth=1.6,
                label=f'{method} (AP={area:.4f})')
        points.extend(dict(method=method, recall=float(a), precision=float(b)) for a, b in zip(x, y))
    baseline = summaries[0]['prevalence_baseline']
    ax.axhline(baseline, linestyle=':', color='#999999', linewidth=.8, label=f'Prevalence ({baseline:.3f})', zorder=0)
    title = f'{AVERAGING.capitalize()}-average ({summaries[0]["system_count"]} systems)'
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Recall', ylabel='Precision', title=title)
    ax.set_xticks(np.linspace(0, 1, 6)); ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(color='#E7E7E7', linewidth=.4); ax.set_axisbelow(True)
    ax.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='none', framealpha=.94)
    stem = f'pr_{AVERAGING}'
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(OUTPUT_DIR / f'{stem}.{suffix}', dpi=DPI, bbox_inches=None, facecolor='white')
    plt.close(fig)
    pd.DataFrame(points).to_csv(OUTPUT_DIR / f'{stem}_points.csv', index=False, encoding='utf-8-sig')
    metadata = dict(positive_class='false-passing', input=str(INPUT_CSV), figure_inches=FIGURE_SIZE, dpi=DPI,
        diagnostics=diagnostics, results=summaries,
        note='AP is average precision, not trapezoidal PR area. Micro pools configurations, not equal system weights. Scores are archived and not cross-model calibrated. Macro excludes non-evaluable folds/systems. No missing score is filled.')
    (OUTPUT_DIR / f'{stem}_summary.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__': main()
