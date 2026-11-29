"""绘制可投稿的矢量ROC图；只读真实连续分数，不用二值标签替代缺失分数。

示例：python tools/plot_roc_tosem.py --input PATH/roc_input.csv --output PATH/figures
默认对相同版本折逐折计算ROC，再对可评价折等权平均。不是总体微平均。
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, auc

ORDER = [('bank', 'BankAccountTP'), ('elevator', 'Elevator'), ('email', 'Email'),
         ('examdb', 'ExamDB'), ('gpl', 'GPL'), ('zipme', 'ZipMe')]
COLORS = {'CLAP': '#0072B2', 'PULP': '#D55E00', 'JBI-FPPD': '#009E73'}
STYLES = {'CLAP': '--', 'PULP': '-.', 'JBI-FPPD': '-'}


def curves(frame, methods, aggregation):
    keys = ['system', 'version', 'configuration']
    data = frame[frame.method.isin(methods)]
    if data.duplicated(keys + ['method']).any(): raise ValueError('同一方法的配置重复')
    counts = data.groupby(keys).method.nunique()
    if not counts.eq(len(methods)).all(): raise ValueError('方法间配置分母不一致')
    if data.groupby(keys).label.nunique().max() > 1: raise ValueError('方法间标签不一致')
    if not data.label.isin([0, 1]).all(): raise ValueError('需要0/1评价标签，1表示假通过')
    data = data.copy(); data['score'] = pd.to_numeric(data.score, errors='coerce')
    valid_keys = data.assign(valid=np.isfinite(data.score)).groupby(keys).valid.all()
    valid = set(valid_keys[valid_keys].index)
    common = data[[tuple(x) in valid for x in data[keys].to_numpy()]]
    result = {}; point_rows = []; summary = []
    grid = np.linspace(0., 1., 1001)
    for system, _ in ORDER + [('all', 'Total')]:
        raw = data if system == 'all' else data[data.system == system]
        part = common if system == 'all' else common[common.system == system]
        if aggregation == 'fold-mean' and 'fold' not in part: raise ValueError('逐折平均需要fold列')
        for method in methods:
            chosen = part[part.method == method]
            groups = list(chosen.groupby('fold')) if aggregation == 'fold-mean' else [('pooled', chosen)]
            usable = [(f, g) for f, g in groups if g.label.nunique() == 2]
            row = dict(system=system, method=method, aggregation=aggregation, candidates=len(raw) // len(methods),
                common_scored=len(chosen), excluded_missing_scores=(len(raw) // len(methods)) - len(chosen),
                common_positives=int(chosen.label.sum()), usable_folds=len(usable),
                curve_n=sum(len(g) for _, g in usable), curve_positives=sum(int(g.label.sum()) for _, g in usable))
            if not usable:
                row.update(status='single_class_or_no_scores', auc_mean=None, auc_sd=None, area_under_mean_curve=None)
                summary.append(row); continue
            ys, areas = [], []
            for fold, g in usable:
                fpr, tpr, _ = roc_curve(g.label, g.score, pos_label=1, drop_intermediate=False)
                ys.append(np.interp(grid, fpr, tpr)); areas.append(roc_auc_score(g.label, g.score))
                point_rows.extend(dict(system=system, method=method, fold=fold, fpr=float(x), tpr=float(y))
                                  for x, y in zip(fpr, tpr))
            mean = np.mean(ys, axis=0)
            result[(system, method)] = (grid, mean, float(np.mean(areas)))
            row.update(status='scored', auc_mean=float(np.mean(areas)), auc_sd=float(np.std(areas)),
                       area_under_mean_curve=float(auc(grid, mean)))
            summary.append(row)
    return result, pd.DataFrame(summary), pd.DataFrame(point_rows)


def plot(input_path, output, methods, aggregation):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    results, summary, points = curves(pd.read_csv(input_path), methods, aggregation)
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10, 'legend.fontsize': 7.5,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'axes.linewidth': .7, 'savefig.facecolor': 'white'})
    def draw(ax, system, title):
        ax.plot([0, 1], [0, 1], color='#999999', linestyle=':', linewidth=.8, zorder=0)
        available = False
        for method in methods:
            if (system, method) not in results: continue
            x, y, area = results[(system, method)]; available = True
            ax.plot(x, y, color=COLORS.get(method), linestyle=STYLES.get(method, '-'), linewidth=1.5,
                    label=f'{method} (AUC={area:.4f})')
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='False positive rate', ylabel='True positive rate', title=title)
        ax.set_aspect('equal', adjustable='box'); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
        ax.grid(True, color='#E6E6E6', linewidth=.4); ax.set_axisbelow(True)
        if available: ax.legend(loc='lower right', frameon=False)
        else: ax.text(.5, .53, 'ROC unavailable\nNo positive samples in\nthe common scored subset',
                      ha='center', va='center', transform=ax.transAxes, fontsize=8, bbox=dict(facecolor='white', edgecolor='none'))
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.95), layout='constrained')
    for ax, (s, title) in zip(axes.flat, ORDER): draw(ax, s, title)
    prefix = f'roc_single_{aggregation}'
    for suffix in ('pdf', 'svg', 'png'): fig.savefig(output / f'{prefix}.{suffix}', dpi=400)
    plt.close(fig)
    total, ax = plt.subplots(figsize=(3.35, 3.15), layout='constrained'); draw(ax, 'all', 'All evaluable folds')
    for suffix in ('pdf', 'svg', 'png'): total.savefig(output / f'{prefix}_total.{suffix}', dpi=400)
    plt.close(total)
    summary.to_csv(output / f'{prefix}_summary.csv', index=False, encoding='utf-8-sig')
    points.to_csv(output / f'{prefix}_points.csv', index=False, encoding='utf-8-sig')
    (output / f'{prefix}_settings.json').write_text(json.dumps(dict(positive_class='false-passing',
        methods=methods, aggregation=aggregation, missing_scores='same common scored configurations for all methods',
        auc='mean of fold AUCs' if aggregation == 'fold-mean' else 'pooled AUC',
        caution='Fold mean is not micro-averaged table performance. Pooled SVM margins need not be calibrated across folds/systems.'), indent=2), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', default='CLAP,PULP,JBI-FPPD')
    parser.add_argument('--aggregation', choices=['fold-mean', 'pooled'], default='fold-mean')
    args = parser.parse_args()
    plot(args.input, args.output, args.methods.split(','), args.aggregation)
