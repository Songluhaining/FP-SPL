"""从已核验预测生成逐系统单、多缺陷三线表；多缺陷合并双、三缺陷。"""
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import ROOT
from ..io import read, digest, atomic_json

SOURCE = ROOT / 'experimental_results/classic_classifiers/full-20261129'
OUTPUT = ROOT / 'experimental_results/classic_classifiers/by-system-tables-20261129'
METHODS = ['K-Means', 'Hierarchical', 'Isolation Forest', 'One-class SVM', 'Two-stage PU', 'JBI-FPPD']
NAMES = dict(bank='BankAccountTP', elevator='Elevator', email='Email', examdb='ExamDB', gpl='GPL', zipme='ZipMe')


def calculate(part):
    y, p = part.label.to_numpy(), part.prediction.to_numpy()
    tp, fp, tn, fn = [int(((y == a) & (p == b)).sum()) for a, b in [(1, 1), (0, 1), (0, 0), (1, 0)]]
    positives = tp + fn
    return dict(n=len(y), positives=positives, tp=tp, fp=fp, tn=tn, fn=fn,
        accuracy=(tp + tn) / len(y),
        precision=tp / (tp + fp) if positives and tp + fp else np.nan,
        recall=tp / positives if positives else np.nan,
        f1=2 * tp / (2 * tp + fp + fn) if positives else np.nan)


def latex(table, multiple):
    scenario = 'multiple-fault' if multiple else 'single-fault'
    lines = [r'\begin{table*}[t]', r'\centering\small',
        '\\caption{Performance comparison on ' + scenario + ' cases by system.}',
        '\\label{tab:classifiers_' + ('multiple' if multiple else 'single') + '_by_system}',
        r'\setlength{\tabcolsep}{6pt}', r'\renewcommand{\arraystretch}{1.0}',
        r'\begin{tabular}{@{}llcccc@{}}', r'\toprule',
        r'System & Method & Acc & Pre & Recall & F1 \\', r'\midrule']
    systems = [s for s in NAMES if s in set(table.system)]
    for index, system in enumerate(systems):
        part = table[table.system == system].set_index('method')
        for j, method in enumerate(METHODS):
            cells = [r'\multirow{6}{*}{' + NAMES[system] + '}' if j == 0 else '', method]
            for metric in ['accuracy', 'precision', 'recall', 'f1']:
                value = part.loc[method, metric]
                if pd.isna(value): cells.append('--'); continue
                cell = f'{100 * value:.2f}' + r'\%'
                if np.isclose(value, part[metric].max(), rtol=0, atol=1e-12): cell = r'\textbf{' + cell + '}'
                cells.append(cell)
            lines.append(' & '.join(cells) + r' \\')
        if index < len(systems) - 1: lines.append(r'\addlinespace[3pt]')
    note = 'All values are percentages. Precision, recall, and F1 treat false-passing products as the positive class. A dash indicates an undefined metric or the absence of positive samples.'
    if multiple:
        note += ' Two- and three-fault cases are pooled within each system before computing metrics. GPL and ZipMe multiple-fault cases are not included.'
    lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
        r'\parbox{\linewidth}{\footnotesize ' + note + '}', r'\end{table*}', '']
    return '\n'.join(lines)


def main():
    if OUTPUT.exists(): raise ValueError('请使用新的输出目录，不覆盖已有结果')
    completion = read(SOURCE / 'completion.json')
    for n, h in completion['artifacts'].items(): assert digest(SOURCE / n) == h
    predictions = pd.read_csv(SOURCE / 'comparison_predictions.csv', low_memory=False)
    predictions = predictions[predictions.method.isin(METHODS)]
    keys = ['system', 'version', 'configuration']
    assert not predictions.duplicated(keys + ['method']).any()
    assert predictions.groupby(keys).label.nunique().eq(1).all()
    assert predictions.groupby(keys).method.nunique().eq(len(METHODS)).all()
    rows = []
    for scenario, selected in [('single', predictions[predictions.stratum == 1]),
                               ('multiple', predictions[predictions.stratum > 1])]:
        for (system, method), group in selected.groupby(['system', 'method']):
            rows.append(dict(scenario=scenario, system=system, method=method, **calculate(group)))
    frame = pd.DataFrame(rows)
    # 独立交叉表核对所有60行计数；不取各缺陷层百分数平均。
    for r in frame.itertuples():
        chosen = predictions[(predictions.system == r.system) & (predictions.method == r.method) &
                             (predictions.stratum.eq(1) if r.scenario == 'single' else predictions.stratum.gt(1))]
        t = pd.crosstab(chosen.label, chosen.prediction).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        assert [r.tp, r.fp, r.tn, r.fn] == [t.at[1, 1], t.at[0, 1], t.at[0, 0], t.at[1, 0]]
    OUTPUT.mkdir(parents=True)
    frame.to_csv(OUTPUT / 'metrics.csv', index=False, encoding='utf-8-sig')
    for name in ['single', 'multiple']:
        (OUTPUT / (name + '_by_system.tex')).write_text(latex(frame[frame.scenario == name], name == 'multiple'), encoding='utf-8')
    atomic_json(OUTPUT / 'verification.json', dict(status='passed', rows_checked=len(frame),
        source_prediction_sha256=digest(SOURCE / 'comparison_predictions.csv'),
        source_code_sha256=digest(Path(__file__)), pooling='pool predictions within system; do not average stratum percentages',
        artifacts={n: digest(OUTPUT / n) for n in ['metrics.csv', 'single_by_system.tex', 'multiple_by_system.tex']}))
    print('VERIFIED', len(frame), 'rows', OUTPUT)


if __name__ == '__main__': main()
