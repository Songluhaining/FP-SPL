"""由当前已核验预测生成单缺陷论文表格及曲线输入，不混入历史模型。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import ROOT
from ..io import read, digest, atomic_json

SYSTEMS = [('bank', 'BankAccountTP'), ('elevator', 'Elevator'), ('email', 'Email'),
           ('examdb', 'ExamDB'), ('gpl', 'GPL'), ('zipme', 'ZipMe'), ('all', 'Total')]
METHODS = ['CLAP', 'PULP', 'JBI-FPPD']


def class_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for label in (0, 1):
        tp = int(((y == label) & (p == label)).sum())
        fp = int(((y != label) & (p == label)).sum())
        fn = int(((y == label) & (p != label)).sum())
        rows.append(dict(label=label, support=int((y == label).sum()),
            precision=tp / (tp + fp) if tp + fp else 0., recall=tp / (tp + fn) if tp + fn else 0.,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            accuracy=float((y == p).mean())))
    return rows


def latex_table(metrics, first, second, caption, label):
    lines = [r'\begin{table*}[t]', r'\centering', r'\small', '\\caption{' + caption + '}', '\\label{' + label + '}',
        r'\setlength{\tabcolsep}{6pt}', r'\renewcommand{\arraystretch}{1.15}',
        r'\begin{tabular}{@{}llcccccc@{}}', r'\toprule',
        r'\multirow{2}{*}{System} & \multirow{2}{*}{Product} & \multicolumn{2}{c}{CLAP} & \multicolumn{2}{c}{PULP} & \multicolumn{2}{c}{JBI-FPPD} \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
        '& & ' + ' & '.join([first[1] + ' & ' + second[1]] * 3) + r' \\', r'\midrule']
    for ix, (system, name) in enumerate(SYSTEMS):
        selected = metrics[metrics.system == system].set_index(['method', 'label'])
        for outcome, title in [(0, 'True-passing'), (1, 'False-passing')]:
            cells = [r'\multirow{2}{*}{' + name + '}' if outcome == 0 else '', title]
            for method in METHODS:
                for key, _ in (first, second):
                    if key == 'accuracy' and outcome == 1:
                        cells.append(''); continue
                    value = float(selected.loc[(method, outcome), key])
                    best = max(float(selected.loc[(m, outcome), key]) for m in METHODS)
                    cell = f'{100 * value:.2f}' + r'\%'
                    if np.isclose(value, best, atol=1e-12, rtol=0): cell = r'\textbf{' + cell + '}'
                    if key == 'accuracy': cell = r'\multirow{2}{*}{' + cell + '}'
                    cells.append(cell)
            lines.append(' & '.join(cells) + r' \\')
        if ix < len(SYSTEMS) - 1: lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
        r'\parbox{\linewidth}{\footnotesize PULP uses equal-sized proxy-negative sampling. JBI-FPPD uses the current joint model for all systems. Total pools all products before computing metrics. CLAP includes 61 unscored fallback predictions in ExamDB; these are excluded from ROC analysis. Undefined class precision or recall is reported as zero.}', r'\end{table*}', '']
    return '\n'.join(lines)


def build(output):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output / 'tables-verification.json').exists(): raise ValueError('请使用新的论文结果目录')
    source = ROOT / 'experimental_results/projection_audit/20261127'
    check = read(source / 'audit.json')
    for n, sha in check['artifacts'].items(): assert digest(source / n) == sha
    archived = ROOT / 'experimental_results/statement_localization/fp_predictions.csv'
    assert digest(archived) == read(source / 'supplement.json')['classification_source_sha256']
    current = pd.read_csv(source / 'configurations.csv')
    current = current[current.stratum == 1]
    base = pd.read_csv(archived)
    base = base[(base.stratum == 1) & base.method.isin(['CLAP', 'PULP'])]
    keys = ['system', 'version', 'configuration']
    joint = current[keys + ['label', 'joint_risk', 'joint_same_as_rq3']].rename(
        columns={'joint_risk': 'score', 'joint_same_as_rq3': 'prediction'})
    joint['method'] = 'JBI-FPPD'
    inputs = pd.concat([base[keys + ['method', 'label', 'score', 'prediction']], joint], ignore_index=True)
    assert not inputs.duplicated(keys + ['method']).any()
    for method, part in inputs.groupby('method'):
        match = part.merge(joint[keys + ['label']], on=keys, suffixes=('', '_reference'), validate='one_to_one')
        assert len(match) == len(joint) and match.label.eq(match.label_reference).all()
    fold_map = {}
    for path in (ROOT / 'experimental_results/statement_localization/fold_predictions').glob('CLAP-*-1fault-fold*.json'):
        protocol = read(path)['protocol']
        assert not set(map(tuple, protocol['training'])) & set(map(tuple, protocol['testing']))
        for system, version in protocol['testing']:
            assert (system, version) not in fold_map
            fold_map[(system, version)] = protocol['split']
    inputs['fold'] = [fold_map[(s, v)] for s, v in zip(inputs.system, inputs.version)]
    inputs.to_csv(output / 'single_predictions.csv', index=False, encoding='utf-8-sig')
    inputs.drop(columns='prediction').to_csv(output / 'roc_input.csv', index=False, encoding='utf-8-sig')
    rows = []
    for system, _ in SYSTEMS:
        data = inputs if system == 'all' else inputs[inputs.system == system]
        for method, part in data.groupby('method'):
            rows.extend(dict(system=system, method=method, n=len(part), scored=int(part.score.notna().sum()), **r)
                        for r in class_metrics(part.label, part.prediction))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / 'single_class_metrics.csv', index=False, encoding='utf-8-sig')
    (output / 'single_f1_acc.tex').write_text(latex_table(metrics, ('f1', 'F1-score'), ('accuracy', 'ACC'),
        'Performance comparison on single-fault cases.', 'tab:single_fault_results'), encoding='utf-8')
    (output / 'single_pre_rec.tex').write_text(latex_table(metrics, ('precision', 'Pre'), ('recall', 'Rec'),
        'Precision and recall on single-fault cases.', 'tab:single_fault_pre_rec'), encoding='utf-8')
    # 以此前独立审计的混淆矩阵重核假通过F1和整体准确率。
    previous = pd.read_csv(source / 'classification_comparison.csv', dtype={'stratum': str})
    for r in metrics[metrics.label == 1].itertuples():
        method = 'joint_same_as_rq3' if r.method == 'JBI-FPPD' else r.method
        saved = previous[(previous.scope == 'all') & (previous.stratum == '1') &
                         (previous.system == r.system) & (previous.method == method)].iloc[0]
        assert r.n == saved.n and np.isclose(r.f1, saved.f1) and np.isclose(r.accuracy, saved.acc)
    files = ['single_predictions.csv', 'roc_input.csv', 'single_class_metrics.csv', 'single_f1_acc.tex', 'single_pre_rec.tex']
    atomic_json(output / 'tables-verification.json', dict(status='passed', cases=338, configurations=len(joint),
        methods=METHODS, implementation_sha256=digest(Path(__file__)),
        audit_source_sha256=digest(source / 'audit.json'), baseline_sha256=digest(archived),
        artifacts={n: digest(output / n) for n in files}))
    print(metrics[(metrics.method == 'JBI-FPPD') & (metrics.label == 1)].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)
