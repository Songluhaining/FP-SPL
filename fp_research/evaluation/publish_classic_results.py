"""分开导出经典分类器单、多缺陷指标及可投稿表格；不覆盖计算明细。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ..io import read, digest, atomic_json
from .paper_assets import class_metrics

METHODS = ['K-Means', 'Hierarchical', 'Isolation Forest', 'One-class SVM', 'Two-stage PU', 'CLAP', 'PULP', 'JBI-FPPD']
HEADERS = [r'K-Means', r'Hierarchical', r'\shortstack{Isolation\\Forest}', r'\shortstack{One-class\\SVM}',
           r'\shortstack{Two-stage\\PU}', r'CLAP', r'PULP', r'JBI-FPPD']
NAMES = dict(bank='BankAccountTP', elevator='Elevator', email='Email', examdb='ExamDB', gpl='GPL', zipme='ZipMe')


def latex(data, metric, multiple):
    caption = ('False-passing F1-scores' if metric == 'f1' else 'Classification accuracy')
    caption += ' on ' + ('multiple-fault' if multiple else 'single-fault') + ' cases.'
    columns = 'll' if multiple else 'l'
    lines = [r'\begin{table*}[t]', r'\centering\footnotesize', '\\caption{' + caption + '}',
        '\\label{tab:classic_' + ('multiple_' if multiple else 'single_') + metric + '}',
        r'\setlength{\tabcolsep}{3pt}', r'\renewcommand{\arraystretch}{1.15}',
        '\\begin{tabular}{@{}' + columns + 'c' * len(METHODS) + '@{}}', r'\toprule',
        ('System & Faults' if multiple else 'System') + ' & ' + ' & '.join(HEADERS) + r' \\', r'\midrule']
    scopes = [f'{s}_{k}' for s in NAMES for k in ([2, 3] if multiple else [1]) if f'{s}_{k}' in set(data.scope)]
    scopes += ['multiple' if multiple else 'single']
    for scope in scopes:
        part = data[(data.scope == scope) & (data.label == 1)].set_index('method')
        if scope in ('single', 'multiple'):
            cells = ['Total', '--'] if multiple else ['Total']
        else:
            s, k = scope.rsplit('_', 1); cells = [NAMES[s], k] if multiple else [NAMES[s]]
        applicable = metric != 'f1' or int(part.iloc[0].support) > 0
        best = max(float(part.loc[m, metric]) for m in METHODS) if applicable else None
        for method in METHODS:
            if not applicable: cells.append('--'); continue
            value = float(part.loc[method, metric]); cell = f'{100 * value:.2f}' + r'\%'
            if np.isclose(value, best, rtol=0, atol=1e-12): cell = r'\textbf{' + cell + '}'
            cells.append(cell)
        if scope in ('single', 'multiple'): lines.append(r'\midrule')
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
        r'\parbox{\linewidth}{\footnotesize PULP uses equal-sized proxy-negative sampling. Total pools all evaluated products. CLAP includes unscored true-passing fallbacks in ExamDB; common-scored comparisons are reported separately. A dash means no false-passing positive sample. JBI-FPPD is the current joint model.}', r'\end{table*}', '']
    return '\n'.join(lines)


def publish(source):
    source = Path(source).resolve(); output = source / 'published'
    if output.exists(): raise ValueError('正式导出已存在，不覆盖')
    proof, complete = read(source / 'verification.json'), read(source / 'completion.json')
    assert proof['status'] == 'passed'
    for n, h in complete['artifacts'].items(): assert digest(source / n) == h
    predictions = pd.read_csv(source / 'comparison_predictions.csv', low_memory=False)
    metrics = pd.read_csv(source / 'metrics.csv')
    output.mkdir()
    singles = metrics[metrics.scope.eq('single') | metrics.scope.str.endswith('_1')]
    multiples = metrics[metrics.scope.eq('multiple') | metrics.scope.str.endswith(('_2', '_3'))]
    singles.to_csv(output / 'single_metrics.csv', index=False, encoding='utf-8-sig')
    multiples.to_csv(output / 'multiple_metrics.csv', index=False, encoding='utf-8-sig')
    for multiple, name, selected in [(False, 'single', singles), (True, 'multiple', multiples)]:
        for metric in ('f1', 'accuracy'):
            (output / f'{name}_{metric}.tex').write_text(latex(selected, metric, multiple), encoding='utf-8')
    # 只在所有参考和经典方法均有有限分数的相同配置上计算补充比较。
    keys = ['system', 'version', 'configuration']
    valid = predictions.assign(valid=np.isfinite(predictions.score)).groupby(keys).valid.all()
    allowed = set(valid[valid].index)
    common = predictions[[tuple(k) in allowed for k in predictions[keys].to_numpy()]]
    rows = []
    for scope, frame in [('single', common[common.stratum == 1]), ('multiple', common[common.stratum > 1])]:
        for method, part in frame.groupby('method'):
            rows.extend(dict(scope=scope, method=method, n=len(part), **r) for r in class_metrics(part.label, part.prediction))
    common_metrics = pd.DataFrame(rows)
    common_metrics.to_csv(output / 'common_scored_metrics.csv', index=False, encoding='utf-8-sig')
    # 再用二分类计数核对所有主要汇总，避免沿用错误总计。
    for r in metrics[metrics.scope.isin(['single', 'multiple']) & metrics.label.eq(1)].itertuples():
        p = predictions[(predictions.method == r.method) & (predictions.stratum.eq(1) if r.scope == 'single' else predictions.stratum.gt(1))]
        tp = ((p.label == 1) & (p.prediction == 1)).sum(); fp = ((p.label == 0) & (p.prediction == 1)).sum()
        fn = ((p.label == 1) & (p.prediction == 0)).sum()
        assert np.isclose(r.f1, 2 * tp / (2 * tp + fp + fn)) and np.isclose(r.accuracy, (p.label == p.prediction).mean())
    lines = ['# 五种经典分类器的完整比较结果', '',
        f'完整覆盖{complete["cases"]}案例、{complete["configurations"]}个原本通过配置；五种经典方法共{complete["classic_prediction_rows"]}条预测，全部有有限分数。单缺陷338案例、11465配置；多缺陷716案例、5325配置。图处理、压缩多缺陷暂缓，未构造转换样本。', '',
        '主方法、CLAP和PULP为同批配置的既有已核验预测，本轮实际训练五种新增分类器。主方法使用当前联合版本，不混入旧版单故障诊断。', '',
        '|方法|单缺陷假通过F1(%)|单缺陷准确率(%)|多缺陷假通过F1(%)|多缺陷准确率(%)|', '|---|---:|---:|---:|---:|']
    for method in METHODS + ['PULP-default']:
        a = metrics[(metrics.scope == 'single') & (metrics.method == method) & (metrics.label == 1)].iloc[0]
        b = metrics[(metrics.scope == 'multiple') & (metrics.method == method) & (metrics.label == 1)].iloc[0]
        name = 'PULP（默认5%抽样，补充）' if method == 'PULP-default' else method
        lines.append(f'|{name}|{100*a.f1:.2f}|{100*a.accuracy:.2f}|{100*b.f1:.2f}|{100*b.accuracy:.2f}|')
    lines += ['', '以上总计为产品级合并统计。CLAP含单缺陷61个、多缺陷968个未评分真通过回退；它们不能解释为模型成功评分。common_scored_metrics.csv在单缺陷11404配置、多缺陷4357配置上重新计算所有方法的同分母指标。',
        '考试数据库多缺陷没有假通过正例，论文F1表记为不适用；机器明细保留约定的0值。考试数据库单缺陷也仅有1个正例，不据此主张可靠泛化。',
        '当前方法并非每个系统均最好：电梯单缺陷的孤立森林F1为87.83%，高于当前方法85.46%；电梯三缺陷的CLAP与默认PULP F1为96.71%，高于当前方法95.07%。这些结果保留在逐系统表格。', '',
        '## 调参与实现边界', '',
        '沿用版本分组五折。孤立森林、单类支持向量机及两阶段正例学习只使用外层训练版本中留出的验证版本真值调参；评价版本和其标签不参与拟合或选参。训练本身只读取50维特征与可见失败标记。无两类验证样本时使用预先指定默认值。',
        'K均值采用正常收敛设置，区别于本机原型的一次迭代；层次聚类使用训练簇中心分配未见产品，为版本折外设置的明确扩展。因此不将本轮称为逐行不变地复现论文原代码或原始823案例实验。具体设置及数据差异见docs/CLASSIC_CLASSIFIERS.md。',
        '本地PULP既有集成实现与论文袋外平均细节不同；论文主列对应等量代理负例抽样，本地默认5%抽样另列。不给予现有预测新的算法名称。', '',
        '## 文件', '',
        '- single_metrics.csv、multiple_metrics.csv：分开的单、多缺陷两类别精确率、召回率、F1和准确率。',
        '- single_f1.tex、single_accuracy.tex、multiple_f1.tex、multiple_accuracy.tex：四张经典分类器对照表。',
        '- common_scored_metrics.csv：所有方法共同成功评分的补充比较。',
        '- ../predictions.csv：本轮五种方法的逐配置预测；../comparison_predictions.csv：含参考方法的对照明细。',
        '- ../fold_verification.csv、../verification.json：70折独立核验；全部54项自动核验通过。', '',
        '基准标签依据故障位置是否包含于通过产品，不等同于全部配置均已执行补测并复现规格违例。版本划分未交叉也不等于已排除基础变异重叠。', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    atomic_json(output / 'publication.json', dict(status='passed', source_sha256=digest(Path(__file__)),
        verification_sha256=digest(source / 'verification.json'), complete_sha256=digest(source / 'completion.json'),
        artifacts={str(f.relative_to(output)): digest(f) for f in output.iterdir() if f.is_file()}))
    print('PUBLISHED', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    publish(parser.parse_args().source)
