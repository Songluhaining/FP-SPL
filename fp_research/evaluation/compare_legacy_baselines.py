"""将旧版多缺陷预测与已归档CLAP、PULP预测按相同配置对齐。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..io import read, digest, atomic_json


def calculate(frame):
    y, p = frame.label.to_numpy(), frame.prediction.to_numpy()
    tp, fp, tn, fn = [int(((y == a) & (p == b)).sum()) for a, b in ((1, 1), (0, 1), (0, 0), (1, 0))]
    return dict(n=len(frame), positives=int(y.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
        scored=int(frame.score.notna().sum()), fallback=int(frame.score.isna().sum()),
        accuracy=(tp + tn) / len(frame), precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def compare(legacy, baseline, output):
    legacy, baseline, output = Path(legacy).resolve(), Path(baseline).resolve(), Path(output).resolve()
    if output.exists(): raise ValueError('请使用新的结果目录')
    verification = read(legacy.parents[1] / 'verification.json')
    for name, sha in verification['artifacts'].items(): assert digest(legacy.parents[1] / name) == sha
    audited = read(ROOT / 'experimental_results/projection_audit/20261127/supplement.json')
    assert digest(baseline) == audited['classification_source_sha256']
    old = pd.read_csv(legacy / 'predictions.csv')
    keys = ['system', 'version', 'configuration']
    assert not old.duplicated(keys).any()
    old['method'] = 'legacy_single_fault'
    archived = pd.read_csv(baseline)
    methods = ['CLAP', 'PULP', 'PULP-default']
    parts = [old]
    common = set(map(tuple, old.loc[old.score.notna(), keys].to_numpy()))
    for method in methods:
        data = archived[(archived.method == method) & (archived.stratum > 1)]
        assert not data.duplicated(keys).any()
        joined = data.merge(old[keys + ['stratum', 'label']], on=keys, validate='one_to_one', suffixes=('', '_old'), indicator=True)
        assert len(data) == len(joined) == len(old)
        assert joined['_merge'].eq('both').all()
        assert joined.label.eq(joined.label_old).all() and joined.stratum.eq(joined.stratum_old).all()
        common &= set(map(tuple, data.loc[data.score.notna(), keys].to_numpy()))
        parts.append(data)
    frame = pd.concat([p[keys + ['stratum', 'method', 'score', 'prediction', 'label']] for p in parts], ignore_index=True)
    assert not frame.duplicated(keys + ['method']).any()
    assert frame.prediction.isin([0, 1]).all()
    frame['score_status'] = np.where(frame.score.notna(), 'scored', 'unscored_recorded_fallback')
    output.mkdir(parents=True)
    frame.to_csv(output / 'aligned_predictions.csv', index=False, encoding='utf-8-sig')
    common_frame = frame[[tuple(k) in common for k in frame[keys].to_numpy()]]
    summaries = []
    for cohort, data in [('all_recorded', frame), ('common_scored', common_frame)]:
        scopes = [('all_multifault', data)] + [(f'{s}_{k}', p) for (s, k), p in data.groupby(['system', 'stratum'])]
        for scope, part in scopes:
            for method, group in part.groupby('method'):
                summaries.append(dict(cohort=cohort, scope=scope, method=method,
                    cases=len(group[['system', 'version']].drop_duplicates()), **calculate(group)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'comparison.csv', index=False, encoding='utf-8-sig')
    # 独立交叉表重新核对汇总中的四格计数。
    for row in summary.itertuples():
        selected = frame if row.cohort == 'all_recorded' else common_frame
        selected = selected[selected.method == row.method]
        if row.scope != 'all_multifault':
            s, k = row.scope.rsplit('_', 1)
            selected = selected[(selected.system == s) & (selected.stratum == int(k))]
        table = pd.crosstab(selected.label, selected.prediction).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        assert [row.tp, row.fp, row.tn, row.fn] == [table.at[1, 1], table.at[0, 1], table.at[0, 0], table.at[1, 0]]
        assert row.n == len(selected)
    display = dict(legacy_single_fault='旧版贝叶斯诊断', CLAP='CLAP', PULP='PULP（等量抽样）', **{'PULP-default': 'PULP（默认5%抽样）'})
    lines = ['# 旧版贝叶斯诊断与CLAP、PULP的多缺陷比较', '',
        '旧版为本轮已完成的实际预测，CLAP和PULP为相同配置上的既有版本分组折外预测；本次只独立对齐和统计，不重新训练，不调整阈值，不混入当前联合方法。', '',
        '|统计范围|方法|配置数|精确率(%)|召回率(%)|调和平均值(%)|准确率(%)|', '|---|---|---:|---:|---:|---:|---:|']
    for cohort, title in [('all_recorded', '全部记录（含回退）'), ('common_scored', '共同成功评分')]:
        for method in ['legacy_single_fault'] + methods:
            r = summary[(summary.cohort == cohort) & (summary.scope == 'all_multifault') & (summary.method == method)].iloc[0]
            lines.append(f'|{title}|{display[method]}|{r.n}|{100*r.precision:.2f}|{100*r.recall:.2f}|{100*r.f1:.2f}|{100*r.accuracy:.2f}|')
    lines += ['', 'CLAP在考试数据库双、三缺陷的968个配置没有分类分数，记录使用真通过回退预测；不能把这些记录解释为分类器成功评分。共同成功评分范围排除这些配置，四种方法均在相同4357个配置上比较。',
        '考试数据库多缺陷没有基准假通过正例，不能用于估计假通过召回能力。全部记录的指标仅用于与既有5325配置结果对应。',
        'PULP两种抽样设置明确分列，不把等量抽样结果当作默认5%设置的结果。', '',
        '|系统与缺陷数|旧版调和平均值(%)|CLAP调和平均值(%)|PULP等量抽样(%)|PULP默认抽样(%)|', '|---|---:|---:|---:|---:|']
    names = dict(bank='银行账户', elevator='电梯', email='邮件')
    for s, title in names.items():
        for k in (2, 3):
            p = summary[(summary.cohort == 'all_recorded') & (summary.scope == f'{s}_{k}')].set_index('method')
            values = '|'.join(f'{100*p.loc[m,"f1"]:.2f}' for m in ['legacy_single_fault'] + methods)
            lines.append(f'|{title}，{k}缺陷|{values}|')
    lines += ['', '旧版在电梯和邮件的部分指标上有优势，但总体未超过CLAP；与PULP相比结论随抽样设置和指标而变化。电梯三缺陷中旧版、CLAP及默认PULP均将314个配置全部判为假通过，较高分数不说明具有区分能力。',
        '分类正例采用通过产品包含已知故障位置的基准标签，不等于全部配置均已补测复现规格违例。', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    atomic_json(output / 'verification.json', dict(status='passed', configurations=len(old),
        cases=len(old[['system', 'version']].drop_duplicates()), common_scored_configurations=len(common),
        methods=['legacy_single_fault'] + methods, independently_checked_summary_rows=len(summary),
        source_sha256=digest(Path(__file__)), legacy_sha256=digest(legacy / 'predictions.csv'),
        baseline_sha256=digest(baseline), artifacts={n: digest(output / n) for n in ['aligned_predictions.csv', 'comparison.csv', 'report.md']}))
    print(summary[summary.scope == 'all_multifault'].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.legacy, args.baseline, args.output)
