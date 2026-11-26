"""从已独立核验的RQ3明细导出论文表格、配对统计及采样精度审计。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from ..io import read, atomic_json, digest
from .verify_groups import independently_measure


def export(output):
    output = Path(output)
    verification = read(output / 'verification.json')
    if verification['status'] != 'passed':
        raise ValueError('必须先完成独立统计核验')
    for name, sha in verification['artifacts'].items():
        if digest(output / name) != sha:
            raise ValueError('独立核验后结果改变：' + name)
    manifest = read(output / 'manifest.json')
    cases = pd.read_csv(output / 'case_metrics.csv')
    summary = pd.read_csv(output / 'summary.csv', dtype={'stratum': str})
    audit, seed_rows = [], []
    for job in manifest['jobs']:
        proof = read(output / 'cases' / job['system'] / job['version'] / 'complete.json')
        first, last = proof['attempts'][0], proof['attempts'][-1]
        audit.append(dict(system=job['system'], stratum=job['stratum'], version=job['version'],
            original_particles=first['particles'], original_group_difference=first['difference'],
            original_group_stable=int(first['difference'] <= .05),
            final_particles=last['particles'], final_sweeps=last['sweeps'],
            final_group_difference=last['difference'], final_group_stable=int(last['difference'] <= .05),
            recomputed=int(len(proof['attempts']) > 1), seconds=proof['seconds'],
            original_files_verified=proof['counts']['raw_files_verified'],
            fault_locations=len(proof['faults']), missing_faults=';'.join(proof['missing_faults'])))
        folder = output / 'cases' / job['system'] / job['version']
        score_table = pd.read_csv(folder / 'group_scores.csv')
        faulty = score_table[score_table.method == 'JBI-FPPD'].sort_values('group').faulty.to_numpy()
        states_path = folder / 'posterior-states.npz'
        if not states_path.exists():
            states_path = Path(proof['original_folder']) / 'posterior-states.npz'
        with np.load(states_path) as z:
            for seed in (42, 2026):
                scores = (z['seed' + str(seed)] > 0).mean(axis=0)
                seed_frame = pd.DataFrame(dict(score=scores, faulty=faulty,
                    best_rank=[1 + np.sum(scores > v) for v in scores],
                    worst_rank=[np.sum(scores >= v) for v in scores]))
                seed_rows.append(dict(system=job['system'], stratum=job['stratum'], version=job['version'],
                                      seed=seed, **independently_measure(seed_frame)))
    pd.DataFrame(audit).to_csv(output / 'precision_audit.csv', index=False, encoding='utf-8-sig')
    seeds = pd.DataFrame(seed_rows)
    seeds.to_csv(output / 'seed_sensitivity_cases.csv', index=False, encoding='utf-8-sig')
    by_stratum = seeds.groupby(['stratum', 'seed']).mean(numeric_only=True).reset_index()
    by_all = seeds.drop(columns=['stratum']).groupby('seed').mean(numeric_only=True).reset_index()
    by_all['stratum'] = 'all'
    pd.concat([by_stratum, by_all], ignore_index=True).to_csv(
        output / 'seed_sensitivity_summary.csv', index=False, encoding='utf-8-sig')
    comparisons = []
    for stratum in ('all', 1, 2, 3):
        selected = cases if stratum == 'all' else cases[cases.stratum == stratum]
        if selected.empty:
            continue
        mine = selected[selected.method == 'JBI-FPPD'].set_index(['system', 'version'])
        for metric in ('rank', 'exam_pct', 'pbl1_pct', 'pbl3_pct', 'pbl5_pct'):
            batch = []
            for method in manifest['methods']:
                if method == 'JBI-FPPD': continue
                baseline = selected[selected.method == method].set_index(['system', 'version']).loc[mine.index]
                d = (baseline[metric] - mine[metric] if metric in {'rank', 'exam_pct'}
                     else mine[metric] - baseline[metric]).to_numpy()
                if np.isnan(d).any():
                    raise ValueError('配对统计包含不可定位案例，不能静默删去')
                nonzero = d[d != 0]
                if len(nonzero):
                    test = wilcoxon(d, zero_method='pratt', alternative='two-sided', method='approx')
                    ranks = rankdata(np.abs(nonzero))
                    effect = float(np.sum(ranks * np.sign(nonzero)) / np.sum(ranks))
                    stat, p = float(test.statistic), float(test.pvalue)
                else:
                    stat, p, effect = 0., 1., 0.
                batch.append(dict(stratum=stratum, metric=metric, baseline=method, cases=len(d),
                    improved=int(np.sum(d > 0)), tied=int(np.sum(d == 0)), worsened=int(np.sum(d < 0)),
                    mean_advantage=float(np.mean(d)), statistic=stat, p_raw=p,
                    rank_biserial_effect=effect, p_holm=0.))
            order = np.argsort([r['p_raw'] for r in batch])
            last = 0.
            for i, index in enumerate(order):
                last = max(last, min(1., (len(batch) - i) * batch[index]['p_raw']))
                batch[index]['p_holm'] = last
            comparisons.extend(batch)
    pd.DataFrame(comparisons).to_csv(output / 'paired_comparisons.csv', index=False, encoding='utf-8-sig')
    lines = [r'\begin{table*}[t]', r'\centering',
             r'\caption{Faulty statement-group localization. Lower Rank and EXAM and higher PBL indicate better results. Ties use conservative group ranks.}',
             r'\label{tab:rq3}', r'\setlength{\tabcolsep}{6pt}',
             r'\begin{tabular}{llrrrrr}', r'\toprule',
             r'Faults & Method & Cases & Rank & EXAM (\%) & PBL@1 (\%) & PBL@5 (\%) \\', r'\midrule']
    for count in ('1', '2', '3', 'all'):
        selected = summary[(summary.system == 'all') & (summary.stratum == count)]
        if selected.empty:
            continue
        for method in manifest['methods']:
            row = selected[selected.method == method].iloc[0]
            lines.append(f"{count.title()} & {method} & {int(row.cases)} & {row.mean_rank:.2f} & "
                         f"{row.mean_exam_pct:.2f} & {row.mean_pbl1_pct:.2f} & {row.mean_pbl5_pct:.2f} " + r'\\')
        if count != 'all': lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    (output / 'rq3_table.tex').write_text('\n'.join(lines), encoding='utf-8')
    a = pd.DataFrame(audit)
    lines = ['# 结果口径与统计说明', '',
        f'本次完整清单为{len(a)}个案例；其中{int((a.original_group_stable == 0).sum())}个案例的原粒子未满足组概率差不超过0.05的检查，已按预设规则增加计算量。',
        f'增加后仍有{int((a.final_group_stable == 0).sum())}个案例未满足该数值检查，详见precision_audit.csv。该检查不是后验收敛证明。', '',
        'case_metrics.csv和summary.csv中的group_stable、group_seed_difference描述同一案例最终联合推断的检查状态；谱公式是确定计算，不具有采样误差。原始粒子的检查状态须查precision_audit.csv，不以归档方法行附带的最终状态代替。', '',
        'seed_sensitivity_cases.csv和seed_sensitivity_summary.csv另给出两个随机种子各自的定位指标，用于检查总体结论对随机性的敏感程度；它们不是置信区间。主表仍使用合并两个种子粒子后的组概率排名，不平均两个种子的排名。', '',
        'precision_audit.csv的seconds包含本轮输入核验、额外采样、排名及写盘，不是从源码构建开始的完整推断时间，也不用于比较方法速度。', '',
        '在固定总通过和失败次数时，Tarantula与Barinel公式对相同失败/通过覆盖比例产生相同排序。其定位指标相同是数学性质，不是重复统计；独立核验另检查了这一关系。', '',
        'paired_comparisons.csv采用双侧配对符号秩检验，零差采用Pratt处理；每一缺陷层、每一指标下的六个基线比较进行Holm校正。效应量为非零配对差的秩二列相关，正值表示本方法较好。案例可能复用基础变异，因此检验不能被解释为完全独立缺陷总体上的显著性保证。', '',
        '主表PBL按最坏组名次计数，属于保守预算结果。相同分数组内不依据真值排序；随机破除并列时的期望PBL另存于expected列。排名指标评价覆盖等价组，不说明已精确区分组内语句。', '',
        '本轮主方法没有跨案例训练或使用真值选择粒子数。增加粒子只改变后验近似精度，未更换概率模型。原有粒子结果单独保存，不能用后者冒充同一数值精度下的原实验。', '']
    (output / '结果口径说明.md').write_text('\n'.join(lines), encoding='utf-8')
    names = ['precision_audit.csv', 'seed_sensitivity_cases.csv', 'seed_sensitivity_summary.csv',
             'paired_comparisons.csv', 'rq3_table.tex', '结果口径说明.md']
    atomic_json(output / 'analysis.json', dict(source_verification_sha256=digest(output / 'verification.json'),
                                             artifacts={n: digest(output / n) for n in names}))
    print('分析导出完成', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    export(parser.parse_args().output)


if __name__ == '__main__':
    main()
