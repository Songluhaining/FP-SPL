"""按RQ3指定口径重新评分：单缺陷Rank/EXAM，多缺陷PBL，五个频谱公式。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ..config import ROOT
from ..io import read, digest, atomic_json
from .group_ranking import metrics, spectrum_scores

METHODS = ('JBI-FPPD', 'Barinel', 'Dstar', 'Ochiai', 'Op2', 'Tarantula')
BUDGETS = (1, 3, 5, 10)
SINGLE_METRICS = ('rank', 'exam_pct')
MULTIPLE_METRICS = tuple(f'pbl{b}_pct' for b in BUDGETS)
SYSTEMS = dict(bank='BankAccountTP', elevator='Elevator', email='Email', examdb='ExamDB',
               gpl='GPL', zipme='ZipMe', all='全部系统')


def tables(single, multiple):
    """各案例等量平均，双、三缺陷合并后计算，不平均两个缺陷层的均值。"""
    result = []
    for frame, columns in ((single, SINGLE_METRICS), (multiple, MULTIPLE_METRICS)):
        if frame.empty:
            result.append(pd.DataFrame(columns=['system', 'method', 'cases', *('mean_' + c for c in columns)]))
            continue
        if frame.duplicated(['system', 'version', 'method']).any():
            raise ValueError('案例与方法重复')
        if not set(frame.method) <= set(METHODS):
            raise ValueError('包含本轮未指定的方法')
        values = []
        for by in (['system', 'method'], ['method']):
            for identity, data in frame.groupby(by[0] if len(by) == 1 else by, sort=True):
                identity = identity if isinstance(identity, tuple) else (identity,)
                row = dict(system='all', **dict(zip(by, identity))) if len(by) == 1 else dict(zip(by, identity))
                row.update(cases=len(data), **{'mean_' + c: float(data[c].mean()) for c in columns})
                values.append(row)
        result.append(pd.DataFrame(values))
    return tuple(result)


def export_tables(output, single, multiple):
    single_table, multiple_table = tables(single, multiple)
    for name, table in (('single_summary.csv', single_table), ('multiple_summary.csv', multiple_table)):
        table.to_csv(output / name, index=False, encoding='utf-8-sig')
    labels = {'system': '系统', 'method': '方法', 'cases': '案例数', 'mean_rank': '平均Rank',
              'mean_exam_pct': '平均EXAM(%)', **{f'mean_pbl{b}_pct': f'PBL@{b}(%)' for b in BUDGETS}}
    for name, table in (('单缺陷_语句组定位比较.csv', single_table), ('多缺陷_语句组定位比较.csv', multiple_table)):
        visible = table.copy()
        visible['system'] = visible.system.replace(SYSTEMS)
        visible.rename(columns=labels).to_csv(output / name, index=False, encoding='utf-8-sig')
    for scenario, table, columns, heading in (
            ('single', single_table, SINGLE_METRICS, r'Method & Cases & Rank & EXAM (\%) \\'),
            ('multiple', multiple_table, MULTIPLE_METRICS,
             r'Method & Cases & PBL@1 (\%) & PBL@3 (\%) & PBL@5 (\%) & PBL@10 (\%) \\')):
        lines = [r'\begin{table}[t]', r'\centering',
                 r'\caption{Statement-group localization in ' + ('single-fault' if scenario == 'single' else 'multiple-fault') + ' cases.}',
                 r'\label{tab:rq3-' + scenario + '}',
                 r'\begin{tabular}{l' + 'r' * (len(columns) + 1) + '}', r'\toprule', heading, r'\midrule']
        overall = table[table.system == 'all'].set_index('method')
        for method in METHODS:
            if method not in overall.index:
                continue
            row = overall.loc[method]
            parts = [method, str(int(row.cases))] + [f'{row["mean_" + c]:.2f}' for c in columns]
            lines.append(' & '.join(parts) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
        (output / f'rq3_{scenario}.tex').write_text('\n'.join(lines), encoding='utf-8')
    return single_table, multiple_table


def write_report(output, single, multiple):
    a, b = pd.read_csv(output / 'single_summary.csv'), pd.read_csv(output / 'multiple_summary.csv')
    primary_cases = pd.concat([single, multiple], ignore_index=True)
    primary_cases = primary_cases[primary_cases.method == 'JBI-FPPD']
    unstable = int((primary_cases.joint_group_stable == 0).sum())
    missing = int((primary_cases.missing_fault_locations > 0).sum())
    lines = ['# RQ3：按单缺陷与多缺陷分别评价', '',
             '本轮按用户指定的实验口径报告：单缺陷仅使用Rank和EXAM，多缺陷仅使用PBL。比较方法为Barinel、Dstar、Ochiai、Op2、Tarantula。',
             '评价对象均为覆盖等价语句组；六种方法使用完全相同的候选语句组和测试证据。频谱公式从原始缓存矩阵重新计算；本方法复用上一轮已核验的组后验概率。', '',
             f'单缺陷：{len(single) // len(METHODS)}个案例，六系统；多缺陷：{len(multiple) // len(METHODS)}个案例，双、三缺陷合并，银行账户、电梯、邮件、考试数据库。GPL和ZipMe多缺陷仍暂缓。', '',
             'Rank为首个真实故障组的名次，EXAM为Rank除以候选组总数后乘100%。PBL(b)为前b个组内真实故障组数量除以真实故障组总数后乘100%。',
             '沿用已声明的最坏并列名次：相同分数组不使用真值打破并列；PBL保守地计入最坏名次不超过预算的故障组。同组多个缺陷只计一个故障组。',
             '所有均值先按案例计算，再对案例等量平均；多缺陷按合并后的全部案例平均，不将双、三缺陷的两个均值直接平均。', '',
             '## 单缺陷：Rank和EXAM（越低越好）', '', '|方法|案例数|平均Rank|平均EXAM(%)|', '|---|---:|---:|---:|']
    for method in METHODS:
        rows = a[(a.system == 'all') & (a.method == method)]
        if not rows.empty:
            r = rows.iloc[0]
            lines.append(f'|{method}|{int(r.cases)}|{r.mean_rank:.4f}|{r.mean_exam_pct:.4f}|')
    lines += ['', '## 多缺陷：PBL（%，越高越好）', '',
              '|方法|案例数|PBL@1|PBL@3|PBL@5|PBL@10|', '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        rows = b[(b.system == 'all') & (b.method == method)]
        if not rows.empty:
            r = rows.iloc[0]
            lines.append(f'|{method}|{int(r.cases)}|' + '|'.join(f'{r["mean_" + c]:.4f}' for c in MULTIPLE_METRICS) + '|')
    lines += ['', '## 可复核信息', '',
              'Dstar采用指数2；零分母记正无穷。Barinel在此处指频谱可疑度公式，不是完整的贝叶斯诊断算法。Tarantula与Barinel在固定总测试数时排序相同，出现相同指标符合其数学性质。',
              '分系统主表分别保存在两个中文CSV中；逐案例指标分开存放；group_rankings.csv.gz保存所有方法的逐组分数、最优及最坏名次、源码身份、真实故障标记和覆盖次数。',
              f'沿用来源实验清单；本次{unstable}个案例的组概率数值检查未达标状态、{missing}个案例的候选外缺陷保留在逐案例元数据中，不删除。原始数据和历史结果未改写。',
              '当前案例清单与稿件823个版本的统计范围仍不同，本轮只按已核验的实际清单分开汇报。', '',
              '复现：python -m fp_research.evaluation.group_split --source "' + str(read(output / 'protocol.json')['source']) + '" --output "' + str(output) + '"',
              '独立核验：python -m fp_research.evaluation.verify_group_split --output "' + str(output) + '"', '']
    (output / 'RQ3分场景实验报告.md').write_text('\n'.join(lines), encoding='utf-8')


def run(source, output, limit=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('必须使用新的报告目录，不能覆盖来源实验')
    verification = read(source / 'verification.json')
    if verification['status'] != 'passed':
        raise ValueError('来源实验未通过独立核验')
    for name, sha in verification['artifacts'].items():
        if digest(source / name) != sha:
            raise ValueError('来源实验文件改变：' + name)
    jobs = read(source / 'manifest.json')['jobs']
    if limit is not None:
        if limit < 1:
            raise ValueError('每类核验案例数须大于0')
        jobs = [j for scenario in (True, False) for j in
                [j for j in jobs if (j['stratum'] == 1) == scenario][:limit]]
    protocol = dict(source=str(source), source_verification_sha256=digest(source / 'verification.json'),
                    methods=list(METHODS), budgets=list(BUDGETS), dstar_exponent=2, jobs=jobs,
                    single_metrics=list(SINGLE_METRICS), multiple_metrics=list(MULTIPLE_METRICS),
                    multiple_strata_pooled_by_case=True, ties='worst', limit_per_scenario=limit,
                    implementation_sha256=digest(Path(__file__)))
    if output.exists():
        if not (output / 'protocol.json').exists() or read(output / 'protocol.json') != protocol:
            raise ValueError('目标目录已存在且协议不同，请使用新目录')
        if (output / 'verification.json').exists():
            from .verify_group_split import verify
            return verify(output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'protocol.json', protocol)
    raw = pd.read_csv(source / 'group_scores.csv.gz')
    raw = raw[raw.method.isin(['JBI-FPPD', 'Barinel', 'Dstar2', 'Ochiai', 'Op2', 'Tarantula'])]
    by_case = dict(tuple(raw.groupby(['system', 'version'], sort=False)))
    source_cases = pd.read_csv(source / 'case_metrics.csv')
    source_cases = source_cases[source_cases.method == 'JBI-FPPD'].set_index(['system', 'version'])
    singles, multiples, ranked, bindings = [], [], [], []
    for i, job in enumerate(jobs, 1):
        key = job['system'], job['version']
        old = by_case[key]
        primary = old[old.method == 'JBI-FPPD'].sort_values('group')
        proof_path = source / 'cases' / key[0] / key[1] / 'complete.json'
        proof = read(proof_path)
        folder = Path(proof['original_folder'])
        if digest(folder / 'joint.json') != proof['original_marker_sha256']:
            raise ValueError('来源推断记录改变')
        evidence_path = folder / 'evidence.npz'
        expected = read(folder / 'joint.json')['artifacts']['evidence.npz']
        if digest(evidence_path) != expected:
            raise ValueError('来源覆盖矩阵改变')
        with np.load(evidence_path, allow_pickle=False) as e:
            scores = spectrum_scores(e['execution'], e['passed'], e['failed'])
            f, p = e['execution'].T @ e['failed'], e['execution'].T @ e['passed']
            total_f, total_p = int(e['failed'].sum()), int(e['passed'].sum())
        np.testing.assert_array_equal(f, primary.failed_hits)
        np.testing.assert_array_equal(p, primary.passed_hits)
        scores['Dstar'] = scores['Dstar2']
        scores['JBI-FPPD'] = primary.score.to_numpy()
        info = source_cases.loc[key]
        common = dict(system=key[0], version=key[1], stratum=job['stratum'], groups=len(primary),
                      faulty_groups=int(primary.faulty.sum()), joint_group_stable=int(info.group_stable),
                      missing_fault_locations=int(info.missing_fault_locations))
        for method in METHODS:
            previous = old[old.method == ('Dstar2' if method == 'Dstar' else method)].sort_values('group')
            np.testing.assert_allclose(scores[method], previous.score, atol=1e-12, rtol=1e-12)
            measured, best, worst = metrics(scores[method], primary.faulty.to_numpy())
            np.testing.assert_array_equal(worst, previous.worst_rank)
            columns = SINGLE_METRICS if job['stratum'] == 1 else MULTIPLE_METRICS
            (singles if job['stratum'] == 1 else multiples).append(
                dict(**common, method=method, **{c: measured[c] for c in columns}))
            g = primary.copy()
            g['method'], g['score'], g['best_rank'], g['worst_rank'] = method, scores[method], best, worst
            g['total_failed_tests'], g['total_passed_tests'] = total_f, total_p
            ranked.append(g)
        bindings.append(dict(system=key[0], version=key[1], evidence=str(evidence_path),
                             evidence_sha256=expected, source_proof_sha256=digest(proof_path)))
        if i % 100 == 0 or i == len(jobs):
            print('重新评分', i, '/', len(jobs), flush=True)
    single, multiple = pd.DataFrame(singles), pd.DataFrame(multiples)
    single.to_csv(output / 'single_cases.csv', index=False, encoding='utf-8-sig')
    multiple.to_csv(output / 'multiple_cases.csv', index=False, encoding='utf-8-sig')
    pd.concat(ranked, ignore_index=True).to_csv(output / 'group_rankings.csv.gz', index=False,
                                              encoding='utf-8-sig', compression='gzip')
    atomic_json(output / 'source_bindings.json', bindings)
    export_tables(output, single, multiple)
    write_report(output, single, multiple)
    from .verify_group_split import verify
    return verify(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-per-scenario', type=int)
    args = parser.parse_args()
    run(args.source, args.output, args.limit_per_scenario)


if __name__ == '__main__':
    main()
