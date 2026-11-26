"""RQ3：核验已有证据与粒子，独立评价故障组排名；不修正配置报告。"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from ..config import ROOT
from ..io import atomic_json, digest, read, validate_run_name, write_csv
from ..detection.model import JointEvidence, infer_joint
from ..evaluation.group_ranking import BUDGETS, METHODS, fault_keys, metrics, spectrum_scores
from .catalog import SYSTEMS, inference_folder, jobs

TAG = 'archive/pre-refactor-20261119'
BASE_FILES = {'joint_fault.py': 'detection/model.py', 'joint_inputs.py': 'detection/evidence.py',
              'inventory.py': 'data/inventory.py'}


def source_proof():
    command = ['git', '-c', 'safe.directory=' + ROOT.as_posix()]
    result = {}
    for old, new in BASE_FILES.items():
        historical = subprocess.check_output(command + ['show', TAG + ':fp_research/' + old], cwd=ROOT)
        current = (ROOT / 'fp_research' / new).read_bytes()
        nodes = lambda raw: {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(raw).body
                            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        old_nodes, current_nodes = nodes(historical), nodes(current)
        if any(old_nodes.get(k) != v for k, v in current_nodes.items()):
            raise ValueError('当前计算函数与归档不同：' + new)
        result[old] = dict(archived_sha256=hashlib.sha256(historical).hexdigest(),
                          current_path=new, current_sha256=hashlib.sha256(current).hexdigest(),
                          function_ast_equal=True)
    return result


def evidence_from(folder):
    with np.load(folder / 'evidence.npz', allow_pickle=False) as z:
        return JointEvidence(**{k: z[k] for k in JointEvidence.__dataclass_fields__})


def group_difference(states):
    values = [(s > 0).mean(axis=0) for s in states.values()]
    return float(np.max(np.abs(values[0] - values[1])))


def validate_archive(job, expected):
    folder = inference_folder(job)
    marker, info = read(folder / 'joint.json'), read(folder / 'evidence.json')
    for old, sha in expected.items():
        if marker['code'][old] != sha:
            raise ValueError('归档计算源码不符：' + old)
    for name, sha in marker['artifacts'].items():
        if digest(folder / name) != sha:
            raise ValueError('归档文件摘要不符：' + name)
    rawhash = hashlib.sha256()
    for item in info['input_files']:
        raw = (Path(job['path']) / item['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('原始输入改变：' + item['path'])
        rawhash.update(item['path'].encode()); rawhash.update(raw)
    if rawhash.hexdigest() != info['fingerprint']:
        raise ValueError('完整原始输入摘要不符')
    if info['tests'] != marker['tests'] or len(info['classes']) != marker['classes']:
        raise ValueError('证据与推断维度不符')
    with np.load(folder / 'posterior-states.npz', allow_pickle=False) as z:
        states = {k: z[k] for k in z.files}
    if set(states) != {'seed42', 'seed2026'}:
        raise ValueError('随机种子不符')
    for run in marker['runs']:
        s = states['seed' + str(run['seed'])]
        if s.shape != (run['particles'], len(info['classes'])) or not run['trace'] or abs(run['trace'][-1]['beta'] - 1) > 1e-10:
            raise ValueError('粒子数量或采样终止条件不符')
        if not np.isin(s, np.arange(marker['parameters']['points'] + 1)).all():
            raise ValueError('粒子状态越界')
    return folder, marker, info, states


def evaluate_case(job, root, expected):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    start = time.monotonic()
    root = Path(root)
    target = root / 'cases' / job['system'] / job['version']
    marker_path = target / 'complete.json'
    implementation = {str(p.relative_to(ROOT)): digest(p) for p in
                      [Path(__file__), ROOT / 'fp_research/evaluation/group_ranking.py']}
    if marker_path.exists():
        prior = read(marker_path)
        if prior['implementation'] != implementation:
            raise ValueError('本次实验源码已改变，请选择新运行名')
        for n, sha in prior['artifacts'].items():
            if digest(target / n) != sha:
                raise ValueError('本次产物摘要改变')
        return dict(job=job, status='cached', **prior['counts'])
    folder, marker, info, states = validate_archive(job, expected)
    e = evidence_from(folder)
    if e.execution.shape[1] != len(info['classes']) or e.passed.sum() + e.failed.sum() != info['tests']:
        raise ValueError('压缩证据维度不符')
    original = np.concatenate(list(states.values()))
    attempts = [dict(source='archived', particles=len(next(iter(states.values()))),
                     sweeps=marker['attempts'][-1]['sweeps'], difference=group_difference(states))]
    target.mkdir(parents=True, exist_ok=True)
    runs = []
    if attempts[-1]['difference'] > .05:
        last_n = attempts[-1]['particles']
        for particles, sweeps in [(1024, 3), (4096, 4)]:
            if particles < last_n:
                continue
            runs = [infer_joint(e, particles=particles, points=9, sparsity=1.5, seed=s, sweeps=sweeps)
                    for s in (42, 2026)]
            states = {'seed' + str(s): r['states'] for s, r in zip((42, 2026), runs)}
            attempts.append(dict(source='rq3-recomputed', particles=particles, sweeps=sweeps,
                                 difference=group_difference(states)))
            if attempts[-1]['difference'] <= .05:
                break
        np.savez_compressed(target / 'posterior-states.npz', **states)
    stable = attempts[-1]['difference'] <= .05
    final = np.concatenate(list(states.values()))
    # 在所有得分生成之后才读取变异位置，真值不影响采样或候选选择。
    scores = spectrum_scores(e.execution, e.passed, e.failed)
    scores['JBI-FPPD'] = (final > 0).mean(axis=0)
    scores['JBI-FPPD-archived'] = (original > 0).mean(axis=0)
    faults = fault_keys(job['path'])
    candidates = set(sum(info['classes'], []))
    flags = [bool(set(g) & faults) for g in info['classes']]
    header = dict(system=job['system'], stratum=job['stratum'], version=job['version'])
    rows, group_rows = [], []
    f, p = e.execution.T @ e.failed, e.execution.T @ e.passed
    for method in METHODS + ('JBI-FPPD-archived',):
        summary, best, worst = metrics(scores[method], flags)
        summary.update(fault_locations=len(faults), matched_fault_locations=len(faults & candidates),
                       missing_fault_locations=len(faults - candidates), group_stable=int(stable),
                       group_seed_difference=attempts[-1]['difference'], particles_per_seed=len(final) // 2)
        for b in BUDGETS:
            inspected = set().union(*(set(g) for g, r in zip(info['classes'], worst) if r <= b))
            summary[f'fault_locations_at{b}_pct'] = 100 * len(faults & inspected) / len(faults)
        rows.append(dict(**header, method=method, **summary))
        for k, g in enumerate(info['classes']):
            group_rows.append(dict(**header, method=method, group=k, score=float(scores[method][k]),
                best_rank=int(best[k]), worst_rank=int(worst[k]), faulty=int(flags[k]),
                statements=json.dumps(g, ensure_ascii=False), faulty_statements=json.dumps(sorted(set(g) & faults)),
                failed_hits=int(f[k]), passed_hits=int(p[k])))
    write_csv(target / 'case_metrics.csv', rows)
    write_csv(target / 'group_scores.csv', group_rows)
    counts = dict(groups=len(flags), tests=info['tests'], fault_locations=len(faults),
                  matched_fault_locations=len(faults & candidates), faulty_groups=sum(flags),
                  raw_files_verified=len(info['input_files']), recomputed=int(bool(runs)), group_stable=int(stable),
                  group_seed_difference=attempts[-1]['difference'])
    artifacts = ['case_metrics.csv', 'group_scores.csv'] + (['posterior-states.npz'] if runs else [])
    truth_path = Path(job['path']) / (job['version'] + '.mutant.log')
    atomic_json(marker_path, dict(job=job, implementation=implementation, counts=counts, attempts=attempts,
        original_folder=str(folder), original_marker_sha256=digest(folder / 'joint.json'),
        input_fingerprint=info['fingerprint'], truth_sha256=digest(truth_path),
        faults=sorted(faults), missing_faults=sorted(faults - candidates),
        runs=[{k: r[k] for k in ('seed', 'particles', 'trace', 'log_evidence')} for r in runs],
        seconds=time.monotonic() - start, artifacts={n: digest(target / n) for n in artifacts}))
    return dict(job=job, status='completed', **counts)


def pilot(selected, output):
    """每个系统、缺陷层选运行时间最短的一个案例，重建原始证据并重放两种子。"""
    from threadpoolctl import threadpool_limits
    from ..detection.evidence import load_evidence
    threadpool_limits(limits=1)
    chosen = {}
    for job in selected:
        m = read(inference_folder(job) / 'joint.json')
        key = (job['system'], job['stratum'])
        if key not in chosen or m['seconds'] < chosen[key][0]:
            chosen[key] = (m['seconds'], job)
    results = read(output / 'pilot.json') if (output / 'pilot.json').exists() else []
    for _, job in chosen.values():
        if any(r['system'] == job['system'] and r['stratum'] == job['stratum']
               and r['version'] == job['version'] and r['raw_evidence_equal'] and r['both_seed_states_equal']
               for r in results):
            print('PILOT', job['system'], job['stratum'], job['version'], 'PREVIOUSLY VERIFIED', flush=True)
            continue
        folder = inference_folder(job)
        saved = evidence_from(folder)
        fresh, info = load_evidence(job['path'])
        for k in saved.__dataclass_fields__:
            np.testing.assert_array_equal(getattr(saved, k), getattr(fresh, k))
        if info != read(folder / 'evidence.json'):
            raise ValueError('重建分组或原始输入不一致')
        marker = read(folder / 'joint.json')
        pars = dict(marker['parameters'], particles=marker['attempts'][-1]['particles'],
                    sweeps=marker['attempts'][-1]['sweeps'])
        with np.load(folder / 'posterior-states.npz') as z:
            for seed in (42, 2026):
                run = infer_joint(fresh, seed=seed, **pars)
                np.testing.assert_array_equal(run['states'], z['seed' + str(seed)])
        results.append(dict(system=job['system'], stratum=job['stratum'], version=job['version'],
                            raw_evidence_equal=True, both_seed_states_equal=True))
        print('PILOT', job['system'], job['stratum'], job['version'], 'PASS', flush=True)
        atomic_json(output / 'pilot.json', results)


def summarize(output, selected):
    import pandas as pd
    all_metrics, all_groups, inventory = [], [], []
    for j in selected:
        folder = output / 'cases' / j['system'] / j['version']
        if not (folder / 'complete.json').exists():
            inventory.append(dict(**j, status='incomplete'))
            continue
        proof = read(folder / 'complete.json')
        for n, sha in proof['artifacts'].items():
            if digest(folder / n) != sha:
                raise ValueError('汇总文件摘要不符')
        inventory.append(dict(**j, status='completed', **proof['counts']))
        all_metrics.append(pd.read_csv(folder / 'case_metrics.csv'))
        all_groups.append(pd.read_csv(folder / 'group_scores.csv'))
    write_csv(output / 'inventory.csv', inventory)
    if len(all_metrics) != len(selected):
        raise ValueError('有未完成案例，不能生成完整实验汇总')
    frame = pd.concat(all_metrics, ignore_index=True)
    groups = pd.concat(all_groups, ignore_index=True)
    frame.to_csv(output / 'case_metrics.csv', index=False, encoding='utf-8-sig')
    groups.to_csv(output / 'group_scores.csv.gz', index=False, encoding='utf-8-sig', compression='gzip')
    summaries = []
    columns = ['rank', 'exam_pct', 'rank_expected_ties'] + [c for c in frame if c.startswith(('pbl', 'fault_locations_at'))]
    for keys in (['method'], ['stratum', 'method'], ['system', 'method'], ['system', 'stratum', 'method']):
        for identity, data in frame.groupby(keys[0] if len(keys) == 1 else keys, sort=True):
            if not isinstance(identity, tuple):
                identity = (identity,)
            row = dict(system='all', stratum='all', method='', **{})
            row.update(dict(zip(keys, identity)))
            row.update(cases=len(data), eligible_cases=int(data['rank'].notna().sum()),
                       candidate_fault_coverage_pct=float(100 * data.matched_fault_locations.sum() / data.fault_locations.sum()),
                       cases_missing_faults=int((data.missing_fault_locations > 0).sum()),
                       unstable_cases=int((data.group_stable == 0).sum()),
                       median_rank=float(data['rank'].median()))
            row.update({'mean_' + c: float(data[c].mean()) for c in columns})
            for b in BUDGETS:
                row['hit' + str(b)] = int((data['rank'] <= b).sum())
            summaries.append(row)
    table = pd.DataFrame(summaries)
    table.to_csv(output / 'summary.csv', index=False, encoding='utf-8-sig')
    atomic_json(output / 'summary.json', dict(cases=len(selected), rows=len(frame), groups_rows=len(groups),
        unstable_cases=int((frame[frame.method == 'JBI-FPPD'].group_stable == 0).sum()),
        artifacts={n: digest(output / n) for n in ('case_metrics.csv', 'group_scores.csv.gz', 'summary.csv', 'inventory.csv')}))
    return frame, table


def report(output, selected):
    import pandas as pd
    table = pd.read_csv(output / 'summary.csv', dtype={'stratum': str})
    overall = table[(table.system == 'all') & (table.stratum == 'all')]
    lines = ['# RQ3：语句组故障假设定位实验', '',
             f'运行案例：{len(selected)}。六系统单缺陷，以及银行账户、电梯、邮件、考试数据库的双、三缺陷；图处理与压缩多缺陷未运行。', '',
             '所有方法使用原始测试结果及相同覆盖等价语句组；不修正配置报告。JBI-FPPD以粒子中该组取正值的比例排名。',
             '六个比较公式为Ochiai、Tarantula、Op2、Barinel、Dstar（指数2）、Jaccard；Dstar零分母记正无穷，避免有限哨兵值改变排名。', '',
             '主结果采用最坏并列名次。PBL(b)只计最坏名次不超过b的真实故障组，另附随机并列顺序下的期望指标；不依据真值破除并列。均值按案例等量平均。',
             'Rank为首个故障组名次，EXAM分母为本案例候选组数。PBL按故障组计数；同组多个缺陷只算一组。另报全部真实缺陷位置的预算召回，未进入候选的缺陷也计入其分母。', '',
             '已有归档逐文件核验输入和结果摘要；采样函数与证据构建函数通过版本历史核对。各系统、缺陷层另选一个案例从原始覆盖重新构建并重放两个随机种子。',
             '原识别流程只核验配置风险稳定性。本实验另检查两种子组后验概率最大差是否不超过0.05；超出时按1024/3、4096/4（粒子数/更新轮数）增加计算量。达到上限仍不满足者保留分数并标明，不能视为后验已收敛。JBI-FPPD-archived为增加计算量前的原粒子结果。', '',
             '|方法|案例数|平均Rank↓|平均EXAM(%)↓|PBL@1(%)↑|PBL@3(%)↑|PBL@5(%)↑|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in overall.itertuples():
        lines.append(f'|{row.method}|{row.cases}|{row.mean_rank:.4f}|{row.mean_exam_pct:.4f}|{row.mean_pbl1_pct:.4f}|{row.mean_pbl3_pct:.4f}|{row.mean_pbl5_pct:.4f}|')
    lines += ['', '分系统、分缺陷数的完整结果见summary.csv；逐案例见case_metrics.csv；逐组见group_scores.csv.gz。', '',
              '论文当前数据表为823个版本，且包含暂缓系统的多缺陷；实际目录范围为1054个案例。两者不是同一清单，不能直接套用该表分母。本次未根据性能筛除案例。',
              '本轮使用当前Windows工作站与已有原始测试覆盖，未在稿件所述Linux服务器上重放系统测试；环境信息、源码摘要及复现命令见manifest.json。', '',
              '当前结果说明组级排名能力，不证明组内每条语句均含错，也不直接等同语句级或修正报告后的VarCop定位效果。', '',
              '复现：python -m fp_research rq3 --system all --stratum all --run-name ' + output.name + ' --workers 6',
              '独立核验：python -m fp_research.evaluation.verify_groups --output "' + str(output) + '"', '']
    (output / 'RQ3实验报告.md').write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', default='all', choices=['all', *SYSTEMS])
    parser.add_argument('--stratum', default='all', choices=['all', '1', '2', '3'])
    parser.add_argument('--version')
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--stage', choices=['all', 'pilot', 'run', 'summary'], default='all')
    args = parser.parse_args(argv)
    validate_run_name(args.run_name)
    selected = jobs(args.system, args.stratum, args.version)
    output = ROOT / 'experimental_results/rq3_group_localization' / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    sources = source_proof()
    expected = {k: v['archived_sha256'] for k, v in sources.items()}
    manifest = dict(jobs=selected, sources=sources, seeds=[42, 2026], methods=list(METHODS),
        group_difference_tolerance=.05, refinement=[[1024, 3], [4096, 4]], budgets=list(BUDGETS),
        ties='worst; expected random tie order also reported', truth_for_evaluation_only=True,
        environment=dict(platform=platform.platform(), python=platform.python_version(), logical_cpus=os.cpu_count()),
        original_tests_reexecuted=False, original_coverage_reused=True)
    if (output / 'manifest.json').exists() and read(output / 'manifest.json') != manifest:
        raise ValueError('运行清单或协议改变，请更换运行名')
    atomic_json(output / 'manifest.json', manifest)
    if args.stage in {'all', 'pilot'}:
        pilot(selected, output)
    if args.stage in {'all', 'run'}:
        results, errors = [], []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(evaluate_case, j, output, expected): j for j in selected}
            for i, future in enumerate(as_completed(futures), 1):
                j = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(i, '/', len(selected), j['system'], j['version'], result['status'],
                          'group_diff', round(result['group_seed_difference'], 5), flush=True)
                except Exception as error:
                    errors.append(dict(job=j, error=repr(error)))
                    print('ERROR', j['system'], j['version'], repr(error), flush=True)
                atomic_json(output / 'progress.json', dict(completed=len(results), total=len(selected), errors=errors))
        if errors:
            raise RuntimeError('有失败案例，保留原因并重跑，不能作为完整实验')
    if args.stage in {'all', 'run', 'summary'}:
        summarize(output, selected)
        report(output, selected)
        print('RESULT', output, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
