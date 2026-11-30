"""新增GPL双、三缺陷的只读清单及当前联合方法批量运行。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import traceback
from ..config import ROOT, datasets, LOCATIONS
from ..data.catalog import select_jobs
from ..data.inventory import records
from ..detection import runner
from ..io import read, digest, atomic_json

RUN_NAME = 'gpl-multi-20261130'
OUTPUT = ROOT / 'experimental_results/gpl_multifault/20261130'


def jobs():
    return select_jobs(datasets(), 'gpl', '2') + select_jobs(datasets(), 'gpl', '3')


def initialize():
    selected = jobs()
    manifest = dict(jobs=selected, run_name=RUN_NAME, threshold=.5, seeds=list(runner.SEEDS),
        parameters=runner.PARAMETERS, joint_source=runner.code_hash(),
        entry_sha256=digest(Path(__file__)), locations_sha256=digest(LOCATIONS),
        reports={j['version']: digest(Path(j['path'])/'config.report.csv.done') for j in selected},
        deferred=['zipme'], protocol='Current joint model per case; no fault count or evaluation labels passed into inference.')
    target = OUTPUT / 'manifest.json'
    if target.exists(): assert read(target) == manifest, '清单或源码改变，请使用新的实验版本'
    else: atomic_json(target, manifest)
    return manifest


def one_joint(job):
    began = time.monotonic()
    result = dict(system='gpl', stratum=job['stratum'], version=job['version'], candidates=job['candidates'])
    previous = runner.SCENARIO
    runner.SCENARIO = 'manual_joint_detection/' + RUN_NAME
    try:
        message = runner.fit(job)
        folder = runner.folder(job)
        proof = read(folder/'joint.json')
        result.update(status='complete', stable=proof['stable'], output=str(folder), message=message,
            marker_sha256=digest(folder/'joint.json'), evidence_sha256=digest(folder/'evidence.json'),
            predictions_sha256=digest(folder/'joint.csv'), particles=proof['attempts'][-1]['particles'],
            group_count=proof['classes'], test_executions=proof['tests'])
    except Exception as exc:
        result.update(status='failed', error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc())
    finally:
        runner.SCENARIO = previous
    result['seconds'] = time.monotonic() - began
    atomic_json(OUTPUT/'joint_receipts'/f"{job['version']}.json", result)
    return result


def run_joint(workers):
    selected = initialize()['jobs']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(one_joint, j): j for j in selected}
        for i, task in enumerate(as_completed(tasks), 1):
            r = task.result(); print(i, '/', len(selected), r['version'], r['status'],
                                     round(r['seconds'], 2), r.get('stable'), flush=True)
    failed = [j for j in selected if read(OUTPUT/'joint_receipts'/f"{j['version']}.json")['status'] != 'complete']
    for j in failed: print('RETRY', one_joint(j), flush=True)
    failures = [j['version'] for j in selected if read(OUTPUT/'joint_receipts'/f"{j['version']}.json")['status'] != 'complete']
    if failures: raise RuntimeError('未完成案例: ' + ','.join(failures))
    atomic_json(OUTPUT/'joint-completion.json', dict(cases=len(selected), candidates=sum(j['candidates'] for j in selected),
        receipts={j['version']: digest(OUTPUT/'joint_receipts'/f"{j['version']}.json") for j in selected}))
    print('JOINT COMPLETE', len(selected), flush=True)


def inventory():
    selected = initialize()['jobs']
    results = []
    for i, j in enumerate(selected, 1):
        rows = list(records(Path(j['path'])))
        bad = [r['configuration'] for r in rows if not (r['coverage_agrees'] and r['source'] and r['test_source'])]
        result = dict(version=j['version'], stratum=j['stratum'], configurations=len(rows),
            passing=sum(r['outcome']=='passed' for r in rows), failures=sum(r['outcome']=='failed' for r in rows),
            executions=sum(len(r['tests']['passed'])+len(r['tests']['failed']) for r in rows), invalid=bad)
        atomic_json(OUTPUT/'inventory'/f"{j['version']}.json", result)
        results.append(result)
        if i % 25 == 0: print('INVENTORY', i, '/', len(selected), flush=True)
    atomic_json(OUTPUT/'inventory.json', dict(cases=results, invalid_cases=sum(bool(r['invalid']) for r in results)))
    if any(r['invalid'] for r in results): raise RuntimeError('清单存在不完整案例，见inventory.json')
    print('INVENTORY COMPLETE', len(results), sum(r['executions'] for r in results), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['inventory', 'joint'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    inventory() if args.stage == 'inventory' else run_joint(args.workers)
