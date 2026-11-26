"""独立核验RQ3：从逐组分数重新计算排名、预算指标和汇总，不调用被测评价函数。"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import atomic_json, digest, read


def close(a, b):
    if a is None or pd.isna(a):
        if b is not None and not pd.isna(b):
            raise AssertionError((a, b))
    elif not np.isclose(a, b, atol=1e-10, rtol=1e-12):
        raise AssertionError((a, b))


def independently_measure(group):
    scores = group.score.to_numpy()
    faulty = group.faulty.to_numpy().astype(bool)
    best = np.array([1 + sum(x > v for x in scores) for v in scores])
    worst = np.array([sum(x >= v for x in scores) for v in scores])
    np.testing.assert_array_equal(best, group.best_rank)
    np.testing.assert_array_equal(worst, group.worst_rank)
    total = int(faulty.sum())
    rank = int(min(worst[faulty])) if total else None
    value = dict(rank=rank, exam_pct=100 * rank / len(scores) if rank else None,
                 groups=len(scores), faulty_groups=total)
    if total:
        top = max(scores[faulty])
        value['rank_expected_ties'] = sum(scores > top) + (sum(scores == top) + 1) / (sum((scores == top) & faulty) + 1)
    else:
        value['rank_expected_ties'] = None
    for b in (1, 3, 5, 10):
        value[f'pbl{b}_pct'] = 100 * sum(faulty & (worst <= b)) / total if total else None
        probabilities = [min(1, max(0, (b - x + 1) / (y - x + 1))) for x, y in zip(best, worst)]
        value[f'pbl{b}_expected_pct'] = 100 * np.dot(probabilities, faulty) / total if total else None
    for pct in (1, 5, 10):
        b = max(1, int(np.ceil(len(scores) * pct / 100)))
        value[f'pbl_at_{pct}pct_pct'] = 100 * sum(faulty & (worst <= b)) / total if total else None
    return value


def verify(output):
    output = Path(output)
    manifest = read(output / 'manifest.json')
    methods = set(manifest['methods']) | {'JBI-FPPD-archived'}
    jobs = manifest['jobs']
    identities = {(j['system'], j['version']) for j in jobs}
    if len(identities) != len(jobs):
        raise AssertionError('重复案例')
    cases = pd.read_csv(output / 'case_metrics.csv')
    groups = pd.read_csv(output / 'group_scores.csv.gz')
    inventory = pd.read_csv(output / 'inventory.csv')
    assert len(inventory) == len(jobs) and (inventory.status == 'completed').all()
    assert not cases.duplicated(['system', 'version', 'method']).any()
    assert not groups.duplicated(['system', 'version', 'method', 'group']).any()
    assert set(zip(cases.system, cases.version)) == identities
    assert len(cases) == len(jobs) * len(methods)
    by_case = dict(tuple(groups.groupby(['system', 'version'], sort=False)))
    evaluated = 0
    for job in jobs:
        key = job['system'], job['version']
        local = by_case[key]
        assert set(local.method) == methods
        counts = local.groupby('method').size()
        assert counts.nunique() == 1
        # 在固定总通过/失败数时，这两种公式对相同失败/通过比例必须给出相同排序。
        np.testing.assert_array_equal(
            local[local.method == 'Tarantula'].sort_values('group').worst_rank,
            local[local.method == 'Barinel'].sort_values('group').worst_rank)
        folder = output / 'cases' / job['system'] / job['version']
        proof = read(folder / 'complete.json')
        for n, sha in proof['artifacts'].items():
            assert digest(folder / n) == sha
        original = Path(proof['original_folder'])
        assert digest(original / 'joint.json') == proof['original_marker_sha256']
        truth_file = Path(job['path']) / (job['version'] + '.mutant.log')
        assert digest(truth_file) == proof['truth_sha256']
        faults = set()
        for line in truth_file.read_text(encoding='utf8').splitlines():
            if line.strip():
                l, n, _ = line.split(':', 2)
                faults.add(l.rsplit('.', 1)[0] + ':' + str(int(n)))
        assert faults == set(proof['faults'])
        primary = local[local.method == 'JBI-FPPD'].sort_values('group')
        for row in primary.itertuples():
            assert bool(row.faulty) == bool(set(json.loads(row.statements)) & faults)
        selected_states = folder / 'posterior-states.npz'
        if not selected_states.exists():
            selected_states = original / 'posterior-states.npz'
        with np.load(selected_states) as z:
            particles = np.concatenate([z['seed42'], z['seed2026']])
            difference = float(np.max(np.abs((z['seed42'] > 0).mean(axis=0) - (z['seed2026'] > 0).mean(axis=0))))
        close(difference, proof['counts']['group_seed_difference'])
        assert int(difference <= .05) == proof['counts']['group_stable']
        np.testing.assert_allclose((particles > 0).mean(axis=0), primary.score, atol=1e-15)
        with np.load(original / 'posterior-states.npz') as z:
            archived_particles = np.concatenate([z['seed42'], z['seed2026']])
        archived_scores = local[local.method == 'JBI-FPPD-archived'].sort_values('group').score
        np.testing.assert_allclose((archived_particles > 0).mean(axis=0), archived_scores, atol=1e-15)
        with np.load(original / 'evidence.npz') as e:
            hits_f = e['execution'].T @ e['failed']
            hits_p = e['execution'].T @ e['passed']
            total_f, total_p = float(e['failed'].sum()), float(e['passed'].sum())
        np.testing.assert_array_equal(hits_f, primary.failed_hits)
        np.testing.assert_array_equal(hits_p, primary.passed_hits)
        for method, g in local.groupby('method'):
            g = g.sort_values('group')
            r = cases[(cases.system == key[0]) & (cases.version == key[1]) & (cases.method == method)].iloc[0]
            if method not in {'JBI-FPPD', 'JBI-FPPD-archived'}:
                calculated = []
                for f, p in zip(hits_f, hits_p):
                    if method == 'Ochiai': value = f / (total_f * (f + p)) ** .5
                    elif method == 'Tarantula': value = (f / total_f) / (f / total_f + p / total_p) if total_p else 1.
                    elif method == 'Op2': value = f - p / (total_p + 1)
                    elif method == 'Barinel': value = f / (f + p)
                    elif method == 'Dstar2': value = f * f / (p + total_f - f) if p + total_f - f else np.inf
                    elif method == 'Jaccard': value = f / (total_f + p)
                    calculated.append(value)
                np.testing.assert_allclose(calculated, g.score, rtol=1e-12, atol=1e-12)
            for name, value in independently_measure(g).items():
                close(value, r[name])
            for b in (1, 3, 5, 10):
                inspected = set()
                for row in g[g.worst_rank <= b].itertuples():
                    inspected.update(json.loads(row.statements))
                close(100 * len(faults & inspected) / len(faults), r[f'fault_locations_at{b}_pct'])
            evaluated += 1
    summaries = pd.read_csv(output / 'summary.csv', dtype={'stratum': str})
    for row in summaries.to_dict('records'):
        part = cases[cases.method == row['method']]
        if row['system'] != 'all': part = part[part.system == row['system']]
        if row['stratum'] != 'all': part = part[part.stratum == int(row['stratum'])]
        assert len(part) == row['cases']
        assert int(part['rank'].notna().sum()) == row['eligible_cases']
        assert int((part.missing_fault_locations > 0).sum()) == row['cases_missing_faults']
        assert int((part.group_stable == 0).sum()) == row['unstable_cases']
        close(100 * part.matched_fault_locations.sum() / part.fault_locations.sum(),
              row['candidate_fault_coverage_pct'])
        for col in summaries.columns:
            if col.startswith('mean_'):
                close(part[col[5:]].mean(), row[col])
        close(part['rank'].median(), row['median_rank'])
        for b in (1, 3, 5, 10):
            assert int((part['rank'] <= b).sum()) == row['hit' + str(b)]
    result = dict(status='passed', cases=len(jobs), methods=len(methods), case_method_rows=evaluated,
                  group_method_rows=len(groups), missing_cases=0, duplicated_cases=0,
                  denominators_equal=True, truth_used_only_for_evaluation=True,
                  tie_rank_and_pbl_rebuilt=True, scores_verified_against_particles_and_coverage=True,
                  aggregate_tables_rebuilt=True,
                  artifacts={n: digest(output / n) for n in ['manifest.json', 'inventory.csv', 'case_metrics.csv', 'group_scores.csv.gz', 'summary.csv']})
    atomic_json(output / 'verification.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    verify(parser.parse_args().output)


if __name__ == '__main__':
    main()
