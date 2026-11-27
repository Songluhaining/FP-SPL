"""独立核对分场景RQ3；不调用评分、排名或汇总的被测函数。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ..io import read, digest, atomic_json


def verify(output):
    output = Path(output)
    protocol = read(output / 'protocol.json')
    expected_methods = {'JBI-FPPD', 'Barinel', 'Dstar', 'Ochiai', 'Op2', 'Tarantula'}
    assert set(protocol['methods']) == expected_methods
    assert protocol['budgets'] == [1, 3, 5, 10] and protocol['dstar_exponent'] == 2
    source = Path(protocol['source'])
    assert digest(source / 'verification.json') == protocol['source_verification_sha256']
    for name, sha in read(source / 'verification.json')['artifacts'].items():
        assert digest(source / name) == sha
    single, multiple = pd.read_csv(output / 'single_cases.csv'), pd.read_csv(output / 'multiple_cases.csv')
    assert {'rank', 'exam_pct'} <= set(single) and not any(c.startswith('pbl') for c in single)
    assert {'pbl1_pct', 'pbl3_pct', 'pbl5_pct', 'pbl10_pct'} <= set(multiple)
    assert not {'rank', 'exam_pct'} & set(multiple)
    jobs = {(j['system'], j['version']): j for j in protocol['jobs']}
    assert len(jobs) == len(protocol['jobs'])
    assert all(j['stratum'] == 1 for j in jobs.values() if j['system'] in {'gpl', 'zipme'})
    cohorts = (single, multiple)
    for frame, values in zip(cohorts, ({1}, {2, 3})):
        assert set(frame.stratum) <= values
        assert set(frame.method) == expected_methods
        assert not frame.duplicated(['system', 'version', 'method']).any()
        actual = set(zip(frame.system, frame.version))
        expected = {k for k, j in jobs.items() if j['stratum'] in values}
        assert actual == expected and len(frame) == len(expected) * len(expected_methods)
    group_rows = pd.read_csv(output / 'group_rankings.csv.gz')
    assert set(group_rows.method) == expected_methods
    assert not group_rows.duplicated(['system', 'version', 'method', 'group']).any()
    grouped = dict(tuple(group_rows.groupby(['system', 'version'], sort=False)))
    assert set(grouped) == set(jobs)
    old_groups = pd.read_csv(source / 'group_scores.csv.gz')
    old_groups = old_groups[old_groups.method == 'JBI-FPPD']
    old_groups = dict(tuple(old_groups.groupby(['system', 'version'], sort=False)))
    bound = read(output / 'source_bindings.json')
    assert {(r['system'], r['version']) for r in bound} == set(jobs)
    for item in bound:
        assert digest(Path(item['evidence'])) == item['evidence_sha256']
        key = item['system'], item['version']
        assert digest(source / 'cases' / key[0] / key[1] / 'complete.json') == item['source_proof_sha256']
    checked = 0
    for key, local in grouped.items():
        job = jobs[key]
        frame = single if job['stratum'] == 1 else multiple
        case = frame[(frame.system == key[0]) & (frame.version == key[1])].set_index('method')
        reference = old_groups[key].sort_values('group')
        assert local.groupby('method').size().nunique() == 1
        for method, g in local.groupby('method'):
            g = g.sort_values('group')
            np.testing.assert_array_equal(g.group, reference.group)
            np.testing.assert_array_equal(g.faulty, reference.faulty)
            np.testing.assert_array_equal(g.failed_hits, reference.failed_hits)
            np.testing.assert_array_equal(g.passed_hits, reference.passed_hits)
            assert g.statements.to_list() == reference.statements.to_list()
            s = g.score.to_numpy()
            if method == 'JBI-FPPD':
                np.testing.assert_allclose(s, reference.score, atol=1e-15, rtol=0)
            else:
                f, p = g.failed_hits.to_numpy(), g.passed_hits.to_numpy()
                assert g.total_failed_tests.nunique() == g.total_passed_tests.nunique() == 1
                tf, tp = int(g.total_failed_tests.iloc[0]), int(g.total_passed_tests.iloc[0])
                if method == 'Barinel': v = f / (f + p)
                elif method == 'Dstar':
                    d = p + tf - f
                    v = np.full(len(f), np.inf)
                    np.divide(f * f, d, out=v, where=d != 0)
                elif method == 'Ochiai': v = f / np.sqrt(tf * (f + p))
                elif method == 'Op2': v = f - p / (tp + 1)
                else: v = (f / tf) / ((f / tf) + p / tp) if tp else np.ones(len(f))
                np.testing.assert_allclose(s, v, atol=1e-12, rtol=1e-12)
            ranks = np.array([np.count_nonzero(s >= x) for x in s])
            np.testing.assert_array_equal(ranks, g.worst_rank)
            np.testing.assert_array_equal([1 + np.count_nonzero(s > x) for x in s], g.best_rank)
            y = g.faulty.to_numpy().astype(bool)
            assert y.any() and len(g) == case.loc[method, 'groups']
            if job['stratum'] == 1:
                rank = int(np.min(ranks[y]))
                assert rank == case.loc[method, 'rank']
                assert np.isclose(100 * rank / len(g), case.loc[method, 'exam_pct'], atol=1e-10)
            else:
                for b in (1, 3, 5, 10):
                    value = 100 * np.count_nonzero(y & (ranks <= b)) / np.count_nonzero(y)
                    assert np.isclose(value, case.loc[method, f'pbl{b}_pct'], atol=1e-10)
            checked += 1
        np.testing.assert_array_equal(local[local.method == 'Barinel'].sort_values('group').worst_rank,
                                      local[local.method == 'Tarantula'].sort_values('group').worst_rank)
    summaries = [('single_summary.csv', single, ['rank', 'exam_pct'], '单缺陷_语句组定位比较.csv'),
                 ('multiple_summary.csv', multiple, ['pbl1_pct', 'pbl3_pct', 'pbl5_pct', 'pbl10_pct'], '多缺陷_语句组定位比较.csv')]
    for name, frame, columns, chinese in summaries:
        table = pd.read_csv(output / name)
        expected_keys = {(system, method) for system in set(frame.system) | {'all'} for method in expected_methods}
        assert set(zip(table.system, table.method)) == expected_keys
        assert not table.duplicated(['system', 'method']).any()
        visible = pd.read_csv(output / chinese)
        assert len(visible) == len(table)
        for c in ['cases'] + ['mean_' + c for c in columns]:
            np.testing.assert_allclose(table[c], visible.iloc[:, list(table.columns).index(c)], atol=1e-10)
        for r in table.to_dict('records'):
            part = frame[frame.method == r['method']]
            if r['system'] != 'all': part = part[part.system == r['system']]
            assert len(part) == r['cases']
            for c in columns:
                assert np.isclose(sum(part[c]) / len(part), r['mean_' + c], atol=1e-10)
    artifacts = ['protocol.json', 'source_bindings.json', 'single_cases.csv', 'multiple_cases.csv',
                 'group_rankings.csv.gz', 'single_summary.csv', 'multiple_summary.csv',
                 '单缺陷_语句组定位比较.csv', '多缺陷_语句组定位比较.csv', 'rq3_single.tex', 'rq3_multiple.tex', 'RQ3分场景实验报告.md']
    result = dict(status='passed', cases=len(jobs), single_cases=len(single) // 6,
                  multiple_cases=len(multiple) // 6, methods=6, checked_case_method_rows=checked,
                  group_method_rows=len(group_rows), no_missing_or_duplicate_cases=True,
                  single_rank_exam_only=True, multiple_pbl_only=True,
                  spectrum_scores_independently_checked=True, pooled_multiple_by_case=True,
                  artifacts={n: digest(output / n) for n in artifacts})
    atomic_json(output / 'verification.json', result)
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    verify(parser.parse_args().output)


if __name__ == '__main__':
    main()
