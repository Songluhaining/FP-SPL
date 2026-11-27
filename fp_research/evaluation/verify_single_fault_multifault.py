"""独立统计旧版多缺陷实验，并将两种方法导出到不同目录。"""
import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..data.coverage import read_version
from ..io import read, digest, atomic_json


def independent_scores(records):
    """以伽马函数及逐配置求和独立核对旧模型，不调用其推断函数。"""
    failing = [r for r in records if r.failed_tests]
    common = set(failing[0].present)
    for r in failing[1:]: common &= r.present
    if not common: return None
    candidates = sorted(common)
    sizes = Counter(k[0].split('.')[0] for k in candidates)
    total_f = sum(r.failed_tests for r in records)
    total_p = sum(r.passed_tests for r in records)
    eps = 1 / (total_f + total_p + 1)
    logs = []
    for key in candidates:
        hit_f = sum(r.failed_hits.get(key, 0) for r in records)
        hit_p = sum(r.passed_hits.get(key, 0) for r in records)
        a, b = hit_f + .5, hit_p + .5
        integral = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b) - math.log(math.pi)
        logs.append(integral + (total_f - hit_f) * math.log(eps)
                    + (total_p - hit_p) * math.log1p(-eps) - math.log(sizes[key[0].split('.')[0]]))
    weights = np.exp(np.asarray(logs) - max(logs)); weights /= weights.sum()
    return {r.configuration: sum(w for key, w in zip(candidates, weights) if key in r.present)
            for r in records if r.failed_tests == 0}


def counts(frame, prediction):
    y, p = frame.label.to_numpy(), frame[prediction].to_numpy()
    tp, fp, tn, fn = [int(((y == a) & (p == b)).sum()) for a, b in ((1, 1), (0, 1), (0, 0), (1, 0))]
    return dict(n=len(frame), positives=int(y.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
        accuracy=(tp + tn) / len(frame) if len(frame) else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)


def verify(output):
    output = Path(output).resolve()
    done, manifest = read(output / 'completion.json'), read(output / 'manifest.json')
    for name, sha in done['artifacts'].items(): assert digest(output / name) == sha, name
    old = pd.read_csv(output / 'legacy_predictions.csv')
    joint = pd.read_csv(output / 'joint_reference_predictions.csv')
    keys = ['system', 'version', 'configuration']
    assert not old.duplicated(keys).any() and not joint.duplicated(keys).any()
    match = old.merge(joint, on=keys, suffixes=('_old', '_joint'), validate='one_to_one')
    assert len(match) == len(old) == len(joint)
    assert (match.label_old == match.label_joint).all()
    assert (match.stratum_old == match.stratum_joint).all()
    for r in pd.read_csv(output / 'comparison_all_candidates.csv').itertuples():
        data = old if r.method.startswith('legacy') else joint
        data = data[(data.system == r.system) & (data.stratum == r.stratum)]
        valid = data[data.score.notna()]
        actual = counts(valid, 'prediction')
        assert r.n == len(data) and r.scored == len(valid)
        for col in ('tp', 'fp', 'tn', 'fn'): assert getattr(r, col) == actual[col]
        if len(valid): assert np.isclose(r.accuracy, actual['accuracy'])
    assert (old.loc[old.score.notna(), 'prediction'] == (old.loc[old.score.notna(), 'score'] >= .5).astype(int)).all()
    # 每个系统和缺陷层的第一个案例独立复算；包括缺少共同候选的处理。
    checked, seen = [], set()
    case_sha = {}
    for job in manifest['jobs']:
        proof_path = output / 'cases' / job['system'] / job['version'] / 'complete.json'
        case_sha[str(proof_path.relative_to(output))] = digest(proof_path)
        proof = read(proof_path)
        rows = old[(old.system == job['system']) & (old.version == job['version'])]
        assert len(rows) == proof['passing']
        assert set(rows.configuration) == {r['configuration'] for r in proof['predictions']}
        signature = job['system'], job['stratum']
        if signature in seen: continue
        seen.add(signature)
        raw = Path(job['path'])
        for name, sha in proof['inputs'].items(): assert digest(raw / name) == sha
        expected = independent_scores(read_version(raw))
        if expected is None:
            assert rows.score.isna().all()
            error = None
        else:
            values = rows.configuration.map(expected)
            np.testing.assert_allclose(values, rows.score, rtol=1e-10, atol=1e-10)
            error = float(np.max(np.abs(values - rows.score)))
        checked.append(dict(system=job['system'], stratum=job['stratum'], version=job['version'],
                            max_score_difference=error))
    multi_old, multi_joint = old[old.stratum > 1].copy(), joint[joint.stratum > 1].copy()
    final = output / 'verified'
    legacy_dir, joint_dir = final / 'legacy_single_fault', final / 'current_joint'
    legacy_dir.mkdir(parents=True, exist_ok=True); joint_dir.mkdir(parents=True, exist_ok=True)
    legacy_cols = keys + ['stratum', 'label', 'score', 'prediction', 'status', 'candidates', 'leading']
    multi_old[legacy_cols].to_csv(legacy_dir / 'predictions.csv', index=False, encoding='utf-8-sig')
    multi_joint.to_csv(joint_dir / 'predictions.csv', index=False, encoding='utf-8-sig')
    combined = []
    for name, data, folder in [('legacy_single_fault', multi_old, legacy_dir), ('current_joint', multi_joint, joint_dir)]:
        summary = []
        scopes = [('all_multifault', data)]
        scopes += [(f'{s}_{k}', p) for (s, k), p in data.groupby(['system', 'stratum'])]
        for scope, part in scopes:
            scored = part[part.score.notna()]
            row = dict(method=name, scope=scope, cases=part.version.groupby(part.system).nunique().sum(),
                candidates=len(part), scored=len(scored), insufficient=len(part) - len(scored),
                **counts(scored, 'prediction'))
            summary.append(row); combined.append(row)
        pd.DataFrame(summary).to_csv(folder / 'metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(combined).to_csv(final / 'comparison.csv', index=False, encoding='utf-8-sig')
    artifacts = {str(p.relative_to(output)): digest(p) for p in final.rglob('*.csv')}
    atomic_json(output / 'verification.json', dict(status='passed', cases=done['cases'],
        configurations=len(old), multifault_cases=done['multifault_cases'],
        multifault_configurations=len(multi_old), insufficient=int(multi_old.score.isna().sum()),
        independently_recomputed=checked, case_sha256=case_sha, artifacts=artifacts,
        implementation_sha256=digest(Path(__file__)), completion_sha256=digest(output / 'completion.json')))
    print('VERIFIED', done['cases'], len(old), 'MULTIFAULT', len(multi_old), 'MISSING', int(multi_old.score.isna().sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args().output)
