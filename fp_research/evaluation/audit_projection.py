"""审计定位与分类：独立复算风险、同粒子比较、源码标记真值及类别分布。"""
import argparse
from collections import Counter
from pathlib import Path
import re
import numpy as np
import pandas as pd

from ..config import ROOT
from ..io import atomic_json, digest, read

MAPPING = re.compile(r'//__feature_mapping__\s*\[([^\]]+)\]\s*\[(\d+)\s*:\s*(\d+)\]')


def independent_risk(states, membership):
    """将取正值的组集合逐粒子投影至配置；不调用生产风险函数。"""
    active, counts = np.unique(np.asarray(states) > 0, axis=0, return_counts=True)
    result = np.zeros(len(membership))
    for chosen, n in zip(active, counts):
        result += n * (1 - np.prod(1 - membership[:, chosen], axis=1))
    return result / len(states)


def classification(y, prediction):
    y, p = np.asarray(y, dtype=int), np.asarray(prediction, dtype=int)
    tp, fp = int(np.sum((y == 1) & (p == 1))), int(np.sum((y == 0) & (p == 1)))
    fn, tn = int(np.sum((y == 1) & (p == 0))), int(np.sum((y == 0) & (p == 0)))
    return dict(n=len(y), positives=int(y.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
                acc=(tp + tn) / len(y), f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                recall=tp / (tp + fn) if tp + fn else None,
                precision=tp / (tp + fp) if tp + fp else None,
                balanced_acc=((tp / (tp + fn) + tn / (tn + fp)) / 2) if tp + fn and tn + fp else None)


def mapped_ranges(src, classname, cache):
    key = str(src), classname
    if key in cache:
        return cache[key]
    outer = classname.split('$')[0]
    direct = src.joinpath(*outer.split('.')).with_suffix('.java')
    paths = [direct] if direct.exists() else list(src.rglob(outer.split('.')[-1] + '.java'))
    if len(paths) > 1:
        value = None
    elif not paths:
        value = []
    else:
        text = paths[0].read_text(encoding='utf-8-sig', errors='strict')
        value = [(f.strip(), int(a), int(b)) for f, a, b in MAPPING.findall(text)]
        if not value:
            value = None
    cache[key] = value
    return value


def source_truth(job, configurations, passing, faults):
    """用已生成源码的特征方法范围核对包含关系；无法映射者保留未知。"""
    cache = {}
    parsed = [(key, key.split('.', 1)[0], key.split('.', 1)[1].rsplit(':', 1)[0],
               int(key.rsplit(':', 1)[1])) for key in faults]
    calibrated = {}
    for key, feature, classname, line in parsed:
        found = False
        for name, is_passing in zip(configurations, passing):
            if is_passing:
                continue
            ranges = mapped_ranges(Path(job['path']) / 'variants' / name / 'src', classname, cache)
            if ranges is not None and any(f == feature and a <= line <= b for f, a, b in ranges):
                found = True
                break
        calibrated[key] = found
    labels, detail = {}, []
    for name, is_passing in zip(configurations, passing):
        if not is_passing:
            continue
        statuses = []
        for key, feature, classname, line in parsed:
            ranges = mapped_ranges(Path(job['path']) / 'variants' / name / 'src', classname, cache)
            status = None if not calibrated[key] or ranges is None else int(
                any(f == feature and a <= line <= b for f, a, b in ranges))
            statuses.append(status)
            detail.append(dict(system=job['system'], version=job['version'], configuration=name,
                               fault=key, source_mapping_calibrated=int(calibrated[key]), source_site_present=status))
        labels[name] = 1 if 1 in statuses else 0 if all(s == 0 for s in statuses) else None
    return labels, detail


def audit(source, output):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('请使用新的审计目录，保留历史结果')
    output.mkdir(parents=True)
    verified = read(source / 'verification.json')
    assert verified['status'] == 'passed'
    for name, sha in verified['artifacts'].items():
        assert digest(source / name) == sha
    jobs = read(source / 'manifest.json')['jobs']
    old = pd.read_csv(ROOT / 'experimental_results/statement_localization/fp_predictions.csv')
    assert not old.duplicated(['system', 'version', 'configuration', 'method']).any()
    old_cases = dict(tuple(old.groupby(['system', 'version'], sort=False)))
    groups = pd.read_csv(source / 'group_scores.csv.gz')
    groups = groups[groups.method == 'JBI-FPPD']
    groups_by_case = dict(tuple(groups.groupby(['system', 'version'], sort=False)))
    cases, configs, source_detail, boundaries, identities = [], [], [], [], []
    for i, job in enumerate(jobs, 1):
        key = job['system'], job['version']
        folder = source / 'cases' / key[0] / key[1]
        proof = read(folder / 'complete.json')
        origin = Path(proof['original_folder'])
        marker = read(origin / 'joint.json')
        assert digest(origin / 'joint.json') == proof['original_marker_sha256']
        for n in ('evidence.npz', 'evidence.json', 'joint.csv', 'posterior-states.npz'):
            assert digest(origin / n) == marker['artifacts'][n]
        info = read(origin / 'evidence.json')
        with np.load(origin / 'evidence.npz', allow_pickle=False) as e:
            membership = e['membership']
            mass = e['class_mass']
        chosen = np.asarray(info['passing'], dtype=bool)
        names = np.asarray(info['configurations'])[chosen]
        reference = old_cases[key]
        yframe = reference[reference.method == 'joint'].set_index('configuration').loc[names]
        y = yframe.label.to_numpy(dtype=int)
        group = groups_by_case[key].sort_values('group')
        final_path = folder / 'posterior-states.npz'
        if not final_path.exists(): final_path = origin / 'posterior-states.npz'
        with np.load(final_path, allow_pickle=False) as z:
            states = np.concatenate([z['seed42'], z['seed2026']])
        with np.load(origin / 'posterior-states.npz', allow_pickle=False) as z:
            original_states = np.concatenate([z['seed42'], z['seed2026']])
        risk = independent_risk(states, membership)[chosen]
        original_risk = independent_risk(original_states, membership)[chosen]
        np.testing.assert_allclose(original_risk, yframe.score, atol=1e-12, rtol=0)
        original_csv = pd.read_csv(origin / 'joint.csv').set_index('configuration').loc[names]
        np.testing.assert_allclose(original_risk, original_csv.score, atol=1e-12, rtol=0)
        inclusion = (states > 0).mean(axis=0)
        np.testing.assert_allclose(inclusion, group.score, atol=1e-15, rtol=0)
        faulty = group.faulty.to_numpy(dtype=bool)
        top = int(np.argmax(inclusion))
        rank_best = int(1 + np.sum(inclusion > np.max(inclusion[faulty])))
        rank_worst = int(min(np.sum(inclusion >= s) for s in inclusion[faulty]))
        prior = -np.expm1(-1.5 * mass)
        prior_risk = (1 - np.prod(1 - membership * prior[None, :], axis=1))[chosen]
        prediction_sets = dict(joint_original=original_risk >= .5, joint_same_as_rq3=risk >= .5,
                               prior_only=prior_risk >= .5, all_tp=np.zeros(len(y)), all_fp=np.ones(len(y)),
                               top_group_projection=membership[chosen, top] >= .5)
        for method in ('CLAP', 'PULP', 'PULP-default'):
            baseline = reference[reference.method == method].set_index('configuration').loc[names]
            np.testing.assert_array_equal(y, baseline.label)
            prediction_sets[method] = baseline.prediction.to_numpy()
        source_y, source_rows = source_truth(job, info['configurations'], info['passing'], proof['faults'])
        source_detail.extend(source_rows)
        known = np.array([source_y[n] is not None for n in names])
        source_labels = np.array([source_y[n] if source_y[n] is not None else -1 for n in names])
        current = classification(y, prediction_sets['joint_same_as_rq3'])
        signature_columns = membership[chosen].T
        unique_signatures = len(np.unique(signature_columns, axis=0))
        top_signature_equals_truth = bool(np.array_equal(prediction_sets['top_group_projection'], y))
        head = dict(system=key[0], stratum=job['stratum'], version=key[1])
        cases.append(dict(**head, n=len(y), positives=int(y.sum()), mixed_labels=int(len(set(y)) == 2),
            rank_best=rank_best, rank_worst=rank_worst, top_group=top, top_group_faulty=int(faulty[top]),
            certain_top_miss=int(rank_best > 1), groups=len(group), distinct_config_signatures=unique_signatures,
            top_signature_equals_truth=int(top_signature_equals_truth), acc_same_as_rq3=current['acc'],
            prediction_changes=int(np.sum((risk >= .5) != (original_risk >= .5))),
            source_labels_known=int(known.sum()), source_label_disagreements=int(np.sum(known & (source_labels != y))),
            ambiguous_memberships=int(np.sum((membership[chosen] > 1e-12) & (membership[chosen] < 1 - 1e-12))),
            group_stable=proof['counts']['group_stable']))
        if rank_best > 1 and top_signature_equals_truth:
            identities.append(dict(**head, rank_worst=rank_worst, top_group=top,
                top_statements=group.iloc[top].statements, true_groups=group[group.faulty == 1].group.tolist(),
                top_probability=float(inclusion[top]), true_group_probabilities=inclusion[faulty].tolist(),
                configurations=len(y), acc_same_as_rq3=current['acc']))
        for j, name in enumerate(names):
            row = dict(**head, configuration=name, label=int(y[j]), source_label=source_y[name],
                       source_label_known=int(known[j]), joint_risk=float(risk[j]), original_risk=float(original_risk[j]),
                       prior_risk=float(prior_risk[j]), top_group=top, rank_worst=rank_worst,
                       mixed_labels=int(len(set(y)) == 2), certain_top_miss=int(rank_best > 1))
            row.update({m: int(p[j]) for m, p in prediction_sets.items()})
            configs.append(row)
        if i % 100 == 0 or i == len(jobs):
            print('审计', i, '/', len(jobs), flush=True)
    case_table, config_table = pd.DataFrame(cases), pd.DataFrame(configs)
    case_table.to_csv(output / 'cases.csv', index=False, encoding='utf-8-sig')
    config_table.to_csv(output / 'configurations.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(source_detail).to_csv(output / 'source_site_checks.csv', index=False, encoding='utf-8-sig')
    atomic_json(output / 'wrong_location_same_classification_examples.json', identities)
    summaries = []
    model_names = list(prediction_sets)
    for scope, data in [('all', config_table), ('mixed_cases', config_table[config_table.mixed_labels == 1]),
                        ('single_label_cases', config_table[config_table.mixed_labels == 0]),
                        ('certain_top_miss', config_table[config_table.certain_top_miss == 1])]:
        for by in ([], ['stratum'], ['system', 'stratum']):
            iterator = [((), data)] if not by else data.groupby(by[0] if len(by) == 1 else by, sort=True)
            for ident, part in iterator:
                if part.empty: continue
                ident = ident if isinstance(ident, tuple) else (ident,)
                common = dict(scope=scope, system='all', stratum='all')
                common.update(dict(zip(by, ident)))
                for model in model_names:
                    summaries.append(dict(**common, method=model, **classification(part.label, part[model])))
    pd.DataFrame(summaries).to_csv(output / 'classification_comparison.csv', index=False, encoding='utf-8-sig')
    atomic_json(output / 'audit.json', dict(cases=len(cases), configurations=len(configs),
        original_risk_rebuilt_and_matched=True, rq3_inclusions_rebuilt_and_matched=True,
        source_snapshot_sha256=digest(source / 'verification.json'),
        same_version_models_compared=model_names,
        known_source_labels=int(config_table.source_label_known.sum()),
        source_label_disagreements=int(((config_table.source_label_known == 1) &
                                         (config_table.source_label != config_table.label)).sum()),
        implementation_sha256=digest(Path(__file__)),
        artifacts={n: digest(output / n) for n in ('cases.csv', 'configurations.csv', 'source_site_checks.csv',
                                                 'classification_comparison.csv', 'wrong_location_same_classification_examples.json')}))
    print('完成', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.output)


if __name__ == '__main__':
    main()
