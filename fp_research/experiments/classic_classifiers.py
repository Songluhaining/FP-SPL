"""固定版本五折、独立验证调参的五种经典分类器全量比较。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import platform
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from ..config import ROOT, tool
from ..io import read, digest, atomic_json
from ..baselines.classic import METHODS, GRIDS, DEFAULTS, fit_model, predict_model, tune
from ..evaluation.paper_assets import class_metrics


def prepare(output, pilot=False):
    directory = ROOT / 'experimental_results/statement_localization/fold_predictions'
    folds, registry = [], {}
    for path in sorted(directory.glob('*.json')):
        if not re.fullmatch(r'PULP-(bank|email|elevator|examdb|gpl|zipme)-[123]fault-fold[0-4]\.json', path.name): continue
        protocol = read(path)['protocol']; split = protocol['split']
        system = split.split('-')[0]; stratum = int(re.search(r'-(\d)fault', split)[1])
        assert not set(map(tuple, protocol['training'])) & set(map(tuple, protocol['testing']))
        for source, sha in protocol['input_files'].items():
            file = Path(source)
            version = next(p.name for p in file.parents if p.name.startswith('_MultipleBugs_.NOB_'))
            key = system + '/' + version
            row = dict(path=str(file), sha256=sha, system=system, version=version, stratum=stratum)
            if key in registry: assert row == registry[key]
            registry[key] = row
        training = sorted([v for s, v in protocol['training']]); testing = sorted([v for s, v in protocol['testing']])
        rng = np.random.default_rng(42 + int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        chosen = rng.permutation(len(training))[:max(1, int(np.ceil(.2 * len(training))))]
        validation = sorted(training[i] for i in chosen)
        inner = [v for v in training if v not in validation]
        assert inner and validation and not set(validation) & set(testing)
        folds.append(dict(split=split, system=system, stratum=stratum, training=training, testing=testing,
                          validation=validation, inner_training=inner, source_sha256=digest(path)))
    if pilot:
        folds = [f for f in folds if f['split'] in ['bank-1fault-fold0', 'elevator-2fault-fold0']]
        selected = {(f['system'], v) for f in folds for v in f['training'] + f['testing']}
        registry = {k: v for k, v in registry.items() if (v['system'], v['version']) in selected}
    for row in registry.values(): assert digest(Path(row['path'])) == row['sha256']
    sources = ['fp_research/baselines/classic.py', 'fp_research/experiments/classic_classifiers.py']
    published = ['KMeansClassifier.py', 'HierarchicalClustering.py', 'IsolationForestClassifier.py',
                 'OneClassSVMClassifier.py', 'TwoStepPULearning.py']
    result = dict(folds=folds, registry=registry, pilot=pilot, grids=GRIDS, defaults=DEFAULTS,
        features='same unscaled 50 PULP features; no label column in X',
        hierarchy='Ward on training versions; nearest training-cluster centroid for unseen products',
        kmeans='2 clusters; n_init=10; max_iter=300; seed42 (local prototype used max_iter=1)',
        validation='20% of outer-training versions, deterministic; no evaluation version or label used',
        sources={p: digest(ROOT / p) for p in sources},
        published_sources={n: digest(tool('pulp') / 'fp_detection' / n) for n in published},
        label_source_sha256=digest(ROOT / 'experimental_results/projection_audit/20261127/configurations.csv'),
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__))
    if (output / 'manifest.json').exists(): assert read(output / 'manifest.json') == result
    else:
        if output.exists(): raise ValueError('目录存在且没有有效清单')
        atomic_json(output / 'manifest.json', result)
    return result


def load_versions(system, versions, registry):
    tables, masks, identities, columns = [], [], [], None
    for version in versions:
        entry = registry[system + '/' + version]
        path = Path(entry['path']); assert digest(path) == entry['sha256']
        frame = pd.read_csv(path)
        names, observed = frame.pop('model'), frame.pop('LABEL')
        assert not names.duplicated().any()
        frame = frame.loc[:, ~frame.columns.str.startswith('Unnamed:')]
        assert len(frame.columns) == 50 and np.isfinite(frame.to_numpy()).all()
        assert set(observed).issubset({'F', 'TP'}), '缓存中不应包含隐藏真假通过标签'
        if columns is None: columns = list(frame.columns)
        assert columns == list(frame.columns)
        tables.append(frame.to_numpy(dtype=float)); masks.append(observed.eq('F').to_numpy())
        identities.extend((system, version, name) for name in names)
    return np.vstack(tables), np.concatenate(masks), identities, columns


def run_fold(fold, registry, validation_truth, output):
    threadpool_limits(limits=1)
    start = time.perf_counter(); output = Path(output)
    destination = output / 'folds' / fold['split']
    if (destination / 'complete.json').exists():
        saved = read(destination / 'complete.json')
        for n, sha in saved['artifacts'].items(): assert digest(destination / n) == sha
        return dict(split=fold['split'], seconds=saved['seconds'], resumed=True)
    x, fail, train_ids, columns = load_versions(fold['system'], fold['training'], registry)
    test_x, test_f, test_ids, test_columns = load_versions(fold['system'], fold['testing'], registry)
    assert columns == test_columns and not set(train_ids) & set(test_ids)
    selected = ~test_f; test_x = test_x[selected]
    test_ids = [k for k, keep in zip(test_ids, selected) if keep]
    assert not any(tuple(k) in validation_truth for k in test_ids), '禁止传入评价标签'
    inner_mask = np.array([v in fold['inner_training'] for _, v, _ in train_ids])
    val_mask = np.array([v in fold['validation'] for _, v, _ in train_ids]) & ~fail
    val_y = np.array([validation_truth[k] for k, keep in zip(train_ids, val_mask) if keep], dtype=int)
    destination.mkdir(parents=True, exist_ok=True)
    rows, details = [], []
    for method in METHODS:
        began = time.perf_counter()
        parameter, candidates, status = tune(x[inner_mask], fail[inner_mask], x[val_mask], val_y, method)
        model = fit_model(x, fail, method, parameter)
        score, prediction = predict_model(model, test_x)
        rows.extend(dict(system=s, version=v, configuration=c, stratum=fold['stratum'], fold=fold['split'],
                         method=method, score=float(a), prediction=int(b), status='scored')
                    for (s, v, c), a, b in zip(test_ids, score, prediction))
        details.append(dict(method=method, parameter=parameter, validation_candidates=candidates,
            parameter_status=status, validation_n=len(val_y), validation_positives=int(val_y.sum()),
            train_rows=len(x), known_failing=int(fail.sum()), test_passing=len(test_x),
            reliable_negatives=model.get('reliable_negatives'), distinct_clusters=model.get('distinct_clusters'),
            seconds=time.perf_counter() - began))
    pd.DataFrame(rows).to_csv(destination / 'predictions.csv', index=False, encoding='utf-8-sig')
    atomic_json(destination / 'protocol.json', dict(fold=fold, columns=columns, details=details,
        model_input='X and observed failure flags only; validation_y only for parameter choice',
        test_labels_seen=False, final_fit_versions=fold['training']))
    seconds = time.perf_counter() - start
    atomic_json(destination / 'complete.json', dict(seconds=seconds, artifacts={n: digest(destination / n)
        for n in ['predictions.csv', 'protocol.json']}))
    return dict(split=fold['split'], seconds=seconds, resumed=False)


def finish(output, manifest, target):
    rows = [pd.read_csv(output / 'folds' / f['split'] / 'predictions.csv') for f in manifest['folds']]
    predictions = pd.concat(rows, ignore_index=True)
    keys = ['system', 'version', 'configuration']
    assert not predictions.duplicated(keys + ['method']).any()
    target_cases = {(f['system'], v) for f in manifest['folds'] for v in f['testing']}
    expected = target[[tuple(k) in target_cases for k in target[['system', 'version']].to_numpy()]]
    for method, part in predictions.groupby('method'):
        assert set(map(tuple, part[keys].to_numpy())) == set(map(tuple, expected[keys].to_numpy()))
    predictions = predictions.merge(expected[keys + ['label']], on=keys, validate='many_to_one')
    predictions.to_csv(output / 'predictions.csv', index=False, encoding='utf-8-sig')
    # 同批已核验主方法与既有比较方法仅作为参考，各方法名称保留。
    baseline = pd.read_csv(ROOT / 'experimental_results/statement_localization/fp_predictions.csv')
    baseline = baseline[baseline.method.isin(['CLAP', 'PULP', 'PULP-default'])].merge(
        expected[keys], on=keys, validate='many_to_one')
    current = expected[keys + ['stratum', 'label', 'joint_risk', 'joint_same_as_rq3']].rename(
        columns={'joint_risk': 'score', 'joint_same_as_rq3': 'prediction'})
    current['method'] = 'JBI-FPPD'
    all_methods = pd.concat([predictions, baseline, current], ignore_index=True)
    all_methods.to_csv(output / 'comparison_predictions.csv', index=False, encoding='utf-8-sig')
    summary = []
    scopes = [('single', all_methods[all_methods.stratum == 1]), ('multiple', all_methods[all_methods.stratum > 1])]
    scopes += [(f'{s}_{k}', p) for (s, k), p in all_methods.groupby(['system', 'stratum'])]
    for scope, data in scopes:
        if data.empty: continue
        for method, part in data.groupby('method'):
            summary.extend(dict(scope=scope, method=method, n=len(part), scored=int(part.score.notna().sum()),
                **r) for r in class_metrics(part.label, part.prediction))
    pd.DataFrame(summary).to_csv(output / 'metrics.csv', index=False, encoding='utf-8-sig')
    atomic_json(output / 'completion.json', dict(cases=len(target_cases), configurations=len(expected),
        classic_methods=METHODS, classic_prediction_rows=len(predictions), folds=len(manifest['folds']),
        manifest_sha256=digest(output / 'manifest.json'), artifacts={n: digest(output / n)
        for n in ['predictions.csv', 'comparison_predictions.csv', 'metrics.csv']}))
    print('COMPLETE', output, len(target_cases), len(expected), flush=True)


def run(output, pilot=False, workers=2):
    output = Path(output).resolve(); manifest = prepare(output, pilot)
    target = pd.read_csv(ROOT / 'experimental_results/projection_audit/20261127/configurations.csv')
    tasks = []
    for fold in manifest['folds']:
        permitted = target[(target.system == fold['system']) & target.version.isin(fold['validation'])]
        truth = {(r.system, r.version, r.configuration): int(r.label) for r in permitted.itertuples()}
        tasks.append((fold, manifest['registry'], truth, str(output)))
    if workers == 1:
        for task in tasks: print(run_fold(*task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_fold, *task) for task in tasks]
            for f in as_completed(futures): print(f.result(), flush=True)
    finish(output, manifest, target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    run(args.output, args.pilot, args.workers)
