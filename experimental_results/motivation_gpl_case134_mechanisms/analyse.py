"""Rebuild the archived fold and trace GPL 134 features; never modify raw inputs."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fp_research.data.inventory import records
BASE = ROOT / 'experimental_results/statement_localization'
ORIGINAL = ROOT / 'experimental_results/motivation_gpl_case134/evidence.json'
AUDIT = json.loads(ORIGINAL.read_text(encoding='utf8'))
ALL = list(csv.DictReader((BASE / 'fp_predictions.csv').open(encoding='utf8', newline='')))
TRUTH = {(r['system'], r['version'], r['configuration']): int(r['label'])
         for r in ALL if r['method'] == 'CLAP'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs(method):
    path = BASE / 'fold_predictions' / (method + '-gpl-1fault-fold2.json')
    meta = json.loads(path.read_text(encoding='utf8'))['protocol']
    code = ROOT.parent / ('CLAP' if method == 'CLAP' else 'PULP')
    for name, expected in meta['classifier_sources'].items():
        assert digest(code / name) == expected, name
    paths = {Path(p).parents[3].name: Path(p) for p in meta['input_files']}
    for p in paths.values():
        assert digest(p) == meta['input_files'][str(p)], str(p)
    assert ['gpl', AUDIT['version']] not in meta['training']
    assert ['gpl', AUDIT['version']] in meta['testing']
    x, labels, identities = [], [], []
    key = 'VARIANT' if method == 'CLAP' else 'model'
    for system, version in meta['training']:
        table = pd.read_csv(paths[version])
        names = table.pop(key).tolist()
        observations = table.pop('LABEL').tolist()
        table = table.loc[:, ~table.columns.str.startswith('Unnamed:')]
        x.append(table)
        identities.extend((system, version, name) for name in names)
        labels.extend([TRUTH[system, version, name] for name in names] if method == 'CLAP' else observations)
    X = pd.concat(x)
    heldout = pd.read_csv(paths[AUDIT['version']])
    heldout = heldout[heldout.LABEL != 'F']
    names = heldout[key].tolist()
    test = heldout[X.columns].to_numpy()
    index = names.index(AUDIT['target'])
    return meta, X, labels, identities, names, test, index


def compare(method, names, scores):
    saved = {r['configuration']: float(r['score']) for r in ALL
             if r['method'] == method and r['system'] == 'gpl' and r['version'] == AUDIT['version']}
    delta = max(abs(float(score) - saved[name]) for name, score in zip(names, scores))
    assert len(saved) == len(names) == 95 and delta < 1.e-12, (method, delta)
    return delta


def classifiers():
    meta, X, y, identities, names, test, index = inputs('CLAP')
    model = SVC(kernel='linear').fit(X.to_numpy(), y)
    scores = model.decision_function(test)
    terms = [dict(feature=c, value=float(v), coefficient=float(w), contribution=float(v*w))
             for c, v, w in zip(X.columns, test[index], model.coef_[0])]
    output = {'CLAP': dict(training_candidates=len(y), training_false_passing=sum(y),
                          training_true_passing=len(y)-sum(y), intercept=float(model.intercept_[0]),
                          terms=terms, decision=float(scores[index]),
                          max_difference_to_archived_95_scores=compare('CLAP', names, scores))}
    sys.path.insert(0, str(ROOT.parent / 'PULP'))
    from fp_detection.PUBaggingLearning import PUBaggingLearning
    for method in ['PULP-default', 'PULP']:
        meta, X, y, identities, names, test, index = inputs(method)
        model = PUBaggingLearning(sampling_ratio=meta['sampling_ratio'], random_state=42)
        model.prepare_data(X.to_numpy(), y, None)
        model.predict()
        probabilities = np.column_stack([e.predict_proba(test)[:, 1] for e in model.estimators])
        weights = model.estimator_weights
        scores = probabilities @ weights
        unlabeled_truth = [TRUTH[identity] for identity, obs in zip(identities, y) if obs != 'F']
        draws = int(len(unlabeled_truth) * meta['sampling_ratio'])
        rng = np.random.RandomState(42)
        contamination = [int(np.array(unlabeled_truth)[rng.choice(len(unlabeled_truth), size=draws, replace=True)].sum())
                         for _ in model.estimators]
        output[method] = dict(training_failing=y.count('F'), training_unlabeled=len(unlabeled_truth),
                              true_false_passing_within_unlabeled_for_audit_only=sum(unlabeled_truth),
                              proxy_negative_draws_per_estimator=draws,
                              actual_false_passing_draws_assigned_proxy_zero_for_audit_only=contamination,
                              estimators=len(model.estimators), weights=weights.tolist(),
                              target_individual_scores=probabilities[index].tolist(),
                              target_individual_scores_above_half=int(sum(probabilities[index] > .5)),
                              target_ensemble_score=float(scores[index]),
                              max_difference_to_archived_95_scores=compare(method, names, scores))
    return output


def features():
    sys.path.insert(0, str(ROOT.parent / 'CLAP'))
    import FileManager
    FileManager.join_path = lambda *parts: Path(os.path.join(*parts)).as_posix()
    from consistent_testing_manager import FPMatricsCaculation as f
    case = Path(AUDIT['case_path'])
    failures = [r['configuration'] for r in records(case) if r['outcome'] == 'failed']
    ids = f.get_all_stm_ids(case.as_posix())
    failed = f.get_failings_executions(case.as_posix(), ids, failures)
    passed = f.get_passing_executions(case.as_posix(), ids, failures)
    target = f.get_passing_executions_in_a_variant(case.as_posix(), ids, AUDIT['target'])
    target_statements = f.get_stm_ids_per_variant((case/'variants'/AUDIT['target']).as_posix(), fp_variant=True)
    suspicious = f.check_suspicious_stmts_in_passing_variants(failed, target_statements)
    gates = []
    for key, sets in suspicious.items():
        variant, test = key.split('__')
        execution = failed[variant][test]
        present = len(sets['Executed']) + len(sets['Not Executed'])
        gates.append(dict(variant=variant, test=test, failed_execution_statements=len(execution),
                          present_in_target=present, ratio=present/len(execution), accepted=present/len(execution)>.8))
    fsets = [f.convert_execution_to_set(x) for tests in failed.values() for x in tests.values()]
    psets = [f.convert_execution_to_set(x) for tests in passed.values() for x in tests.values()]
    tsets = [f.convert_execution_to_set(x) for x in target.values()]
    comparisons = []
    for threshold in [0, .1, .2, .3, .4, .5, .6, .7, .8, .9]:
        refs = []
        for x in psets:
            if any(f.jaccard_similarity(x, z) > threshold for z in fsets) and x not in refs:
                refs.append(x)
        hits = sum(any(f.jaccard_similarity(x, z) > threshold for z in refs) for x in tsets)
        comparisons.append(dict(threshold=threshold, distinct_reference_coverage_sets=len(refs),
                                matching_target_tests=hits, target_tests=len(tsets), raw_feature=hits/len(tsets)))
    assert comparisons[8]['distinct_reference_coverage_sets'] == 0
    assert not any(g['accepted'] for g in gates)
    return dict(clap_failure_coverage_gates=gates, correctness_reflectability_raw_by_threshold=comparisons,
                raw_incorrectness_verifiability=f.check_incorrectness_verifiability(failed, target, suspicious, .8),
                source_hashes={str(ROOT.parent/'CLAP/consistent_testing_manager/FPMatricsCaculation.py'):
                               digest(ROOT.parent/'CLAP/consistent_testing_manager/FPMatricsCaculation.py')})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        output = dict(classifiers=classifiers(), feature_trace=features(),
                      original_evidence_sha256=digest(ORIGINAL),
                      note='Training-fold truth is supplied only to CLAP. PU contamination counts are post-hoc audit statistics, never model inputs. All 95 archived scores per method must match within 1e-12.')
    (HERE/'evidence.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'verified':True, 'methods':list(output['classifiers']),
                      'clap':output['classifiers']['CLAP']['decision'],
                      'pu_default':output['classifiers']['PULP-default']['target_ensemble_score'],
                      'pu_equal':output['classifiers']['PULP']['target_ensemble_score'],
                      'reference_sets_at_0_8':output['feature_trace']['correctness_reflectability_raw_by_threshold'][8]['distinct_reference_coverage_sets']}, indent=2))
