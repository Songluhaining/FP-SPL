"""独立检查经典分类器的折划分、标签边界、分母、参数选择和汇总。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import ROOT
from ..io import read, digest, atomic_json
from ..baselines.classic import METHODS, GRIDS, DEFAULTS


def verify(output):
    output = Path(output).resolve()
    manifest, done = read(output / 'manifest.json'), read(output / 'completion.json')
    label_file = ROOT / 'experimental_results/projection_audit/20261127/configurations.csv'
    assert digest(label_file) == manifest['label_source_sha256']
    target = pd.read_csv(label_file)
    baseline_file = ROOT / 'experimental_results/statement_localization/fp_predictions.csv'
    assert digest(baseline_file) == read(ROOT / 'experimental_results/projection_audit/20261127/supplement.json')['classification_source_sha256']
    assert digest(output / 'manifest.json') == done['manifest_sha256']
    for name, sha in done['artifacts'].items(): assert digest(output / name) == sha
    for row in manifest['registry'].values(): assert digest(Path(row['path'])) == row['sha256']
    for name, sha in manifest['sources'].items(): assert digest(ROOT / name) == sha
    folds = []
    for fold in manifest['folds']:
        train, test = set(fold['training']), set(fold['testing'])
        inner, val = set(fold['inner_training']), set(fold['validation'])
        assert not train & test and not inner & val and inner | val == train
        proof = output / 'folds' / fold['split']
        recorded = read(proof / 'complete.json')
        for name, sha in recorded['artifacts'].items(): assert digest(proof / name) == sha
        protocol = read(proof / 'protocol.json')
        assert protocol['fold'] == fold and not protocol['test_labels_seen']
        assert protocol['final_fit_versions'] == fold['training'] and len(protocol['columns']) == 50
        # 与CLAP及PULP既有划分逐版本核对，避免比较不同评价集合。
        for method in ['CLAP', 'PULP']:
            original = read(ROOT / 'experimental_results/statement_localization/fold_predictions' /
                            (method + '-' + fold['split'] + '.json'))['protocol']
            assert train == {v for s, v in original['training']}
            assert test == {v for s, v in original['testing']}
        predictions = pd.read_csv(proof / 'predictions.csv')
        assert set(predictions.version) <= test and set(predictions.method) == set(METHODS)
        validation_rows = target[(target.system == fold['system']) & target.version.isin(val)]
        for record in protocol['details']:
            method = record['method']
            assert record['validation_n'] == len(validation_rows)
            assert record['validation_positives'] == int(validation_rows.label.sum())
            if method in GRIDS:
                candidates = record['validation_candidates']
                if candidates:
                    assert [r['parameter'] for r in candidates] == GRIDS[method]
                    assert record['parameter'] == max(candidates, key=lambda r: r['validation_f1'])['parameter']
                    assert 0 < record['validation_positives'] < record['validation_n']
                else:
                    assert record['parameter'] == DEFAULTS[method]
                    assert record['validation_positives'] in (0, record['validation_n'])
        folds.append(dict(split=fold['split'], complete_sha256=digest(proof / 'complete.json'),
                          training_versions=len(train), validation_versions=len(val), testing_versions=len(test)))
    data = pd.read_csv(output / 'comparison_predictions.csv')
    keys = ['system', 'version', 'configuration']
    assert not data.duplicated(keys + ['method']).any()
    assert data.groupby(keys).label.nunique().eq(1).all()
    expected = set(map(tuple, data[data.method == 'JBI-FPPD'][keys].to_numpy()))
    for method, part in data.groupby('method'):
        assert set(map(tuple, part[keys].to_numpy())) == expected
        if method in METHODS: assert part.score.notna().all() and np.isfinite(part.score).all()
    metrics = pd.read_csv(output / 'metrics.csv')
    for row in metrics.itertuples():
        part = data[data.method == row.method]
        if row.scope == 'single': part = part[part.stratum == 1]
        elif row.scope == 'multiple': part = part[part.stratum > 1]
        else:
            system, stratum = row.scope.rsplit('_', 1)
            part = part[(part.system == system) & (part.stratum == int(stratum))]
        t = pd.crosstab(part.label, part.prediction).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        tp, fp, fn = int(t.at[row.label, row.label]), int(t[ row.label].sum() - t.at[row.label, row.label]), int(t.loc[row.label].sum() - t.at[row.label, row.label])
        assert row.n == len(part) and row.support == int(t.loc[row.label].sum())
        assert np.isclose(row.f1, 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
        assert np.isclose(row.precision, tp / (tp + fp) if tp + fp else 0.)
        assert np.isclose(row.recall, tp / (tp + fn) if tp + fn else 0.)
        assert np.isclose(row.accuracy, np.trace(t.to_numpy()) / len(part))
    # 曲线输入的折编号来自实际折外预测，参考方法按相同配置映射。
    fold_map = data[data.method == METHODS[0]][keys + ['fold']]
    roc = data.drop(columns='fold').merge(fold_map, on=keys, validate='many_to_one')
    roc[keys + ['stratum', 'fold', 'method', 'label', 'score']].to_csv(output / 'roc_input.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(folds).to_csv(output / 'fold_verification.csv', index=False, encoding='utf-8-sig')
    atomic_json(output / 'verification.json', dict(status='passed', cases=done['cases'],
        configurations=done['configurations'], classical_prediction_rows=done['classic_prediction_rows'],
        folds_checked=len(folds), metric_rows_checked=len(metrics), evaluation_labels_passed_to_fit=False,
        source_sha256=digest(Path(__file__)), completion_sha256=digest(output / 'completion.json'),
        artifacts={n: digest(output / n) for n in ['roc_input.csv', 'fold_verification.csv']}))
    print('VERIFIED', done['cases'], done['configurations'], len(folds), len(metrics), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args().output)
