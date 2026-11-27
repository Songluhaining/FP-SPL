"""从审计明细独立复核汇总表和文件摘要。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify(output):
    output = Path(output)
    checked = {}
    for filename in ('audit.json', 'supplement.json'):
        manifest = json.loads((output / filename).read_text(encoding='utf-8'))
        for name, sha in manifest['artifacts'].items():
            assert hashlib.sha256((output / name).read_bytes()).hexdigest() == sha, name
        checked[filename] = hashlib.sha256((output / filename).read_bytes()).hexdigest()
    configs = pd.read_csv(output / 'configurations.csv')
    cases = pd.read_csv(output / 'cases.csv')
    assert not configs.duplicated(['system', 'version', 'configuration']).any()
    assert not cases.duplicated(['system', 'version']).any()
    assert cases.n.sum() == len(configs)
    assert set(zip(cases.system, cases.version)) == set(zip(configs.system, configs.version))
    assert (configs.source_label_known == 1).all()
    assert (configs.source_label == configs.label).all()
    assert (configs.joint_original == configs.joint_same_as_rq3).all()
    summaries = pd.read_csv(output / 'classification_comparison.csv', dtype={'stratum': str})
    for row in summaries.itertuples():
        part = configs
        for flag in ('mixed_labels', 'certain_top_miss'):
            if row.scope == {'mixed_labels': 'mixed_cases', 'certain_top_miss': 'certain_top_miss'}[flag]:
                part = part[part[flag] == 1]
        if row.scope == 'single_label_cases':
            part = part[part.mixed_labels == 0]
        if row.system != 'all':
            part = part[part.system == row.system]
        if row.stratum != 'all':
            part = part[part.stratum == int(row.stratum)]
        y, p = part.label.to_numpy(), part[row.method].to_numpy()
        values = [((y == a) & (p == b)).sum() for a, b in ((1, 1), (0, 1), (0, 0), (1, 0))]
        assert list(values) == [row.tp, row.fp, row.tn, row.fn]
        assert len(part) == row.n and np.isclose((values[0] + values[2]) / len(part), row.acc)
    predictions = pd.read_csv(output / 'spectrum_projection_predictions.csv.gz')
    assert not predictions.duplicated(['system', 'version', 'configuration', 'source_method']).any()
    for method, part in predictions.groupby('source_method'):
        assert len(part) == len(configs), method
        merged = part.merge(configs, on=['system', 'version', 'configuration'], suffixes=('_control', '_audit'), validate='one_to_one')
        assert len(merged) == len(configs) and (merged.label_control == merged.label_audit).all()
    for row in pd.read_csv(output / 'spectrum_projection_summary.csv').itertuples():
        part = predictions[predictions.source_method == row.source_method]
        if row.scope == 'single': part = part[part.stratum == 1]
        if row.scope == 'multiple': part = part[part.stratum > 1]
        if row.scope == 'mixed_cases': part = part[part.mixed_labels == 1]
        assert len(part) == row.n and np.isclose((part.label == part.prediction).mean(), row.acc)
    exact = pd.read_csv(output / 'exact_real_cases.csv')
    assert (exact.sampled_rank == exact.exact_rank).all()
    np.testing.assert_allclose(exact.sampled_classification_acc, exact.exact_classification_acc)
    result = dict(status='passed', cases=len(cases), configurations=len(configs),
                  classification_rows_checked=len(summaries), exact_cases=len(exact),
                  prediction_methods=int(predictions.source_method.nunique()), manifest_sha256=checked)
    (output / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args().output)
