from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fp_research.detection.model import JointEvidence, infer_joint
from fp_research.detection.evidence import verify_unchanged


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    audit = json.loads((HERE / 'evidence.json').read_text(encoding='utf8'))
    checked = 0
    for path, expected in audit['input_sha256'].items():
        assert digest(path) == expected, path
        checked += 1
    case = Path(audit['case_path'])
    folder = case / '.fp_research' / 'statement_localization'
    info = json.loads((folder / 'evidence.json').read_text(encoding='utf8'))
    verify_unchanged(case, info)
    rows = list(csv.DictReader((HERE / 'predictions.csv').open(encoding='utf8', newline='')))
    assert len(rows) == 95 * 4
    assert len({(r['method'], r['configuration']) for r in rows}) == len(rows)
    for method, expected in audit['metrics'].items():
        selected = [r for r in rows if r['method'] == method]
        assert len(selected) == 95
        assert all(r['label'] == r['executed_label'] for r in selected)
        actual = dict(candidates=len(selected), tp=0, fp=0, tn=0, fn=0)
        for row in selected:
            key = ('tn', 'fp', 'fn', 'tp')[2 * int(row['label']) + int(row['prediction'])]
            actual[key] += 1
        actual['recall'] = actual['tp'] / (actual['tp'] + actual['fn'])
        actual['accuracy'] = (actual['tp'] + actual['tn']) / len(selected)
        assert actual == expected, (method, actual, expected)
        for name, saved in audit['scores'][method].items():
            row = next(r for r in selected if r['configuration'] == name)
            assert float(row['score']) == saved['score']
            assert int(row['prediction']) == saved['prediction']
        if method != 'joint':
            ref = audit['references'][method]
            assert digest(ref['metadata']) == ref['metadata_sha256']
            meta = json.loads(Path(ref['metadata']).read_text(encoding='utf8'))
            assert digest(Path(ref['metadata']).with_suffix('.csv')) == ref['predictions_sha256']
            train = meta['protocol']['training']
            test = meta['protocol']['testing']
            identity = ['gpl', audit['version']]
            assert identity not in train and identity in test
            assert len(train) == ref['training_versions'] and len(test) == ref['testing_versions']
            assert not {tuple(v) for v in train} & {tuple(v) for v in test}
    with np.load(folder / 'evidence.npz') as packed:
        evidence = JointEvidence(**{k: packed[k] for k in JointEvidence.__dataclass_fields__})
    runs = []
    with threadpool_limits(limits=1), np.load(folder / 'posterior-states.npz') as saved:
        for seed in audit['inference']['seeds']:
            run = infer_joint(evidence, seed=seed, **audit['references']['joint']['parameters'])
            assert np.array_equal(run['states'], saved[f'seed{seed}'])
            runs.append(run)
    joint = {r['configuration']: r for r in rows if r['method'] == 'joint'}
    means = np.mean([r['score'] for r in runs], axis=0)
    for i, name in enumerate(info['configurations']):
        if name in joint:
            assert float(joint[name]['score']) == means[i]
    for run in audit['witness']['runs']:
        assert digest(run['log_path']) == run['log_sha256']
        obs = run['observations']
        assert obs['VertexColor'] == '-1' and obs['expected_WHITE'] == '0'
        assert obs['original_test15_assertions_pass'] == 'true'
        assert obs['additional_color_assertion_pass'] == 'false'
    assert digest(audit['witness']['source']) == audit['witness']['source_sha256']
    print(json.dumps(dict(status='verified', input_hashes=checked, rows=len(rows),
                         candidates_per_method=95, fresh_joint_states_equal=True,
                         train_test_disjoint=True, metrics=audit['metrics']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
