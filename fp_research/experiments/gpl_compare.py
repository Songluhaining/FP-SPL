"""新增GPL双、三缺陷的基线复现与结果汇总；评价标签与模型输入分离。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ..config import ROOT, tool
from ..io import read, digest, atomic_json
from ..baselines.classifier import run as classify, load_features
from ..baselines.gpl_features import folder, code_proof
from ..baselines.classic import METHODS, GRIDS, DEFAULTS
from ..evaluation.partitions import partitions
from ..evaluation.truth import ground_truth
from ..evaluation.paper_assets import class_metrics
from .classic_classifiers import run_fold
from .gpl_multifault import OUTPUT, RUN_NAME, initialize

KEYS = ['system', 'version', 'configuration']


def truth():
    selected = initialize()['jobs']; frames = []
    for stratum in [2, 3]:
        layer = Path(next(j['path'] for j in selected if j['stratum'] == stratum)).parent
        rows = list(ground_truth(layer.parent, {'gpl': (layer.name,)}))
        frame = pd.DataFrame(rows); frame['stratum'] = stratum
        expected = sum(j['candidates'] for j in selected if j['stratum'] == stratum)
        assert len(frame) == expected and not frame.duplicated(KEYS).any()
        frames.append(frame)
        print('TRUTH', stratum, len(frame), int(frame.label.sum()), flush=True)
    table = pd.concat(frames, ignore_index=True)
    path = OUTPUT / 'truth.csv'
    if path.exists(): pd.testing.assert_frame_equal(pd.read_csv(path), table, check_dtype=False)
    else: table.to_csv(path, index=False, encoding='utf-8-sig')
    atomic_json(OUTPUT / 'truth-proof.json', dict(cases=len(selected), configurations=len(table),
        source_sha256=digest(ROOT / 'fp_research/evaluation/truth.py'), sha256=digest(path),
        rule='mutant source-site present in enabled feature; executed_label reported separately; evaluation only'))


def checked_inputs():
    selected = initialize()['jobs']
    completion = read(OUTPUT / 'features-completion.json')
    assert completion['cases'] == len(selected) and completion['code'] == code_proof()
    folders = {(j['system'], j['version']): folder(j) for j in selected}
    for j in selected:
        path = folders['gpl', j['version']]
        assert digest(path / 'prepared.json') == completion['markers'][j['version']]
        proof = read(path / 'prepared.json')
        assert proof['code'] == completion['code']
        for name, sha in proof['artifacts'].items(): assert digest(path / name) == sha
    parts, identities = partitions(selected, folders)
    return selected, parts, identities


def baseline(method):
    threadpool_limits(limits=1)
    selected, parts, identities = checked_inputs()
    implementation = 'CLAP' if method == 'CLAP' else 'PULP'
    table = pd.read_csv(OUTPUT / 'truth.csv')
    assert digest(OUTPUT / 'truth.csv') == read(OUTPUT / 'truth-proof.json')['sha256']
    tables = []
    sources = (['PassingVariants_Classification.py'] if implementation == 'CLAP' else
               ['fp_detection/PUBaggingLearning.py', 'fp_detection/BaseClassifier.py'])
    for split, training, testing in parts:
        target = OUTPUT / 'fold_predictions' / f'{method}-{split}.csv'
        inputs, dimensions, positive, total = {}, {}, 0, 0
        for path in training + testing:
            ids, obs, features = load_features(path, implementation)
            inputs[str(path / implementation / 'features.csv')] = digest(path / implementation / 'features.csv')
            dimensions[str(path)] = dict(rows=len(ids), columns=list(features.columns))
            if path in training: positive += obs.count('F'); total += len(ids)
        train_keys = {identities[p] for p in training}; test_keys = {identities[p] for p in testing}
        assert not train_keys & test_keys
        permitted = table[[tuple(k) in train_keys for k in table[['system', 'version']].to_numpy()]]
        # 有监督方法仅收到训练版本标签；无标注学习入口不收到任何真假通过标签。
        labels = {tuple(getattr(r, k) for k in KEYS): int(r.label) for r in permitted.itertuples()} if implementation == 'CLAP' else {}
        ratio = (.05 if method == 'PULP-default' else (positive + 1.e-6) / (total - positive)) if implementation == 'PULP' else None
        protocol = dict(split=split, method=method, training=sorted(train_keys), testing=sorted(test_keys),
            input_files=inputs, tables=dimensions, sampling_ratio=ratio,
            proxy_negatives_per_estimator=int((total-positive)*ratio) if ratio is not None else None,
            known_failing_training=positive, training_rows=total, estimators=30 if implementation == 'PULP' else 1,
            classifier_sources={n:digest(tool(implementation.lower()) / n) for n in sources},
            wrapper_sha256=digest(ROOT / 'fp_research/baselines/classifier.py'),
            entry_sha256=digest(Path(__file__)), training_labels_only=True)
        if target.with_suffix('.json').exists():
            previous = read(target.with_suffix('.json'))
            assert previous['protocol'] == __import__('json').loads(__import__('json').dumps(protocol))
            assert digest(target) == previous['sha256']
        else:
            classify(tool(implementation.lower()), implementation, labels, target, [(split, training, testing)], identities,
                     pu_sampling_ratio=.05 if method == 'PULP-default' else None)
            atomic_json(target.with_suffix('.json'), dict(protocol=protocol, sha256=digest(target)))
        tables.append(pd.read_csv(target))
    result = pd.concat(tables, ignore_index=True); result['method'] = method
    assert not result.duplicated(KEYS).any() and len(result) == len(table)
    result.to_csv(OUTPUT / f'{method}.csv', index=False, encoding='utf-8-sig')
    checked_inputs()
    atomic_json(OUTPUT / f'{method}-completion.json', dict(configurations=len(result), folds=len(parts),
        sha256=digest(OUTPUT / f'{method}.csv'), source_sha256=digest(Path(__file__))))
    print('BASELINE COMPLETE', method, len(result), flush=True)


def classic(workers):
    selected, parts, identities = checked_inputs()
    folds, registry = [], {}
    for split, training, testing in parts:
        train = sorted(identities[p][1] for p in training); test = sorted(identities[p][1] for p in testing)
        rng = np.random.default_rng(42 + int(hashlib.sha256(split.encode()).hexdigest()[:8], 16))
        chosen = rng.permutation(len(train))[:max(1, int(np.ceil(.2 * len(train))))]
        validation = sorted(train[i] for i in chosen)
        stratum = next(j['stratum'] for j in selected if j['version'] == test[0])
        folds.append(dict(split=split, system='gpl', stratum=stratum, training=train, testing=test,
            validation=validation, inner_training=[v for v in train if v not in validation]))
    for j in selected:
        path = folder(j) / 'PULP/features.csv'
        registry['gpl/' + j['version']] = dict(path=str(path), sha256=digest(path), system='gpl',
            version=j['version'], stratum=j['stratum'])
    output = OUTPUT / 'classic'; output.mkdir(exist_ok=True)
    manifest = dict(folds=folds, registry=registry, grids=GRIDS, defaults=DEFAULTS,
        source_sha256={n: digest(ROOT/n) for n in ['fp_research/baselines/classic.py',
            'fp_research/experiments/classic_classifiers.py', 'fp_research/experiments/gpl_compare.py']},
        truth_sha256=digest(OUTPUT/'truth.csv'), features='same 50 unscaled PULP features',
        validation='20% outer-training versions only; no held-out evaluation label passed to run_fold')
    if (output/'manifest.json').exists(): assert read(output/'manifest.json') == manifest
    else: atomic_json(output/'manifest.json', manifest)
    target = pd.read_csv(OUTPUT / 'truth.csv'); tasks = []
    for fold in folds:
        validation = target[target.version.isin(fold['validation'])]
        labels = {tuple(getattr(r,k) for k in KEYS):int(r.label) for r in validation.itertuples()}
        tasks.append((fold,registry,labels,str(output)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_fold,*task) for task in tasks]
        for f in as_completed(futures): print('CLASSIC FOLD',f.result(),flush=True)
    frames = [pd.read_csv(output/'folds'/f['split']/'predictions.csv') for f in folds]
    result = pd.concat(frames,ignore_index=True)
    assert not result.duplicated(KEYS+['method']).any()
    for name, part in result.groupby('method'): assert len(part)==len(target)
    assert set(result.method)==set(METHODS)
    result.to_csv(OUTPUT/'classic.csv',index=False,encoding='utf-8-sig')
    checked_inputs()
    atomic_json(OUTPUT/'classic-completion.json',dict(configurations=len(target),folds=len(folds),methods=METHODS,
        sha256=digest(OUTPUT/'classic.csv'),manifest_sha256=digest(output/'manifest.json')))
    print('CLASSICS COMPLETE',len(result),flush=True)


def finish():
    from ..evaluation.audit_projection import independent_risk, source_truth
    threadpool_limits(limits=1)
    selected, _, _ = checked_inputs()
    manifest = initialize()
    completion = read(OUTPUT/'joint-completion.json')
    truth_table = pd.read_csv(OUTPUT/'truth.csv')
    frames, case_rows, mapping_rows = [], [], []
    for j in selected:
        receipt_path = OUTPUT/'joint_receipts'/f"{j['version']}.json"
        assert digest(receipt_path)==completion['receipts'][j['version']]
        receipt = read(receipt_path); out = Path(receipt['output']); marker = read(out/'joint.json')
        assert receipt['status']=='complete' and marker['code']==manifest['joint_source']
        assert digest(out/'joint.json')==receipt['marker_sha256']
        assert marker['parameters']==manifest['parameters'] and marker['numerical_threads']==1
        for name,sha in marker['artifacts'].items(): assert digest(out/name)==sha
        info = read(out/'evidence.json')
        baseline_inputs=read(folder(j)/'inputs.json')
        baseline_inputs={p.replace('\\','/'):sha for p,sha in baseline_inputs.items()}
        for item in info['input_files']:
            assert baseline_inputs[item['path']]==item['sha256'],'主方法与比较方法未使用同一原始证据'
        with np.load(out/'evidence.npz',allow_pickle=False) as evidence: membership=evidence['membership']
        with np.load(out/'posterior-states.npz',allow_pickle=False) as states:
            seed_a,seed_b=states['seed42'],states['seed2026']
            risk=independent_risk(np.concatenate([seed_a,seed_b]),membership)
            group_difference=float(np.max(np.abs((seed_a>0).mean(axis=0)-(seed_b>0).mean(axis=0))))
        chosen=np.asarray(info['passing'],dtype=bool)
        names=np.asarray(info['configurations'])[chosen]
        joint=pd.read_csv(out/'joint.csv').set_index('configuration').loc[names].reset_index()
        np.testing.assert_allclose(joint.score,risk[chosen],atol=1.e-12,rtol=0)
        np.testing.assert_array_equal(joint.prediction,(risk[chosen]>=.5).astype(int))
        joint['method']='JBI-FPPD';frames.append(joint)
        faults=set()
        for line in (Path(j['path'])/(j['version']+'.mutant.log')).read_text(encoding='utf-8').splitlines():
            location,number,_=line.split(':',2);faults.add(location.rsplit('.',1)[0]+':'+number)
        source_labels,details=source_truth(j,info['configurations'],info['passing'],faults)
        expected=truth_table[truth_table.version==j['version']].set_index('configuration')
        for d in details: d['stratum']=j['stratum']
        mapping_rows.extend(details)
        known={n:y for n,y in source_labels.items() if y is not None}
        disagree=sum(int(expected.loc[n,'label'])!=y for n,y in known.items())
        case_rows.append(dict(version=j['version'],stratum=j['stratum'],configurations=len(info['configurations']),
            candidates=len(joint),positive_labels=int(expected.label.sum()),stable=int(marker['stable']),
            particles=marker['attempts'][-1]['particles'],seed_difference=marker['attempts'][-1]['difference'],
            group_seed_difference=group_difference,
            tests=marker['tests'],groups=marker['classes'],seconds=marker['seconds'],
            independent_source_labels_known=len(known),source_label_disagreements=disagree))
    joint=pd.concat(frames,ignore_index=True)
    joint.to_csv(OUTPUT/'JBI-FPPD.csv',index=False,encoding='utf-8-sig')
    frames=[joint]
    for name in ['CLAP','PULP','PULP-default','classic']:
        assert digest(OUTPUT/f'{name}.csv')==read(OUTPUT/f'{name}-completion.json')['sha256']
        frames.append(pd.read_csv(OUTPUT/f'{name}.csv'))
    predictions=pd.concat(frames,ignore_index=True).drop(columns=['stratum'],errors='ignore')
    assert not predictions.duplicated(KEYS+['method']).any()
    expected=set(map(tuple,truth_table[KEYS].to_numpy()))
    for method,part in predictions.groupby('method'):
        assert set(map(tuple,part[KEYS].to_numpy()))==expected
    predictions=predictions.merge(truth_table,on=KEYS,validate='many_to_one')
    predictions.to_csv(OUTPUT/'predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(case_rows).to_csv(OUTPUT/'cases.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(mapping_rows).to_csv(OUTPUT/'source_truth_details.csv',index=False,encoding='utf-8-sig')
    metrics=[]
    for scope,part in [('GPL-2fault',predictions[predictions.stratum==2]),
                        ('GPL-3fault',predictions[predictions.stratum==3]),('GPL-multiple',predictions)]:
        for method,data in part.groupby('method'):
            y,p=data.label.to_numpy(),data.prediction.to_numpy()
            counts=dict(tp=int(((y==1)&(p==1)).sum()),fp=int(((y==0)&(p==1)).sum()),
                tn=int(((y==0)&(p==0)).sum()),fn=int(((y==1)&(p==0)).sum()))
            metrics.extend(dict(scope=scope,method=method,n=len(data),scored=int(data.score.notna().sum()),
                insufficient=int(data.status.eq('insufficient').sum()),**counts,**r) for r in class_metrics(y,p))
    pd.DataFrame(metrics).to_csv(OUTPUT/'metrics.csv',index=False,encoding='utf-8-sig')
    atomic_json(OUTPUT/'results-ready.json',dict(cases=len(selected),configurations=len(expected),
        methods=sorted(predictions.method.unique()),artifacts={n:digest(OUTPUT/n) for n in
        ['predictions.csv','cases.csv','source_truth_details.csv','metrics.csv','JBI-FPPD.csv']},
        source_sha256=digest(Path(__file__)),independent_statistics_pending=True))
    print('RESULTS READY',len(selected),len(expected),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['truth','baseline','classic','finish'])
    parser.add_argument('--method',choices=['CLAP','PULP','PULP-default'],default='CLAP')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.stage=='truth': truth()
    elif args.stage=='baseline': baseline(args.method)
    elif args.stage=='classic': classic(args.workers)
    else: finish()
