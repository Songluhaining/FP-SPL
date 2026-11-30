"""独立检查GPL全部粒子的取值、形状和最终证据强度。"""
from pathlib import Path
from collections import Counter
import numpy as np
from ..io import read,digest,atomic_json
from ..experiments.gpl_multifault import OUTPUT


def audit():
    manifest=read(OUTPUT/'manifest.json');completion=read(OUTPUT/'joint-completion.json')
    rows=[]
    for job in manifest['jobs']:
        receipt_path=OUTPUT/'joint_receipts'/f"{job['version']}.json"
        assert digest(receipt_path)==completion['receipts'][job['version']]
        receipt=read(receipt_path);folder=Path(receipt['output']);marker=read(folder/'joint.json')
        assert digest(folder/'joint.json')==receipt['marker_sha256']
        assert marker['code']==manifest['joint_source'] and marker['numerical_threads']==1
        assert digest(folder/'posterior-states.npz')==marker['artifacts']['posterior-states.npz']
        assert {r['seed'] for r in marker['runs']}==set(manifest['seeds'])
        particles=marker['attempts'][-1]['particles']
        for run in marker['runs']:
            beta=[stage['beta'] for stage in run['trace']]
            assert beta and all(0<=v<=1 for v in beta)
            assert all(a<=b for a,b in zip(beta,beta[1:])) and abs(beta[-1]-1)<1.e-10
        with np.load(folder/'posterior-states.npz',allow_pickle=False) as stored:
            for seed in manifest['seeds']:
                states=stored[f'seed{seed}']
                assert states.shape==(particles,marker['classes'])
                assert np.issubdtype(states.dtype,np.integer)
                assert states.min()>=0 and states.max()<=manifest['parameters']['points']
        rows.append(dict(version=job['version'],stratum=job['stratum'],particles=particles,
            classes=marker['classes'],risk_stable=marker['stable'],posterior_sha256=marker['artifacts']['posterior-states.npz']))
    atomic_json(OUTPUT/'sampler-audit.json',dict(status='passed',cases=len(rows),seeds=manifest['seeds'],
        particles=dict(Counter(r['particles'] for r in rows)),risk_unstable=sum(not r['risk_stable'] for r in rows),
        beta_final=1,source_sha256=digest(__file__),cases_detail=rows))
    print('SAMPLER AUDIT PASSED',len(rows),dict(Counter(r['particles'] for r in rows)),flush=True)


if __name__=='__main__':audit()
