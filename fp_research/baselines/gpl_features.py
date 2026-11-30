"""GPL多缺陷基线准备：精确切片复用、逐案例输入绑定及可恢复特征生成。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from ..config import ROOT,tool
from ..io import read,digest,atomic_json
from ..data.inventory import records
from .cli import input_hashes
from .classifier import load_features
from .slicing import slices
from .gpl_slice_cache import CACHE,generate_one
from ..experiments.gpl_multifault import OUTPUT,initialize

FEATURE_RUN='gpl-multi-features-20261130'


def folder(job):return Path(job['path'])/'.fp_research/baselines'/FEATURE_RUN


@lru_cache(maxsize=1)
def code_proof():
    upstream={}
    for name in ['clap','pulp']:
        base=tool(name)
        files={str(p.relative_to(base)):digest(p) for p in base.rglob('*.py')
               if not set(p.relative_to(base).parts)&{'venv','.venv','__pycache__','.git'}}
        upstream[name]=dict(tree_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),files=files)
    return dict(source_sha256={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'fp_research/baselines').glob('*.py')},
                upstream=upstream,jar_sha256=digest(tool('pulp')/'plugins/all-statements-slicing.jar'))


def prepare_case(job):
    began=time.monotonic();output=folder(job);output.mkdir(parents=True,exist_ok=True)
    proof=code_proof();marker=output/'prepared.json'
    if marker.exists():
        saved=read(marker)
        if saved['code']!=proof:raise ValueError('特征源码改变，请更换运行名')
        for name,sha in saved['artifacts'].items():
            if digest(output/name)!=sha:raise ValueError('特征缓存摘要不符')
        return dict(version=job['version'],status='cached',seconds=time.monotonic()-began)
    before=input_hashes(Path(job['path']))
    inventory=list(records(Path(job['path'])))
    if any(not (r['source'] and r['test_source'] and r['coverage_agrees']) for r in inventory):
        raise ValueError('原始配置数据不完整')
    slices(Path(job['path']),output,CACHE())
    for method in ['CLAP','PULP']:
        env=os.environ.copy();env.update(PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                                         OMP_NUM_THREADS='1',NUMEXPR_MAX_THREADS='1')
        with (output/f'{method}-run.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-X','utf8','-m','fp_research.baselines.cli','worker',
                '--case',job['path'],'--output',str(output),'--method',method,'--run-name',FEATURE_RUN],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        names,observed,table=load_features(output,method)
        atomic_json(output/method/'features.json',dict(features_sha256=digest(output/method/'features.csv'),
            source_sha256=proof['source_sha256'],upstream_python_tree_sha256=proof['upstream'][method.lower()]['tree_sha256'],
            slicing_jar_sha256=proof['jar_sha256']))
    after=input_hashes(Path(job['path']))
    if before!=after:raise ValueError('准备特征时原始输入发生变化')
    atomic_json(output/'inputs.json',before)
    files=['CLAP/features.csv','CLAP/features.json','PULP/features.csv','PULP/features.json','inputs.json','slice-cache.json']
    atomic_json(marker,dict(job=job,code=proof,seconds=time.monotonic()-began,artifacts={n:digest(output/n) for n in files}))
    # Git内仅记录紧凑凭据；逐文件输入清单留在G盘案例派生目录。
    result=dict(version=job['version'],stratum=job['stratum'],status='complete',folder=str(output),
                marker_sha256=digest(marker),seconds=time.monotonic()-began)
    atomic_json(OUTPUT/'feature_receipts'/f"{job['version']}.json",result)
    return result


def generate_slices(workers):
    proof=read(OUTPUT/'slice-index.json')
    pending=sorted(proof['pending'],key=lambda e:e['variant'])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(generate_one,e) for e in pending]
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            if i%25==0 or i==len(tasks):print('SLICED',i,'/',len(tasks),flush=True)
    aliases=read(CACHE().parent/'slice-signatures.json')['entries']
    for entry in aliases:
        path=CACHE()/entry['raw'];saved=read(path/'complete.json')
        for name,sha in saved['files'].items():
            if digest(path/name)!=sha:raise ValueError('切片内容摘要错误')
    atomic_json(OUTPUT/'slice-completion.json',dict(unique=proof['unique'],
        index_sha256=digest(OUTPUT/'slice-index.json'),generator_sha256=digest(Path(__file__))))
    print('SLICES COMPLETE',proof['unique'],flush=True)


def ready_features(workers):
    selected=initialize()['jobs'];by_version={j['version']:j for j in selected}
    aliases={r['canonical']:r['raw'] for r in read(CACHE().parent/'slice-signatures.json')['entries']}
    requirements={}
    for job in selected:
        entries=read(CACHE().parent/'slice-inputs'/f"{job['version']}.json")
        requirements[job['version']]={aliases[e['canonical']] for e in entries}
    waiting=set(by_version);running={};errors={};finished=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while waiting or running:
            available={key for keys in requirements.values() for key in keys if (CACHE()/key/'complete.json').exists()}
            for version in sorted(waiting):
                if len(running)>=workers:break
                if requirements[version]<=available:
                    running[pool.submit(prepare_case,by_version[version])]=version;waiting.remove(version)
            if not running:
                print('WAITING FOR SLICES',len(waiting),flush=True);time.sleep(10);continue
            completed,_=wait(running,timeout=10,return_when=FIRST_COMPLETED)
            for future in completed:
                version=running.pop(future)
                try:
                    result=future.result();finished+=1
                    print('FEATURES',finished,'/',len(selected),version,result['status'],round(result['seconds'],2),flush=True)
                except Exception as exc:
                    errors[version]=dict(error=str(exc),traceback=traceback.format_exc())
                    atomic_json(OUTPUT/'feature_failures'/f'{version}.json',errors[version])
                    print('FEATURE ERROR',version,str(exc),flush=True)
    for version in list(errors):
        try:prepare_case(by_version[version]);errors.pop(version)
        except Exception:pass
    if errors:raise RuntimeError('未完成特征: '+','.join(errors))
    atomic_json(OUTPUT/'features-completion.json',dict(cases=len(selected),
        code=code_proof(),markers={j['version']:digest(folder(j)/'prepared.json') for j in selected}))
    print('FEATURES COMPLETE',len(selected),flush=True)


def equivalence():
    import pandas as pd
    import numpy as np
    job=initialize()['jobs'][0]
    result=prepare_case(job)
    old=Path(job['path'])/'.fp_research/baselines/gpl-multi-20261130'
    differences={}
    for method in ['CLAP','PULP']:
        key='VARIANT' if method=='CLAP' else 'model'
        a=pd.read_csv(old/method/'features.csv').sort_values(key).reset_index(drop=True)
        b=pd.read_csv(folder(job)/method/'features.csv').sort_values(key).reset_index(drop=True)
        assert list(a.columns)==list(b.columns)
        for col in [key,'LABEL']:assert a[col].equals(b[col])
        x=a.drop(columns=[key,'LABEL']).to_numpy();y=b.drop(columns=[key,'LABEL']).to_numpy()
        np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
        differences[method]=float(np.max(np.abs(x-y)))
    atomic_json(OUTPUT/'pilot-feature-equivalence.json',dict(status='passed',version=job['version'],
        differences=differences,code=code_proof(),old=str(old),new=str(folder(job))))
    print('FEATURE EQUIVALENCE',differences,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['slices','features','pilot']);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.stage=='slices':generate_slices(args.workers)
    elif args.stage=='features':ready_features(args.workers)
    else:equivalence()
