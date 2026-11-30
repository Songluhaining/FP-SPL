"""GPL新增案例的精确切片输入去重；只复用源码及执行集合相同的输入。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import time
from ..config import ROOT, datasets, tool
from ..data.catalog import layer_path
from ..io import read, digest, atomic_json
from .signatures import signatures

OUTPUT = ROOT/'experimental_results/gpl_multifault/20261130'
LAYERS = lambda: [layer_path(datasets(), 'gpl', n) for n in (2, 3)]
CACHE = lambda: LAYERS()[0]/'.fp_research/slice-cache'


def scan_case(job):
    entries = []
    for variant in sorted((Path(job['path'])/'variants').iterdir()):
        raw, canonical = signatures(variant)
        entries.append(dict(variant=str(variant), signature=raw, canonical=canonical))
    path = CACHE().parent/'slice-inputs'/f"{job['version']}.json"
    atomic_json(path, entries)
    return dict(version=job['version'], entries=entries, proof=str(path), sha256=digest(path))


def check_reference(reference, jar):
    original = read(reference/'slice-signatures.json')
    if original['jar'] != jar: raise ValueError('参考切片工具摘要不同')
    lookup = {r['canonical']:r['raw'] for r in original['entries'] if r.get('completed')}
    pilot = LAYERS()[0]/'_MultipleBugs_.NOB_2.ID_1'
    checked = []
    for variant in sorted((pilot/'variants').iterdir()):
        raw, canonical = signatures(variant)
        key = hashlib.sha256((jar+raw).encode()).hexdigest()
        if canonical not in lookup or not (CACHE()/key/'complete.json').exists(): continue
        old = reference/'slice-cache'/lookup[canonical]
        if not (old/'complete.json').exists(): continue
        for direction in ('forward', 'backward'):
            name=f'slice.all_statements.{direction}_slicing.log'
            a,b=read(old/name),read(CACHE()/key/name)
            # 切片为集合，Java哈希集合的序列化顺序不参与相似度计算。
            if set(a)!=set(b) or any(Counter(a[k])!=Counter(b[k]) for k in a):
                raise ValueError('参考切片与本轮直接切片语义不一致: '+str(variant))
        checked.append(variant.name)
    if len(checked)<10: raise ValueError('没有足够的真实产品核对参考缓存')
    return lookup, dict(products=len(checked), directions=2, differences=0,
                        reference_index_sha256=digest(reference/'slice-signatures.json'))


def build_index(workers=4):
    from ..experiments.gpl_multifault import initialize
    selected=initialize()['jobs']
    jar=digest(tool('pulp')/'plugins/all-statements-slicing.jar')
    reference=layer_path(datasets(),'gpl',1)/'.fp_research'
    old,validation=check_reference(reference,jar)
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(scan_case,j) for j in selected]
        for i,f in enumerate(as_completed(futures),1):
            results.append(f.result())
            if i%25==0:print('SLICE INDEX',i,'/',len(selected),flush=True)
    groups={}
    for result in sorted(results,key=lambda r:r['version']):
        for entry in result['entries']:groups.setdefault(entry['canonical'],[]).append(entry)
    aliases=[];pending=[];seeded=0;existing=0
    for canonical,members in sorted(groups.items()):
        chosen=next((r for r in members if (CACHE()/hashlib.sha256((jar+r['signature']).encode()).hexdigest()/'complete.json').exists()),None)
        if chosen is not None:
            key=hashlib.sha256((jar+chosen['signature']).encode()).hexdigest();existing+=1
        elif canonical in old and (reference/'slice-cache'/old[canonical]/'complete.json').exists():
            key=old[canonical];src=reference/'slice-cache'/key;proof=read(src/'complete.json')
            target=CACHE()/key;target.mkdir(parents=True,exist_ok=True)
            for name,sha in proof['files'].items():
                if digest(src/name)!=sha:raise ValueError('参考切片摘要改变')
                if not (target/name).exists():shutil.copyfile(src/name,target/name)
                if digest(target/name)!=sha:raise ValueError('参考切片复制不一致')
            atomic_json(target/'complete.json',proof);seeded+=1
        else:
            chosen=members[0];key=hashlib.sha256((jar+chosen['signature']).encode()).hexdigest()
            pending.append(dict(canonical=canonical,key=key,variant=chosen['variant']))
        aliases.append(dict(canonical=canonical,raw=key))
    atomic_json(CACHE().parent/'slice-signatures.json',dict(jar=jar,entries=aliases))
    proof=dict(jar=jar,source_sha256=digest(Path(__file__)),products=sum(len(r['entries']) for r in results),
        unique=len(groups),existing=existing,reused_reference=seeded,pending=pending,
        reference_validation=validation,cache=str(CACHE()),input_receipts=[{k:r[k] for k in ['version','proof','sha256']} for r in results])
    atomic_json(OUTPUT/'slice-index.json',proof)
    print('INDEX COMPLETE',proof['products'],proof['unique'],'old',seeded,'existing',existing,'new',len(pending),flush=True)


def generate_one(entry):
    from .slicing import slices
    variant=Path(entry['variant']);case=variant.parent.parent
    if (CACHE()/entry['key']/'complete.json').exists():return 'cached'
    started=time.monotonic()
    slices(case,case/'.fp_research/gpl-slice-generation',CACHE(),[variant.name])
    if not (CACHE()/entry['key']/'complete.json').exists():raise ValueError('切片未落在登记的缓存项')
    return round(time.monotonic()-started,3)


def generate(workers=6):
    proof=read(OUTPUT/'slice-index.json')
    if proof['source_sha256']!=digest(Path(__file__)):raise ValueError('切片登记源码改变')
    pending=proof['pending']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(generate_one,e):e for e in pending}
        for i,f in enumerate(as_completed(tasks),1):
            elapsed=f.result()
            if i%25==0 or i==len(tasks):print('SLICED',i,'/',len(tasks),elapsed,flush=True)
    for entry in read(CACHE().parent/'slice-signatures.json')['entries']:
        folder=CACHE()/entry['raw'];saved=read(folder/'complete.json')
        for name,sha in saved['files'].items():
            if digest(folder/name)!=sha:raise ValueError('完成的切片缓存摘要不符')
    atomic_json(OUTPUT/'slice-completion.json',dict(unique=proof['unique'],index_sha256=digest(OUTPUT/'slice-index.json')))
    print('SLICES COMPLETE',proof['unique'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['index','generate']);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    build_index(args.workers) if args.stage=='index' else generate(args.workers)
