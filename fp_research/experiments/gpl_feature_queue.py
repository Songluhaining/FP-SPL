"""按去重后的切片依赖调度原特征入口，减少机械磁盘重复目录查询。"""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import time
import traceback
from ..baselines.gpl_features import prepare_case,folder,code_proof
from ..baselines.classifier import load_features
from ..baselines.gpl_slice_cache import CACHE
from ..io import read,digest,atomic_json
from .gpl_multifault import OUTPUT,initialize


def run(workers=4):
    selected=initialize()['jobs'];jobs={j['version']:j for j in selected}
    aliases={e['canonical']:e['raw'] for e in read(CACHE().parent/'slice-signatures.json')['entries']}
    needed={j['version']:{aliases[e['canonical']] for e in
        read(CACHE().parent/'slice-inputs'/f"{j['version']}.json")} for j in selected}
    # 同一切片被数十个案例引用；每轮只查询尚未确认完成的唯一项。
    unknown=set().union(*needed.values());available=set();waiting=set(jobs);running={};failures={};finished=0
    last_check=-1.e9
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while waiting or running:
            if time.monotonic()-last_check>=45:
                newly={k for k in sorted(unknown) if (CACHE()/k/'complete.json').exists()}
                available.update(newly);unknown.difference_update(newly);last_check=time.monotonic()
            for version in sorted(waiting):
                if len(running)>=workers:break
                if needed[version]<=available:
                    running[pool.submit(prepare_case,jobs[version])]=version;waiting.remove(version)
            if not running:
                print('WAIT',len(waiting),'CASES;',len(available),'UNIQUE SLICES READY',flush=True)
                time.sleep(10);continue
            done,_=wait(running,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                version=running.pop(future)
                try:
                    result=future.result()
                    for method in ['CLAP','PULP']:load_features(folder(jobs[version]),method)
                    finished+=1
                    print('FEATURES',finished,'/',len(selected),version,result['status'],round(result['seconds'],2),flush=True)
                except Exception as error:
                    failures[version]=dict(error=str(error),traceback=traceback.format_exc())
                    atomic_json(OUTPUT/'feature_failures'/f'{version}.json',failures[version])
                    print('ERROR',version,error,flush=True)
    for version in list(failures):
        try:
            prepare_case(jobs[version])
            for method in ['CLAP','PULP']:load_features(folder(jobs[version]),method)
            failures.pop(version)
        except Exception:pass
    if failures:raise RuntimeError('未完成特征: '+','.join(failures))
    atomic_json(OUTPUT/'features-completion.json',dict(cases=len(selected),code=code_proof(),
        markers={j['version']:digest(folder(j)/'prepared.json') for j in selected},
        scheduler_sha256=digest(__file__)))
    print('FEATURES COMPLETE',len(selected),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=4)
    run(parser.parse_args().workers)
