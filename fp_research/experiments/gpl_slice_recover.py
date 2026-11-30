"""逐项登记切片异常并重试，仅在全部精确依赖文件核验后标记完成。"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback
from pathlib import Path
from ..baselines.gpl_slice_cache import CACHE
from ..io import read,digest,atomic_json
from .gpl_multifault import OUTPUT


def generate_one(entry):
    from ..baselines.slicing import slices
    if (CACHE()/entry['key']/'complete.json').exists():return 'cached'
    variant=Path(entry['variant']);case=variant.parent.parent
    # 每个代表产品使用独立调度报告，避免同案例中多个进程替换同一个文件。
    output=case/'.fp_research/gpl-slice-generation'/variant.name
    slices(case,output,CACHE(),[variant.name])
    assert (CACHE()/entry['key']/'complete.json').exists(),'未生成登记的精确切片'
    return 'complete'


def run(workers=12):
    proof=read(OUTPUT/'slice-index.json');entries=proof['pending'];errors={}
    for attempt in range(3):
        pending=[e for e in entries if not (CACHE()/e['key']/'complete.json').exists()]
        print('SLICE RETRY ROUND',attempt,'REMAINING',len(pending),flush=True)
        if not pending:break
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks={pool.submit(generate_one,e):e for e in pending}
            for i,future in enumerate(as_completed(tasks),1):
                entry=tasks[future]
                try:future.result()
                except Exception as error:
                    detail=dict(entry=entry,attempt=attempt,error=str(error),traceback=traceback.format_exc())
                    errors[entry['key']]=detail
                    atomic_json(OUTPUT/'slice_failures'/f"{entry['key']}.json",detail)
                    print('SLICE ERROR',entry['key'],str(error),flush=True)
                if i%25==0:print('SLICE PROGRESS',i,'/',len(pending),flush=True)
    missing=[]
    for entry in read(CACHE().parent/'slice-signatures.json')['entries']:
        target=CACHE()/entry['raw']
        if not (target/'complete.json').exists():missing.append(entry['raw']);continue
        for name,sha in read(target/'complete.json')['files'].items():
            assert digest(target/name)==sha,'切片结果摘要不一致'
    if missing:raise RuntimeError('仍缺少精确切片: '+','.join(missing))
    atomic_json(OUTPUT/'slice-completion.json',dict(unique=proof['unique'],
        index_sha256=digest(OUTPUT/'slice-index.json'),recovery_sha256=digest(__file__),
        recovered_errors=list(errors)))
    print('SLICES COMPLETE',proof['unique'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=12)
    run(parser.parse_args().workers)
