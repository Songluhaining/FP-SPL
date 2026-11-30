"""等待可核验输入后连续完成GPL比较，不把等待状态当作实验完成。"""
from pathlib import Path
import os
import subprocess
import sys
import time
from ..config import ROOT
from .gpl_multifault import OUTPUT


def wait_for(name):
    while not (OUTPUT/name).exists():
        print('WAIT',name,flush=True)
        time.sleep(30)


def command(*args):
    return [sys.executable,'-X','utf8','-m',*args]


def main():
    env=os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS']:env[key]='1'
    if (OUTPUT/'verification.json').exists():
        subprocess.run(command('fp_research.evaluation.gpl_verify'),cwd=ROOT,env=env,check=True)
        return
    wait_for('truth-proof.json');wait_for('features-completion.json')
    logs=[];tasks=[]
    for name in ['CLAP','PULP','PULP-default']:
        if (OUTPUT/f'{name}-completion.json').exists():continue
        log=(OUTPUT/f'{name}-run.log').open('w',encoding='utf-8');logs.append(log)
        tasks.append((name,subprocess.Popen(command('fp_research.experiments.gpl_compare','baseline','--method',name),
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)))
    if not (OUTPUT/'classic-completion.json').exists():
        log=(OUTPUT/'classics-run.log').open('w',encoding='utf-8');logs.append(log)
        tasks.append(('Classics',subprocess.Popen(command('fp_research.experiments.gpl_compare','classic','--workers','2'),
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)))
    for name,process in tasks:
        if process.wait()!=0:raise RuntimeError('比较方法失败，请检查日志: '+name)
        print('DONE',name,flush=True)
    for log in logs:log.close()
    wait_for('joint-completion.json');wait_for('slice-completion.json')
    if not (OUTPUT/'sampler-audit.json').exists():
        subprocess.run(command('fp_research.evaluation.gpl_sampler_audit'),cwd=ROOT,env=env,check=True)
    subprocess.run(command('fp_research.experiments.gpl_compare','finish'),cwd=ROOT,env=env,check=True)
    subprocess.run(command('fp_research.evaluation.gpl_verify'),cwd=ROOT,env=env,check=True)
    print('ALL EXPERIMENTS VERIFIED',flush=True)


if __name__=='__main__':main()
