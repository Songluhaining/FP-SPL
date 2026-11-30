"""从逐配置明细独立重算GPL新增实验，不调用运行端的指标函数。"""
import csv
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from sklearn.metrics import roc_auc_score, average_precision_score
from ..config import ROOT
from ..io import read, digest, atomic_json

OUTPUT=ROOT/'experimental_results/gpl_multifault/20261130'
KEYS=['system','version','configuration']
ORDER=['CLAP','PULP','PULP-default','K-Means','Hierarchical','Isolation Forest','One-class SVM','Two-stage PU','JBI-FPPD']


def original_input_audit(job,recheck_raw=False):
    from ..baselines.cli import input_hashes
    from ..baselines.gpl_features import folder
    source=folder(job)/'inputs.json'
    saved=read(source);prepared=read(folder(job)/'prepared.json')
    assert digest(source)==prepared['artifacts']['inputs.json']
    main=read(OUTPUT/'joint_receipts'/f"{job['version']}.json")
    evidence=read(Path(main['output'])/'evidence.json')
    normalized={p.replace('\\','/'):sha for p,sha in saved.items()}
    for item in evidence['input_files']:assert normalized[item['path']]==item['sha256']
    if recheck_raw:assert saved==input_hashes(Path(job['path'])),'原始输入改变: '+job['version']
    return dict(version=job['version'],stratum=job['stratum'],files=len(saved),
        original_input_manifest_sha256=digest(source),pre_post_unchanged=True,
        main_and_baseline_same_evidence=True,current_raw_rechecked=recheck_raw)


def recalculate(data):
    y=data.label.to_numpy(dtype=int);p=data.prediction.to_numpy(dtype=int)
    assert set(y)<= {0,1} and set(p)<= {0,1}
    tp=sum((y==1)&(p==1));fp=sum((y==0)&(p==1));tn=sum((y==0)&(p==0));fn=sum((y==1)&(p==0))
    rows=[]
    for label,a,b,c in [(0,tn,fn,fp),(1,tp,fp,fn)]:
        rows.append(dict(label=label,n=len(data),scored=int(data.score.notna().sum()),
            insufficient=int(data.status.eq('insufficient').sum()),tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn),
            support=int((y==label).sum()),precision=float(a/(a+b)) if a+b else 0.,
            recall=float(a/(a+c)) if a+c else 0.,f1=float(2*a/(2*a+b+c)) if 2*a+b+c else 0.,
            accuracy=float((tp+tn)/len(data))))
    return rows


def table(data,caption,label):
    lines=[r'\begin{table*}[t]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{'+label+'}',
        r'\setlength{\tabcolsep}{8pt}',r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
        r'Method & ACC & Pre & Recall & F1-score \\',r'\midrule']
    data=data.set_index('method')
    for method in ORDER:
        row=data.loc[method];cells=[method.replace('PULP-default',r'PULP (5\%)')]
        for key in ['accuracy','precision','recall','f1']:
            value=float(row[key]);cell=f'{value*100:.2f}'+r'\%'
            if np.isclose(value,data[key].max(),rtol=0,atol=1.e-12):cell=r'\textbf{'+cell+'}'
            cells.append(cell)
        lines.append(' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\par\smallskip',
        r'\parbox{\linewidth}{\footnotesize False-passing is the positive class. PULP uses equal-sized proxy-negative sampling; PULP (5\%) is reported separately. All methods evaluate the same originally passing products.}',r'\end{table*}',''])
    return '\n'.join(lines)


def unified(new):
    """把既有已核验六系统预测与新增GPL多缺陷合并重算，另存新表。"""
    source=ROOT/'experimental_results/classic_classifiers/full-20261129'
    proof=read(source/'completion.json');verified=read(source/'verification.json')
    assert verified['status']=='passed' and digest(source/'completion.json')==verified['completion_sha256']
    old_path=source/'comparison_predictions.csv'
    assert digest(old_path)==proof['artifacts']['comparison_predictions.csv']
    old=pd.read_csv(old_path)
    assert not old.duplicated(KEYS+['method']).any()
    assert not set(map(tuple,old[KEYS].to_numpy())) & set(map(tuple,new[KEYS].to_numpy()))
    old=old.copy();new=new.copy()
    old['source_batch']='full-20261129';new['source_batch']='gpl-multi-20261130'
    combined=pd.concat([old,new],ignore_index=True)
    assert set(combined.system)=={'bank','email','elevator','examdb','gpl','zipme'}
    assert not ((combined.system=='zipme') & (combined.stratum>1)).any()
    rows=[]
    for system,data in [('Total',combined)]+list(combined.groupby('system')):
        for scenario,part in [('single',data[data.stratum==1]),('multiple',data[data.stratum>1])]:
            if part.empty:continue
            universe=None
            for method,frame in part.groupby('method'):
                ids=set(map(tuple,frame[KEYS].to_numpy()))
                if universe is None:universe=ids
                assert universe==ids
                sources='+'.join(sorted(frame.source_batch.unique()))
                rows.extend(dict(system=system,scenario=scenario,method=method,source_batch=sources,**r)
                    for r in recalculate(frame))
    target=OUTPUT/'六系统单缺陷及多缺陷对比_20261130.csv'
    pd.DataFrame(rows).to_csv(target,index=False,encoding='utf-8-sig')
    atomic_json(OUTPUT/'unified-sources.json',dict(status='passed',
        previous_predictions_sha256=digest(old_path),new_predictions_sha256=digest(OUTPUT/'predictions.csv'),
        prior_cases=proof['cases'],added_cases=267,unique_configurations=len(combined[KEYS].drop_duplicates()),
        methods=ORDER,zipme_multifault='deferred',summary_sha256=digest(target)))


def verify(recheck_raw=False):
    if (OUTPUT/'verification.json').exists():
        previous=read(OUTPUT/'verification.json')
        assert previous['status']=='passed'
        assert digest(OUTPUT/'predictions.csv')==previous['predictions_sha256']
        for name,sha in previous['artifacts'].items():assert digest(OUTPUT/name)==sha
        if recheck_raw:
            with ProcessPoolExecutor(max_workers=4) as pool:
                list(pool.map(original_input_audit,read(OUTPUT/'manifest.json')['jobs'],[True]*267))
        print('EXISTING GPL RESULT VERIFIED; historical files preserved',flush=True)
        return
    ready=read(OUTPUT/'results-ready.json');manifest=read(OUTPUT/'manifest.json')
    sampler=read(OUTPUT/'sampler-audit.json')
    assert sampler['status']=='passed' and sampler['cases']==267 and sampler['beta_final']==1
    sampled={r['version']:r for r in sampler['cases_detail']}
    assert set(sampled)=={j['version'] for j in manifest['jobs']}
    for name,sha in ready['artifacts'].items():assert digest(OUTPUT/name)==sha
    assert digest(OUTPUT/'truth.csv')==read(OUTPUT/'truth-proof.json')['sha256']
    predictions=pd.read_csv(OUTPUT/'predictions.csv');truth=pd.read_csv(OUTPUT/'truth.csv')
    assert not truth.duplicated(KEYS).any() and not predictions.duplicated(KEYS+['method']).any()
    expected=set(map(tuple,truth[KEYS].to_numpy()));report_candidates=set();case_strata={}
    truth_by_key=truth.set_index(KEYS)[['label','executed_label','base']].to_dict('index')
    for job in manifest['jobs']:
        main=read(OUTPUT/'joint_receipts'/f"{job['version']}.json")
        marker=read(Path(main['output'])/'joint.json')
        assert sampled[job['version']]['posterior_sha256']==marker['artifacts']['posterior-states.npz']
        path=Path(job['path'])/'config.report.csv.done'
        assert digest(path)==manifest['reports'][job['version']]
        with path.open(encoding='utf-8-sig',newline='') as f:
            report=list(csv.reader(f));header,rows=report[0],report[1:]
        assert len(rows)==99 and len({r[0].strip() for r in rows})==99
        candidates={('gpl',job['version'],r[0].strip()) for r in rows if r[-1].strip()=='__PASSED__'}
        assert len(candidates)==job['candidates'];report_candidates |= candidates
        case_strata[job['version']]=job['stratum']
        # 独立实现标签匹配，不复用原标签生成函数或模型特征。
        faults=set()
        for line in (Path(job['path'])/(job['version']+'.mutant.log')).read_text(encoding='utf-8').splitlines():
            location,number,_=line.split(':',2);faults.add(location.rsplit('.',1)[0]+':'+number)
        assert len(faults)==job['stratum']
        base=int(all(k.split('.',1)[0] in {'BankAccount','Base','ExamDB'} for k in faults))
        for row in rows:
            if row[-1].strip()!='__PASSED__':continue
            name=row[0].strip();enabled={h.strip() for h,value in zip(header[1:-1],row[1:-1]) if value.strip()=='T'}
            present,hit=False,False
            xml=Path(job['path'])/'variants'/name/'coverage/spectrum_passed_coverage.xml'
            for element in ET.parse(xml).iterfind('.//package/file/line'):
                key=str(element.get('featureClass'))+':'+str(element.get('featureLineNum'))
                if key in faults and key.split('.',1)[0] in enabled:
                    present=True
                    hit |= any(int(element.get(a,0))>0 for a in ['count','truecount','falsecount'])
            recorded=truth_by_key['gpl',job['version'],name]
            assert (int(present),int(hit),base)==tuple(recorded[k] for k in ['label','executed_label','base'])
    assert expected==report_candidates and len(expected)==15292 and len(manifest['jobs'])==267
    # 原始内容已在准备前后完整散列；核对主方法与基线的证据摘要。
    # 显式指定--recheck-raw时，额外逐字节检查当前数据，默认不重复数百万文件的已通过检查。
    audited=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks=[pool.submit(original_input_audit,j,recheck_raw) for j in manifest['jobs']]
        for i,future in enumerate(as_completed(tasks),1):
            audited.append(future.result())
            if i%25==0:print('FINAL ORIGINAL INPUT AUDIT',i,'/',len(tasks),flush=True)
    pd.DataFrame(audited).sort_values('version').to_csv(OUTPUT/'original_input_audit.csv',index=False,encoding='utf-8-sig')
    assert truth.stratum.tolist()==[case_strata[v] for v in truth.version]
    assert set(predictions.method)==set(ORDER)
    for method,data in predictions.groupby('method'):
        assert set(map(tuple,data[KEYS].to_numpy()))==expected
        reference=truth.set_index(KEYS).loc[pd.MultiIndex.from_frame(data[KEYS])]
        np.testing.assert_array_equal(data.label,reference.label)
        assert data.prediction.notna().all()
    # 所有折外预测整版本留出一次。经典方法的验证版本也不能进入测试折。
    fold_maps={}
    for method in ['CLAP','PULP','PULP-default']:
        seen=set();fold_maps[method]={}
        for p in sorted((OUTPUT/'fold_predictions').glob(method+'-gpl-*.json')):
            proof=read(p);protocol=proof['protocol']
            assert digest(p.with_suffix('.csv'))==proof['sha256']
            train=set(map(tuple,protocol['training']));test=set(map(tuple,protocol['testing']))
            assert not train & test and not seen & test
            seen |= test
            for s,v in test:fold_maps[method][v]=protocol['split']
            for path,sha in protocol['input_files'].items():assert digest(Path(path))==sha
        assert len(seen)==267
    assert fold_maps['CLAP']==fold_maps['PULP']==fold_maps['PULP-default']
    classic=read(OUTPUT/'classic/manifest.json')
    for fold in classic['folds']:
        assert not set(fold['training']) & set(fold['testing'])
        assert set(fold['validation'])<=set(fold['training'])
        assert not set(fold['validation']) & set(fold['inner_training'])
        assert set(fold['validation'])|set(fold['inner_training'])==set(fold['training'])
        for v in fold['testing']:assert fold_maps['CLAP'][v]==fold['split']
        receipt=read(OUTPUT/'classic/folds'/fold['split']/'complete.json')
        for n,sha in receipt['artifacts'].items():assert digest(OUTPUT/'classic/folds'/fold['split']/n)==sha
    metrics=[];rankings=[]
    for scope,part in [('GPL-2fault',predictions[predictions.stratum==2]),
                        ('GPL-3fault',predictions[predictions.stratum==3]),('GPL-multiple',predictions)]:
        for method,data in part.groupby('method'):
            metrics.extend(dict(scope=scope,method=method,**row) for row in recalculate(data))
            scored=data[data.score.notna()].copy();two_classes=scored.label.nunique()==2
            ranking=dict(scope=scope,method=method,n=len(data),scored=len(scored),
                roc_auc=roc_auc_score(scored.label,scored.score) if two_classes else None,
                average_precision=average_precision_score(scored.label,scored.score) if two_classes else None)
            # 按分数排序，分数相同时按配置身份固定顺序；不使用评价标签打破并列。
            scored=scored.sort_values(['score','version','configuration'],ascending=[False,True,True],kind='stable')
            for budget in [10,50,100,500,1000]:ranking[f'hits_at_{budget}']=int(scored.head(budget).label.sum())
            rankings.append(ranking)
    recomputed=pd.DataFrame(metrics).sort_values(['scope','method','label']).reset_index(drop=True)
    earlier=pd.read_csv(OUTPUT/'metrics.csv').sort_values(['scope','method','label']).reset_index(drop=True)
    pd.testing.assert_frame_equal(recomputed[earlier.columns],earlier,check_dtype=False,rtol=1.e-12,atol=1.e-12)
    recomputed.to_csv(OUTPUT/'metrics_verified.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rankings).to_csv(OUTPUT/'ranking_metrics.csv',index=False,encoding='utf-8-sig')
    unified(predictions)
    positive=recomputed[recomputed.label==1]
    for scope,name in [('GPL-2fault','2fault'),('GPL-3fault','3fault'),('GPL-multiple','multiple')]:
        (OUTPUT/f'gpl_{name}.tex').write_text(table(positive[positive.scope==scope],
            f'Performance comparison on GPL {"multiple-fault" if name=="multiple" else name[0]+"-fault"} cases.',
            f'tab:gpl_{name}'),encoding='utf-8')
    cases=pd.read_csv(OUTPUT/'cases.csv')
    lines=['# GPL 双缺陷、三缺陷实验比较','',
        '本轮重新运行当前联合贝叶斯方法及比较方法，不混用旧版贝叶斯诊断结果。下列数值均从本轮逐配置预测独立复算；假通过为正类。','',
        '评价真值按基准约定由启用特征中的已知缺陷位置是否存在确定，正执行次数对应的替代标签另存于 truth.csv 的 executed_label。分类结果不等同于新测试重放确认。','',
        '当前方法逐案例独立推断，不读取变异日志、真实缺陷数或真假通过标签。比较方法按缺陷版本进行固定五折；五种经典方法在训练版本内另留20%版本选参。测试折标签只用于最终评价。','',
        'PULP 主设置使用等量代理负例抽样，原始5%设置另列。经典方法沿用此前六系统实验的50项特征、参数网格和实现。层次聚类对新产品按训练簇中心分配。','',
        '## 数据与完整性','',
        '|情形|案例数|全部配置|原本通过配置|基准假通过|基准真通过|','|---|---:|---:|---:|---:|---:|']
    for stratum in [2,3]:
        subset=truth[truth.stratum==stratum];ncase=sum(j['stratum']==stratum for j in manifest['jobs'])
        lines.append(f'|{stratum}缺陷|{ncase}|{ncase*99}|{len(subset)}|{int(subset.label.sum())}|{int((subset.label==0).sum())}|')
    lines.extend(['',f'总计267个案例、26,433个配置；8种方法的9个比较设置各评价15,292个原本通过配置。联合方法两次随机种子的产品风险差异超过0.05的案例数为{int((cases.stable==0).sum())}，详见 cases.csv。',
        '全部案例的两组最终粒子均达到完整证据强度1，粒子形状及离散取值范围均通过独立核验；详见 sampler-audit.json。',
        f'产品风险稳定不表示每个语句组的后验概率均稳定。组概率最大种子差异超过0.05的案例数为{int((cases.group_seed_difference>.05).sum())}；本轮沿用识别入口的产品风险检查，不把分类成绩视为语句组定位准确性的证明。',
        f'独立源码范围映射可核对{int(cases.independent_source_labels_known.sum())}个配置，与基准标签不一致{int(cases.source_label_disagreements.sum())}个；具体位置见 source_truth_details.csv。',
        '', '本轮没有执行ZipMe多缺陷案例。原始源码、测试、覆盖与配置报告保持只读，派生缓存保存在G盘案例的 .fp_research 中。',''])
    for scope,title in [('GPL-2fault','双缺陷'),('GPL-3fault','三缺陷'),('GPL-multiple','双、三缺陷合并')]:
        lines.extend([f'## {title}结果','', '|方法|成功评分数|证据不足数|准确率|精确率|召回率|F1|TP|FP|TN|FN|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for method in ORDER:
            r=positive[(positive.scope==scope)&(positive.method==method)].iloc[0]
            lines.append('|'+method+'|'+str(int(r.scored))+'|'+str(int(r.insufficient))+'|'+
                '|'.join(f'{float(r[k])*100:.2f}%' for k in ['accuracy','precision','recall','f1'])+'|'+
                '|'.join(str(int(r[k])) for k in ['tp','fp','tn','fn'])+'|')
        lines.append('')
    lines.extend(['## 复现与文件','',
        '运行顺序如下；完整缓存与原始文件摘要受到检查，不能把其他方法或旧参数的结果直接混入本目录。','',
        '```powershell',
        'python -m fp_research.experiments.gpl_multifault joint --workers 4',
        'python -m fp_research.baselines.gpl_slice_cache index --workers 4',
        'python -m fp_research.experiments.gpl_slice_recover --workers 12',
        'python -m fp_research.experiments.gpl_feature_queue --workers 12',
        'python -m fp_research.experiments.gpl_compare truth',
        'python -m fp_research.experiments.gpl_driver',
        'python -m fp_research.evaluation.gpl_verify','```','',
        '- predictions.csv：8种方法的9个比较设置（PULP含两种抽样设置）的逐配置预测、连续分数、基准标签和缺陷情形。',
        '- metrics_verified.csv：分别及合并汇总，包含真假通过两类指标和混淆矩阵。',
        '- ranking_metrics.csv：曲线下面积、平均精确率及固定检查预算命中数。',
        '- cases.csv：逐案例完整性、粒子数、随机种子差异及源码标签核验。',
        '- gpl_2fault.tex、gpl_3fault.tex、gpl_multiple.tex：论文三线表。',
        '- 六系统单缺陷及多缺陷对比_20261130.csv：合并既有已核验预测后重新统计的新汇总，不覆盖旧表；ZipMe多缺陷仍暂缓。',
        '- manifest.json、fold_predictions、classic/folds：输入、参数、源码摘要和训练评价划分。','',
        '统一汇总的 source_batch 保留批次来源。既有JBI-FPPD表格使用与RQ3相同的最终粒子，必要时追加组概率稳定性核验；本轮GPL使用当前识别入口的产品风险稳定性核验。两者采用相同的联合概率模型、先验和随机种子，具体采样精度分别保留，未混入旧版单故障贝叶斯方法。','',
        '注意：按版本分折并不保证基础变异完全未见；本轮沿用已有实验协议，不能据此宣称对未见基础变异的泛化性能。',''])
    (OUTPUT/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    files=['metrics_verified.csv','ranking_metrics.csv','gpl_2fault.tex','gpl_3fault.tex','gpl_multiple.tex','实验报告.md',
        '六系统单缺陷及多缺陷对比_20261130.csv','unified-sources.json','environment.json','model-provenance.json','sampler-audit.json']
    atomic_json(OUTPUT/'verification.json',dict(status='passed',cases=267,configurations=15292,methods=ORDER,
        checks=['no omitted or repeated configuration','same denominators and labels','training and evaluation versions disjoint',
            'inner validation within training versions','independent confusion matrices agree','original configuration reports unchanged',
        'joint risk independently recomputed from saved particles during finish',
            'full original input hashes matched before and after per-case feature generation',
            'independent raw report and aggregate XML truth matches evaluation labels'],
        current_raw_rechecked=recheck_raw,
        source_sha256=digest(Path(__file__)),predictions_sha256=digest(OUTPUT/'predictions.csv'),
        artifacts={n:digest(OUTPUT/n) for n in files+['original_input_audit.csv']}))
    print('GPL VERIFIED',267,15292,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recheck-raw',action='store_true',help='额外逐字节重查当前全部原始文件；不覆盖已归档结果')
    verify(parser.parse_args().recheck_raw)
