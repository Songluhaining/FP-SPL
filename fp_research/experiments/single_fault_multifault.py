"""独立运行历史单故障模型；保留当前联合方法为只读比较，不混用输出。"""
import argparse
import ast
import hashlib
import inspect
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..data.coverage import read_version
from ..detection.single_fault import infer
from ..io import atomic_json, digest, read

ARCHIVE = 'archive/pre-refactor-20261119:fp_research/latent_fault.py'


def historical_source():
    raw = subprocess.check_output(['git', '-c', 'safe.directory=' + ROOT.as_posix(), 'show', ARCHIVE], cwd=ROOT)
    functions = {n.name: n for n in ast.parse(raw.decode('utf-8')).body if isinstance(n, ast.FunctionDef)}
    old = ast.dump(functions['infer'], include_attributes=False)
    new = ast.dump(ast.parse(inspect.getsource(infer)).body[0], include_attributes=False)
    assert old == new, '旧模型推断函数与归档不一致'
    for name in ('read_version', 'spectrum'):
        from ..data import coverage
        current = ast.parse(inspect.getsource(getattr(coverage, name))).body[0]
        assert ast.dump(current, include_attributes=False) == ast.dump(functions[name], include_attributes=False)
    return dict(archive=ARCHIVE, archive_source_sha256=hashlib.sha256(raw).hexdigest(),
                infer_ast_sha256=hashlib.sha256(old.encode()).hexdigest(),
                source_sha256=digest(ROOT / 'fp_research/detection/single_fault.py'))


def input_hashes(job):
    folder = Path(job['path'])
    files = [folder / 'config.report.csv.done']
    for variant in sorted((folder / 'variants').iterdir()):
        for status in ('passed', 'failed'):
            p = variant / 'coverage' / ('spectrum_' + status + '_coverage.xml')
            if p.exists(): files.append(p)
    return {str(p.relative_to(folder)): digest(p) for p in files}


def metrics(y, predicted):
    y, predicted = np.asarray(y), np.asarray(predicted)
    tp = int(((y == 1) & (predicted == 1)).sum())
    fp = int(((y == 0) & (predicted == 1)).sum())
    tn = int(((y == 0) & (predicted == 0)).sum())
    fn = int(((y == 1) & (predicted == 0)).sum())
    return dict(metric_n=len(y), positives=int(y.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                accuracy=(tp + tn) / len(y) if len(y) else None)


def summarize(frame, method):
    rows = []
    for keys, part in frame.groupby(['system', 'stratum'], sort=True):
        scored = part[part.score.notna()]
        rows.append(dict(system=keys[0], stratum=keys[1], method=method, cases=part.version.nunique(),
            n=len(part), scored=len(scored), insufficient=len(part) - len(scored),
            **metrics(scored.label, scored.prediction)))
    return pd.DataFrame(rows)


def finish(output, jobs, reference):
    predictions, statuses = [], []
    for job in jobs:
        item = read(output / 'cases' / job['system'] / job['version'] / 'complete.json')
        statuses.append({k: v for k, v in item.items() if k != 'predictions' and k != 'inputs'})
        predictions.extend(item['predictions'])
    old = pd.DataFrame(predictions)
    keys = ['system', 'version', 'configuration']
    assert not old.duplicated(keys).any()
    expected = reference.merge(pd.DataFrame(jobs)[['system', 'version']], on=['system', 'version'], validate='many_to_one')
    joined = old.merge(expected[keys + ['label', 'joint_risk', 'joint_same_as_rq3']], on=keys, validate='one_to_one')
    assert len(joined) == len(old) == len(expected)
    joined.to_csv(output / 'legacy_predictions.csv', index=False, encoding='utf-8-sig')
    joint = joined[keys + ['stratum', 'label', 'joint_risk', 'joint_same_as_rq3']].rename(
        columns={'joint_risk': 'score', 'joint_same_as_rq3': 'prediction'})
    joint.to_csv(output / 'joint_reference_predictions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(statuses).to_csv(output / 'case_status.csv', index=False, encoding='utf-8-sig')
    old_summary = summarize(joined, 'legacy_single_fault_on_multifault')
    joint_summary = summarize(joint, 'current_joint_reference')
    combined = pd.concat([old_summary, joint_summary], ignore_index=True)
    combined.to_csv(output / 'comparison_all_candidates.csv', index=False, encoding='utf-8-sig')
    # 无分数时不填默认标签；只有两者均成功评分的配置才能直接比较分类指标。
    common = joined[joined.score.notna()][keys]
    common_summary = pd.concat([summarize(joined.merge(common, on=keys), 'legacy_single_fault_on_multifault'),
        summarize(joint.merge(common, on=keys), 'current_joint_reference')], ignore_index=True)
    common_summary.to_csv(output / 'comparison_common_scored.csv', index=False, encoding='utf-8-sig')
    # 单缺陷用于检查忠实复现，不能合并为多缺陷实验数。
    regression = []
    historical = pd.concat([pd.read_csv(ROOT / 'experimental_results' / n / 'predictions.csv')
                            for n in ('latent_fault', 'latent_extension/main', 'gpl_zipme/main')], ignore_index=True)
    historical = historical[historical.method == 'statement']
    if 'scenario' in historical:
        historical = historical[historical.scenario.isna() | historical.scenario.eq('main')]
    historical = historical.drop_duplicates(keys)
    for system, part in joined[joined.stratum == 1].groupby('system'):
        compare = part.merge(historical[keys + ['score', 'prediction', 'label']], on=keys, suffixes=('_new', '_old'), validate='one_to_one')
        assert len(compare) == len(part)
        np.testing.assert_allclose(compare.score_new, compare.score_old, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(compare.prediction_new, compare.prediction_old)
        np.testing.assert_array_equal(compare.label_new, compare.label_old)
        regression.append(dict(system=system, configurations=len(part), max_score_difference=float(
            np.max(np.abs(compare.score_new - compare.score_old))), predictions_identical=True))
    pd.DataFrame(regression).to_csv(output / 'single_regression.csv', index=False, encoding='utf-8-sig')
    names = dict(bank='银行账户', email='邮件', elevator='电梯', examdb='考试数据库', gpl='图处理', zipme='压缩')
    lines = ['# 旧版单故障贝叶斯诊断在多缺陷案例上的实验', '',
        '旧版模型保持一个共同故障的假设，推断函数及汇总覆盖读取函数与历史归档的语法结构逐项一致。没有改为多故障模型，没有输入真实缺陷数、变异日志或评价标签。阈值保持0.5；当前联合模型仅作为单独保存的只读比较。', '',
        '单缺陷仅用于复现核对，主实验为银行账户、邮件、电梯和考试数据库的双缺陷与三缺陷；图处理和压缩的多缺陷仍暂缓。', '',
        '|系统|缺陷数|候选配置|旧版成功评分|旧版准确率(%)|当前联合准确率(%)|', '|---|---:|---:|---:|---:|---:|']
    for row in old_summary[old_summary.stratum > 1].itertuples():
        current = joint_summary[(joint_summary.system == row.system) & (joint_summary.stratum == row.stratum)].iloc[0]
        acc = '不可计算' if pd.isna(row.accuracy) else f'{100 * row.accuracy:.2f}'
        lines.append(f'|{names[row.system]}|{row.stratum}|{row.n}|{row.scored}|{acc}|{100 * current.accuracy:.2f}|')
    lines += ['', '准确率的分母为各方法成功评分的配置数；若旧版有未评分配置，不能直接与当前联合的全部配置指标比较，应使用comparison_common_scored.csv。未评分配置和原因完整保留，不算正确，也不伪造预测。',
        '考试数据库多缺陷的通过配置没有基准假通过正例，准确率不能说明假通过检出能力。基准标签是故障位置包含关系，不等同于对全部配置实际复现规格违例。',
        'legacy_predictions.csv仅保存本轮实际运行旧版所得分数；joint_reference_predictions.csv保存当前联合方法的既有核验结果，未重新采样。两者的算法、来源、逐配置分数及汇总明确区分。', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    files = ['legacy_predictions.csv', 'joint_reference_predictions.csv', 'case_status.csv',
             'comparison_all_candidates.csv', 'comparison_common_scored.csv', 'single_regression.csv', 'report.md']
    atomic_json(output / 'completion.json', dict(cases=len(jobs), configurations=len(joined),
        multifault_cases=sum(j['stratum'] > 1 for j in jobs),
        multifault_configurations=int((joined.stratum > 1).sum()),
        source_sha256=digest(Path(__file__)), artifacts={n: digest(output / n) for n in files}))


def run(source, reference_path, output, pilot=False):
    source, reference_path, output = Path(source).resolve(), Path(reference_path).resolve(), Path(output).resolve()
    provenance = historical_source()
    check = read(reference_path / 'audit.json')
    for n, sha in check['artifacts'].items(): assert digest(reference_path / n) == sha
    jobs = read(source / 'manifest.json')['jobs']
    if pilot:
        seen = set()
        jobs = [j for j in jobs if not ((j['system'], j['stratum']) in seen or seen.add((j['system'], j['stratum'])))]
    manifest = dict(jobs=jobs, historical=provenance, pilot=pilot, threshold=.5,
        label_source_sha256=digest(reference_path / 'configurations.csv'),
        job_source_sha256=digest(source / 'manifest.json'), source_sha256=digest(Path(__file__)),
        protocol='原样运行历史单故障假设；评分不读取真值；原始数据只读；多缺陷排除GPL和ZipMe')
    if (output / 'manifest.json').exists():
        assert read(output / 'manifest.json') == manifest, '参数、输入或源码改变，请使用新目录'
    else:
        if output.exists(): raise ValueError('输出目录存在且没有有效清单')
        atomic_json(output / 'manifest.json', manifest)
    for i, job in enumerate(jobs, 1):
        path = output / 'cases' / job['system'] / job['version'] / 'complete.json'
        if path.exists():
            item = read(path)
            assert item['inputs'] == input_hashes(job)
            continue
        hashes = input_hashes(job)
        records = read_version(Path(job['path']))
        head = dict(system=job['system'], stratum=job['stratum'], version=job['version'])
        try:
            results = [r for r in infer(records, job['version']) if r['method'] == 'statement']
            predicted = [{**head, **{k: v for k, v in r.items() if k not in ('method', 'version')},
                          'status': 'scored'} for r in results]
            status, reason = 'scored', ''
        except ValueError as exc:
            if '没有所有失败配置共有的候选语句' not in str(exc): raise
            status, reason = 'no_common_candidate', str(exc)
            predicted = [dict(**head, configuration=r.configuration, score=None, prediction=None,
                candidates=0, leading='', status=status) for r in records if r.failed_tests == 0]
        assert hashes == input_hashes(job), '读取期间原始数据改变'
        assert len(predicted) == sum(r.failed_tests == 0 for r in records)
        atomic_json(path, dict(**head, status=status, reason=reason, configurations=len(records),
                              passing=len(predicted), inputs=hashes, predictions=predicted))
        if i % 25 == 0 or pilot or i == len(jobs): print(i, '/', len(jobs), job['system'], job['version'], status, flush=True)
    finish(output, jobs, pd.read_csv(reference_path / 'configurations.csv'))
    print('完成', str(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    run(args.source, args.reference, args.output, args.pilot)
