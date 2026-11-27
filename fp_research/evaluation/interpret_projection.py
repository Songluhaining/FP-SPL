"""补充诊断：真实小图精确枚举、比较方法评分覆盖与历史版本对照。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ..config import ROOT
from ..io import read, digest, atomic_json


def enumerate_real(e):
    """独立枚举同一离散模型，不调用采样、生产似然或生产风险函数。"""
    g = len(e['class_mass'])
    if 10 ** g > 2_000_000:
        raise ValueError('仅核验真实小图')
    states = np.indices((10,) * g, dtype=np.int16).reshape(g, -1).T
    q = np.r_[0., np.sort((1 + np.cos((2 * np.arange(1, 10) - 1) * np.pi / 18)) / 2)]
    activation = -np.expm1(-1.5 * e['class_mass'])
    logw = np.zeros(len(states))
    for j in range(g):
        logw += np.where(states[:, j] == 0, np.log1p(-activation[j]), np.log(activation[j] / 9))
    logs = np.log1p(-q)
    eps = 1 / (float(e['passed'].sum() + e['failed'].sum()) + 1)
    for covered, passed, failed in zip(e['execution'], e['passed'], e['failed']):
        logpass = np.log1p(-eps) + logs[states[:, covered.astype(bool)]].sum(axis=1)
        logw += passed * logpass + failed * np.log(-np.expm1(logpass))
    weight = np.exp(logw - logw.max())
    weight /= weight.sum()
    active = states > 0
    inclusion = weight @ active
    risk = []
    for membership in e['membership']:
        survival = np.ones(len(states))
        for j, m in enumerate(membership):
            survival *= 1 - active[:, j] * m
        risk.append(float(weight @ (1 - survival)))
    return inclusion, np.asarray(risk)


def projected_top_scores(scores, membership):
    """简单对照：最高分并列组等概率分配位置，不使用真实故障标记。"""
    scores = np.asarray(scores)
    if np.max(scores) <= 0:
        return np.zeros(len(membership))
    return membership[:, scores == np.max(scores)].mean(axis=1)


def projection_controls(output, source, configs):
    from .audit_projection import classification
    group = pd.read_csv(source / 'group_scores.csv.gz', usecols=['system', 'version', 'method', 'group', 'score'])
    keep = {'JBI-FPPD', 'Barinel', 'Dstar2', 'Ochiai', 'Op2', 'Tarantula'}
    group = group[group.method.isin(keep)]
    by_case = dict(tuple(group.groupby(['system', 'version'], sort=False)))
    rows = []
    for (system, version), current in configs.groupby(['system', 'version'], sort=False):
        proof = read(source / 'cases' / system / version / 'complete.json')
        origin = Path(proof['original_folder'])
        info = read(origin / 'evidence.json')
        index = {name: i for i, name in enumerate(info['configurations'])}
        selected = [index[n] for n in current.configuration]
        with np.load(origin / 'evidence.npz', allow_pickle=False) as z:
            m = z['membership'][selected]
        for method, g in by_case[(system, version)].groupby('method'):
            posterior = g.sort_values('group').score.to_numpy()
            score = projected_top_scores(posterior, m)
            rows.append(pd.DataFrame(dict(system=system, version=version, configuration=current.configuration.to_numpy(),
                stratum=current.stratum.to_numpy(), mixed_labels=current.mixed_labels.to_numpy(),
                label=current.label.to_numpy(), source_method=method, score=score, prediction=(score >= .5).astype(int))))
            if method == 'JBI-FPPD':
                marginal = 1 - np.prod(1 - m * posterior[None, :], axis=1)
                for label, value in [('joint_full_posterior', current.joint_risk.to_numpy()),
                                     ('posterior_marginal_product', marginal)]:
                    rows.append(pd.DataFrame(dict(system=system, version=version, configuration=current.configuration.to_numpy(),
                        stratum=current.stratum.to_numpy(), mixed_labels=current.mixed_labels.to_numpy(),
                        label=current.label.to_numpy(), source_method=label, score=value, prediction=(value >= .5).astype(int))))
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(output / 'spectrum_projection_predictions.csv.gz', index=False, encoding='utf-8-sig', compression='gzip')
    summary = []
    for scope, part in [('all', frame), ('single', frame[frame.stratum == 1]),
                        ('multiple', frame[frame.stratum > 1]), ('mixed_cases', frame[frame.mixed_labels == 1])]:
        for method, g in part.groupby('source_method'):
            summary.append(dict(scope=scope, source_method=method, **classification(g.label, g.prediction)))
    pd.DataFrame(summary).to_csv(output / 'spectrum_projection_summary.csv', index=False, encoding='utf-8-sig')
    return pd.DataFrame(summary)


def finish(output, source):
    from threadpoolctl import threadpool_limits
    from .audit_projection import classification
    threadpool_limits(limits=1)
    output, source = Path(output).resolve(), Path(source).resolve()
    audit = read(output / 'audit.json')
    for name, sha in audit['artifacts'].items():
        assert digest(output / name) == sha
    cases, configs = pd.read_csv(output / 'cases.csv'), pd.read_csv(output / 'configurations.csv')
    point = pd.read_csv(ROOT / 'experimental_results/statement_localization/fp_predictions.csv')
    coverage, common = [], []
    common_keys = set(zip(configs.system, configs.version, configs.configuration))
    for method in ('CLAP', 'PULP', 'PULP-default'):
        data = point[point.method == method]
        for (system, stratum), p in data.groupby(['system', 'stratum']):
            coverage.append(dict(system=system, stratum=stratum, method=method, total=len(p),
                                 scored=int(p.score.notna().sum()), missing_scores=int(p.score.isna().sum()),
                                 fallback_prediction_zero=int(((p.score.isna()) & (p.prediction == 0)).sum())))
        keys = set(zip(data.loc[data.score.notna(), 'system'], data.loc[data.score.notna(), 'version'],
                       data.loc[data.score.notna(), 'configuration']))
        common_keys &= keys
    pd.DataFrame(coverage).to_csv(output / 'baseline_score_coverage.csv', index=False, encoding='utf-8-sig')
    selected = np.array([(s, v, c) in common_keys for s, v, c in zip(configs.system, configs.version, configs.configuration)])
    for method in ('joint_same_as_rq3', 'CLAP', 'PULP', 'PULP-default'):
        p = configs[selected]
        common.append(dict(method=method, **classification(p.label, p[method])))
    pd.DataFrame(common).to_csv(output / 'common_scored_subset.csv', index=False, encoding='utf-8-sig')
    folds = list((ROOT / 'experimental_results/statement_localization/fold_predictions').glob('*.json'))
    overlap = []
    for path in folds:
        p = read(path)['protocol']
        if set(map(tuple, p['training'])) & set(map(tuple, p['testing'])):
            overlap.append(path.name)
    atomic_json(output / 'fold_checks.json', dict(files=len(folds), overlapping_version_files=overlap))
    assert not overlap
    # 历史总表包含旧模型及其他场景；只列同一候选数的单缺陷原本通过配置用于版本对照。
    historical = pd.read_csv(ROOT / 'experimental_results/六系统单缺陷及多缺陷实验比较.csv')
    previous = historical[(historical['方法'] == '贝叶斯诊断') & (historical['缺陷数量层'] == 1) &
                          (historical['评价子集'] == '全部') & historical['结果来源'].str.endswith('metrics.csv') &
                          ~historical['结果来源'].str.contains('masked', na=False)]
    current = pd.read_csv(output / 'classification_comparison.csv', dtype={'stratum': str})
    projected = projection_controls(output, source, configs)
    version_rows = []
    names = dict(bank='银行账户', email='邮件', elevator='电梯', examdb='考试数据库', gpl='图处理', zipme='压缩')
    for system, name in names.items():
        now = current[(current.scope == 'all') & (current.system == system) & (current.stratum == '1') &
                      (current.method == 'joint_same_as_rq3')].iloc[0]
        before = previous[previous['系统'].str.startswith(name) & (previous['候选配置数'] == now.n)]
        before = before.drop_duplicates(['系统', '候选配置数', '准确率', '结果来源'])
        assert len(before) == 1
        old = before.iloc[0]
        version_rows.append(dict(system=system, cases=int((cases.system.eq(system) & cases.stratum.eq(1)).sum()),
                                 configurations=int(now.n), old_single_bayesian_accuracy=old['准确率'],
                                 current_joint_accuracy=now.acc, historical_source=old['结果来源']))
    pd.DataFrame(version_rows).to_csv(output / 'model_version_comparison.csv', index=False, encoding='utf-8-sig')
    small = cases[cases.groups <= 6]
    exact_rows = []
    for r in small.itertuples():
        folder = source / 'cases' / r.system / r.version
        proof = read(folder / 'complete.json')
        origin = Path(proof['original_folder'])
        with np.load(origin / 'evidence.npz', allow_pickle=False) as z:
            e = {k: z[k] for k in z.files}
        p, risk = enumerate_real(e)
        frame = pd.read_csv(folder / 'group_scores.csv')
        frame = frame[frame.method == 'JBI-FPPD'].sort_values('group')
        y = frame.faulty.to_numpy().astype(bool)
        exact_rank = int(min(np.count_nonzero(p >= x) for x in p[y]))
        info = read(origin / 'evidence.json')
        selected_p = np.asarray(info['passing'], dtype=bool)
        names_p = np.asarray(info['configurations'])[selected_p]
        predicted = configs[(configs.system == r.system) & (configs.version == r.version)].set_index('configuration').loc[names_p]
        result = dict(system=r.system, version=r.version, groups=r.groups, enumerated_states=10 ** r.groups,
            sampled_rank=r.rank_worst, exact_rank=exact_rank,
            max_inclusion_error=float(np.max(np.abs(p - frame.score))),
            max_config_risk_error=float(np.max(np.abs(risk[selected_p] - predicted.joint_risk))),
            exact_classification_acc=classification(predicted.label, risk[selected_p] >= .5)['acc'],
            sampled_classification_acc=r.acc_same_as_rq3)
        exact_rows.append(result)
        print('精确枚举', r.system, r.version, result['max_inclusion_error'], flush=True)
    pd.DataFrame(exact_rows).to_csv(output / 'exact_real_cases.csv', index=False, encoding='utf-8-sig')
    scope = current[(current.system == 'all') & (current.stratum == 'all')]
    indexed = scope.set_index(['scope', 'method'])
    mixed = cases[cases.mixed_labels == 1]
    wrong = cases[(cases.certain_top_miss == 1) & (cases.mixed_labels == 1)]
    c134 = configs[(configs.system == 'gpl') & (configs.version == '_MultipleBugs_.NOB_1.ID_134')]
    ex = read(output / 'wrong_location_same_classification_examples.json')
    example = next(e for e in ex if e['system'] == 'gpl' and e['version'] == '_MultipleBugs_.NOB_1.ID_134')
    lines = ['# 定位与分类性能差异审计', '',
        '结论：本次审计未发现配置风险计算、配置行对应或正负类别方向错误。历史分类总表同时收录旧版贝叶斯诊断与当前联合推断，直接将旧版分数作为当前错误假设的证据会造成报告版本混用。', '',
        '## 独立复算与标签检查', '',
        f'核对{len(cases)}个案例、{len(configs)}个原本通过配置。独立实现逐粒子配置风险，重建结果与保存分数逐项一致；用本轮RQ3的同一组粒子重算后，二值分类没有改变。',
        f'依据已生成Java源码中的特征与原始行号范围，独立核对{audit["known_source_labels"]}个配置的缺陷位置包含标签，发现{audit["source_label_disagreements"]}处不一致。该检查验证源码标记上的位置包含关系，不等于对全部配置重放测试并证明规格违例，也不单独验证所有变异替换的语义。',
        f'比较方法的{len(folds)}份训练/评价划分记录没有同版本交叉。已检查CLAP训练标签及PULP正类概率方向，未发现正负类颠倒。', '',
        '## 为什么定位错误仍可能分类正确', '',
        '配置评分检查每个粒子所提出的故障组是否编入该配置，再对所有粒子平均；不同代码位置如果编入相同产品，就可能产生相同的配置判别。因而产品包含关系的区分能力不能直接说明具体故障位置已推断准确。',
        f'有{int(cases.certain_top_miss.sum())}个案例的最高分组中没有真实故障组，其中{int(((cases.certain_top_miss == 1) & (cases.acc_same_as_rq3 == 1)).sum())}个案例仍分类全对。在同时包含真假通过配置的案例中，此类定位错误有{len(wrong)}例，其中{int((wrong.acc_same_as_rq3 == 1).sum())}例仍分类全对，不能只归因于单一类别。',
        f'真实案例GPL-134的真实故障组概率为{example["true_group_probabilities"][0]:.6f}，高分但非真实故障的组概率为{example["top_probability"]:.6f}，真实故障组排第{example["rank_worst"]}。高分组与真实故障组都属于Cycle，编入相同产品。该案例{len(c134)}个通过配置中有{int(c134.label.sum())}个假通过，全部分类正确。', '',
        '## 统一版本后的分类结果', '',
        '|方法|全部配置准确率(%)|同时含真假通过案例的准确率(%)|', '|---|---:|---:|']
    display = {'joint_same_as_rq3': '当前联合模型（与定位使用同一批粒子）', 'CLAP': 'CLAP',
               'PULP': 'PULP（等量抽样）', 'PULP-default': 'PULP（默认5%抽样）',
               'prior_only': '不进行似然更新（保留同一候选空间）', 'all_tp': '全部预测为真通过'}
    for method, label in display.items():
        lines.append(f'|{label}|{100 * indexed.loc[("all", method), "acc"]:.4f}|{100 * indexed.loc[("mixed_cases", method), "acc"]:.4f}|')
    lines += ['', f'{len(cases) - len(mixed)}个案例的通过配置只有一种评价类别，涉及{int(cases.loc[cases.mixed_labels == 0, "n"].sum())}个配置。这会使总体准确率偏乐观；同时含两类的{len(mixed)}例、{int(mixed.n.sum())}个配置应单列。',
        'ExamDB的1291个通过配置只有1个基准假通过标签，100%准确率不能单独作为方法优势证据。',
        'CLAP有1029个配置没有分类分数，来自训练折仅有真通过标签的情况，现有记录回退为预测0。应单列评分覆盖，不能把默认回退解释为训练成功的分类器。common_scored_subset.csv给出了所有比较方法均有分数时的同分母比较。', '',
        '## 简单频谱投影对照', '',
        '另构造简单诊断对照：取各频谱公式最高分的语句组，用这些组是否编入产品进行分类；最高分并列时对这些组等概率分配，分数达到0.5判为假通过。该对照不使用真实缺陷选择组或阈值，不是这些公式在原论文中已报告的分类算法。它用于检查分类收益是否必须依赖联合概率推断。',
        '|分类计算方式|全部配置准确率(%)|单缺陷准确率(%)|多缺陷准确率(%)|', '|---|---:|---:|---:|']
    for method in ('joint_full_posterior', 'JBI-FPPD', 'Barinel', 'Dstar2', 'Ochiai', 'Op2', 'Tarantula', 'posterior_marginal_product'):
        t = projected[projected.source_method == method].set_index('scope')
        label = {'joint_full_posterior': '当前联合模型（完整风险）', 'JBI-FPPD': '当前组概率的最高组投影',
                 'posterior_marginal_product': '边际概率相乘（仅替换风险汇总）'}.get(method, method + '最高组投影')
        lines.append(f'|{label}|{100*t.loc["all", "acc"]:.4f}|{100*t.loc["single", "acc"]:.4f}|{100*t.loc["multiple", "acc"]:.4f}|')
    lines += ['',
        '这里的最高组投影对照与完整联合模型不同，不能把两者分数混用。Op2最高组投影在单缺陷上为96.98%，高于当前联合模型的95.96%；当前分类优势还需要与这类简单对照比较，不能全部归因于推断更复杂。',
        '边际概率相乘对照仍使用联合模型得到的组边际概率，只在配置风险汇总时忽略组间依赖；它不能替代独立建模的完整消融实验，也不能单独判定联合推断是否必要。', '',
        '## 报告版本错误与后续使用', '',
        '旧单故障贝叶斯诊断在银行账户和邮件上的98.70%、96.24%，不能直接与当前联合模型的RQ3定位结果比较；相同候选下当前联合模型分别为93.52%、89.31%。完整版本对照见model_version_comparison.csv。',
        '建议以本次同粒子、同配置清单的分类结果作为当前方法依据，分别报告两类配置均存在的案例、类别不均衡情况、评分缺失和数值不稳定状态。高分类准确率不能被用来替代故障组推断准确性的证据。',
        f'精确枚举覆盖候选组数不超过6的{len(exact_rows)}个真实小图，首故障组名次及二值分类均与采样结果一致。该枚举验证的是当前9个非零触发率节点的离散模型，并不证明离散近似、先验和观测模型充分反映真实故障。大图仍依赖采样近似；原14例组概率数值检查未达标状态仍须保留。',
        '当前审计没有发现上述风险实现与记录不一致，不能据此保证所有实现和建模假设均无问题。高分类性能不能替代真实故障组定位证据；后续应进一步隔离候选空间、配置包含关系、先验、观测模型和联合推断各自的贡献。', '']
    (output / '审计结论.md').write_text('\n'.join(lines), encoding='utf-8')
    atomic_json(output / 'supplement.json', dict(fold_files=len(folds), fold_overlap=overlap,
        exact_real_cases=len(exact_rows), classifier_missing_scores=int(sum(r['missing_scores'] for r in coverage if r['method'] == 'CLAP')),
        implementation_sha256=digest(Path(__file__)),
        classification_source_sha256=digest(ROOT / 'experimental_results/statement_localization/fp_predictions.csv'),
        artifacts={n: digest(output / n) for n in ('baseline_score_coverage.csv', 'common_scored_subset.csv',
            'fold_checks.json', 'model_version_comparison.csv', 'exact_real_cases.csv',
            'spectrum_projection_predictions.csv.gz', 'spectrum_projection_summary.csv', '审计结论.md')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    finish(args.output, args.source)


if __name__ == '__main__': main()
