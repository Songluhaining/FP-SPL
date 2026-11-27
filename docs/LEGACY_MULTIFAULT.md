# 历史单故障模型的多缺陷比较

主方法仍为当前联合推断。`detection/single_fault.py`只用于历史算法的独立对照，其推断函数原样取自`archive/pre-refactor-20261119:fp_research/latent_fault.py`，不改变为多故障模型，也不自动替代当前入口。

运行前逐项核对历史推断函数和汇总覆盖读取函数的语法结构。旧模型只读取可见配置状态与汇总覆盖：先取所有失败配置共同包含的候选语句，再对单个故障位置计算后验。没有共同候选时明确记为未评分，不填默认预测。模型不接收案例中的真实缺陷数。

```powershell
python -m unittest tests.test_single_fault -v
python -m fp_research.experiments.single_fault_multifault --source experimental_results/rq3_group_localization/rq3-final-20261126 --reference experimental_results/projection_audit/20261127 --output experimental_results/single_fault_multifault/new-run --pilot
python -m fp_research.evaluation.verify_single_fault_multifault --output experimental_results/single_fault_multifault/new-run
```

去掉`--pilot`后运行全部案例；使用新的输出目录。338个单缺陷案例用于核对历史预测，716个多缺陷案例为本次主实验。图处理、压缩的多缺陷仍排除。输入只读；读取前后核对原始报告及汇总覆盖摘要。已有案例记录在输入和源码一致时可恢复。

结果按以下目录分开保存：

- `verified/legacy_single_fault/predictions.csv`及`metrics.csv`：本轮实际运行的旧版单故障模型，仅包含多缺陷案例。
- `verified/current_joint/predictions.csv`及`metrics.csv`：此前已核验的当前联合方法参考结果，仅包含相同多缺陷配置，本轮不重新采样。
- `verified/comparison.csv`：有明确方法标识的独立对照表。
- `single_regression.csv`：本轮复算单缺陷与历史旧版结果的逐系统核对，不作为多缺陷结果。
- `case_status.csv`、`verification.json`：逐案例状态及独立复核记录。

若存在未评分配置，准确率只对已评分部分计算，不能直接与完整分母比较。`comparison_common_scored.csv`保留双方共同评分配置上的比较。考试数据库多缺陷没有基准假通过正例，应报告精确率、召回率的不可评价状态，不能将100%准确率解释为检出能力。

试跑已通过14个实际案例及三项手算、边界核验。独立核查程序以伽马函数和逐配置求和重新计算每个系统各缺陷层的首个案例，不调用旧版推断函数；另从完整明细重新统计全部混淆矩阵，核对配置集合无遗漏、无重复。

## 完整结果

[完整报告](../experimental_results/single_fault_multifault/full-20261127/verified/report.md)及[对照表](../experimental_results/single_fault_multifault/full-20261127/verified/comparison.csv)已经完成，覆盖716个多缺陷案例、5325个原本通过配置，全部成功评分。旧版总体准确率54.27%，当前联合方法95.19%；旧版在电梯上较高，不能概括为当前联合方法在每个系统均更好。

[旧版结果](../experimental_results/single_fault_multifault/full-20261127/verified/legacy_single_fault/metrics.csv)与[当前联合结果](../experimental_results/single_fault_multifault/full-20261127/verified/current_joint/metrics.csv)分别保存。338个单缺陷案例、11465个配置的旧版预测与历史记录全部一致；结果不作为新增的多缺陷案例。47项自动核验通过。

## 与CLAP和PULP比较

独立对照见[报告](../experimental_results/legacy_baseline_multifault/20261127/report.md)和[完整指标](../experimental_results/legacy_baseline_multifault/20261127/comparison.csv)。该目录只比较旧版与CLAP、PULP，不混入当前联合方法。PULP等量抽样和默认5%抽样明确分列。

全部5325配置包含CLAP在考试数据库上的968个无分数回退记录；另在四种方法共同成功评分的4357配置上比较。前者旧版准确率54.27%、调和平均值66.60%；后者旧版准确率61.97%、调和平均值74.56%。数值变化来自评价子集不同，不是重跑或修改模型。共同评分下CLAP调和平均值87.23%，默认PULP为74.82%，等量PULP为28.72%。

```powershell
python -m fp_research.evaluation.compare_legacy_baselines --legacy experimental_results/single_fault_multifault/full-20261127/verified/legacy_single_fault --baseline experimental_results/statement_localization/fp_predictions.csv --output experimental_results/legacy_baseline_multifault/new-run
```
