# 语句组故障假设的定位评价

## 2026-11-27：按单缺陷与多缺陷分开汇报

当前主报告位于experimental_results/rq3_group_localization/rq3-split-20261127。单缺陷338个案例只报告Rank和EXAM，多缺陷716个案例只报告PBL；双、三缺陷合并后对全部案例等量平均。比较公式仅为Barinel、Dstar（指数2）、Ochiai、Op2、Tarantula。所有方法均在同一覆盖等价语句组空间排名，沿用最坏并列规则。

五个公式从来源实验的覆盖矩阵重新计算，并与原逐组记录核对。本方法复用已核验的组后验概率，不重新采样。新主表不使用跨单、多缺陷的合并指标；原始实验和历史表格保留作为来源与核验记录。

```powershell
python -m fp_research.evaluation.group_split --source experimental_results/rq3_group_localization/rq3-final-20261126 --output experimental_results/rq3_group_localization/rq3-split-20261127
python -m fp_research.evaluation.verify_group_split --output experimental_results/rq3_group_localization/rq3-split-20261127
```

两个中文CSV分别包含分系统和总体指标；两个逐案例CSV只含各场景指定指标；group_rankings.csv.gz保存六种方法的逐组分数、名次、覆盖次数和真实缺陷位置。对应论文表格为rq3_single.tex、rq3_multiple.tex。完整运行后自动进行独立重算核验。

## 2026-11-26：来源实验与数值检查

RQ3直接评价联合推断得到的故障组概率，不使用配置风险排序，也不修正配置报告。每个案例独立运行，候选语句是失败测试执行到的源码位置；根据全部实际测试执行的二值覆盖向量划分等价语句组。

联合方法以最终粒子中语句组取正值的比例作为分数。Ochiai、Tarantula、Op2、Barinel、Dstar（指数2）、Jaccard使用同一测试执行和同一语句组的通过、失败覆盖次数计算分数。Dstar分母为零时记正无穷，不使用可能改变排序的有限替代值。比较方法均不使用变异位置计算分数。

Rank是第一个真实故障组的最坏并列名次；EXAM为该名次除以本案例候选组数。PBL使用1、3、5、10组检查预算，按最坏名次确定是否命中。另给出随机打破并列时的期望Rank和期望PBL，以及按候选组数量1%、5%、10%的预算结果。各案例等量平均；同组多个真实缺陷只算一个故障组。候选外的真实缺陷单列，并在全部真实缺陷位置的预算召回中保留在分母内。

原识别实验检查的是两种随机种子的配置风险差。本实验额外检查组后验概率的最大差，超过0.05则将每个种子的粒子数、更新轮数增加到1024/3和4096/4。规则不读取真实缺陷位置；仍未满足者保留分数并标记。原粒子结果同时以JBI-FPPD-archived保存，避免混淆计算精度变化与模型变化。

归档采样函数及证据构建函数先与当前函数逐一比较，再核验每个案例记录的原始输入与产物摘要。完整运行前，每个系统、缺陷层取一个案例，从原始覆盖重建证据并重放两个随机种子，核对最终粒子完全一致。完整实验不重新执行Java系统测试；这是对已有原始覆盖及推断结果的定位评价，不能描述成在Linux服务器重放了系统测试。

```powershell
python -m unittest discover -s tests -v
python -m fp_research rq3 --system bank --stratum 1 --version _MultipleBugs_.NOB_1.ID_1 --run-name rq3-smoke-ties-20261126 --workers 1
python -m fp_research rq3 --system all --stratum all --run-name rq3-final-20261126 --workers 6
python -m fp_research.evaluation.verify_groups --output experimental_results/rq3_group_localization/rq3-final-20261126
python -m fp_research.evaluation.group_analysis --output experimental_results/rq3_group_localization/rq3-final-20261126
```

同名运行只能恢复相同清单及相同计算代码。新的实验目录位于experimental_results/rq3_group_localization；不改写旧结果和数据集。GPL和ZipMe的多缺陷仍不运行。论文给出的823个版本包含暂缓案例，与当前目录内可运行的1054个案例不是同一清单；没有明确的逐案例筛选清单时，不将二者混为一个实验分母。

来源完整运行名为rq3-final-20261126。rq3-full-20261126是并列分数修复期间中止的中间运行，以ABANDONED.json标明，不能引用其中分数。原始证据重放不涉及公式修复，14组已核验记录保留在来源运行的pilot.json。来源结果另导出配对统计、原始与最终采样精度审计及可用于核查的表格。统计结果按固定数据集解释，不将重复基础变异形成的案例视为完全独立的缺陷总体样本。
