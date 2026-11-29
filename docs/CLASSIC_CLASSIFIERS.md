# 五种经典分类器的实验协议

用户提供论文《Integrating Multiple Features for Weakly-Supervised False-Passing Products Detection》第11页说明：五种比较方法使用同一组50维产品特征；孤立森林、单类支持向量机和两阶段正例与未标注学习在独立验证集上调参。第11页也说明PULP使用30个线性支持向量机，每次代理负例数与已知失败产品数相同。论文的823案例及转换样本不等于当前仓库清单，因此本实验是对当前数据的扩展比较，不声称复现论文原表数值。

当前范围为338个单缺陷案例、716个多缺陷案例，共1054案例和16790个原本通过配置。图处理、压缩仅做单缺陷，暂缓它们的多缺陷。本轮不构造由失败配置转换的假通过样本。

## 数据与标签边界

沿用已有CLAP和PULP的70个版本分组评价折：每个系统和缺陷层单独五折，每个案例只产生一次折外预测。读取已有50维特征，逐文件核对原始归档摘要；去掉配置标识及标签列，不增加真值、缺陷位置或案例缺陷数作为特征，不额外缩放特征。

模型训练只获得特征与可见失败标记。除聚类外，需要调参的方法从外层训练版本中固定留出20%版本作验证；只在这些验证版本上使用真假通过标签选择参数。评价版本的标签在预测后才合并，用于统计。最终使用外层全部训练版本的可见失败和未标注配置重新拟合。

这是使用少量验证真值调参的比较协议，不能称为全过程完全不使用真假通过标签。它遵循论文的独立验证设计，但不同于本机三个原型直接在待评价未标注产品的真值上寻找最佳参数的实现。本轮避免复用该选参逻辑。主方法仍逐案例独立推断；经典分类器的训练与主方法保持分开。

版本之间没有交叉不等于基础变异从未见过。本轮沿用既有版本划分，不把结果解释为已排除基础变异复用的未见故障实验。

## 算法设置

|方法|设置与类别方向|
|---|---|
|K均值聚类（K-Means）|两簇、10次初始化、最多300轮、随机种子42；含已知失败产品较多的簇对应假通过；评价产品分配到最近训练簇中心。|
|层次聚类（Hierarchical）|两簇、Ward准则、欧氏距离；同样按已知失败产品数量确定簇方向；新产品分配到最近训练簇中心。|
|孤立森林（Isolation Forest）|100棵树，仅拟合已知失败产品；被视为失败分布内样本时判为假通过；污染率候选为0.01、0.05、0.10至0.50，步长0.05。|
|单类支持向量机（One-class SVM）|径向基核、gamma=scale，仅拟合已知失败产品；nu为0.05至0.60，步长0.05；分布内样本对应假通过。|
|两阶段正例与未标注学习（Two-stage PU）|计算未标注产品到已知失败产品的平均欧氏距离；选择距离不小于指定百分位的产品作可靠负例；与已知失败正例一起训练100棵树的类别平衡随机森林；百分位候选30至70，步长5。|

三种调参方法按验证集假通过F1选择参数；并列采用候选列表中的首个。验证集不足两类时，使用预先指定的默认参数：孤立森林0.3、单类支持向量机0.4、两阶段方法50。不根据评价结果重选参数。

本机K均值原型仅迭代一次，本轮采用正常收敛设置，不能写成对该原型逐行不变的复现。层次聚类没有原生新样本预测接口，最近簇中心是为版本折外比较添加的明确扩展，不在评价产品上重新聚类。聚类连续分数由到两个训练簇中心的距离构造，只用于排序，不称为校准后的概率。

## 运行与核验

```powershell
python -m unittest tests.test_classic -v
python -m fp_research.experiments.classic_classifiers --output experimental_results/classic_classifiers/new-pilot --pilot --workers 2
python -m fp_research.evaluation.verify_classic_classifiers --output experimental_results/classic_classifiers/new-pilot
python -m fp_research.experiments.classic_classifiers --output experimental_results/classic_classifiers/new-full --workers 2
python -m fp_research.evaluation.verify_classic_classifiers --output experimental_results/classic_classifiers/new-full
```

试跑包含银行账户单缺陷和电梯双缺陷两个评价折，覆盖24案例、418个评价配置，五种方法均成功评分。手算与边界核验检查聚类方向、孤立森林分位阈值、可靠负例选择、单类验证集默认参数及分块距离计算。

每折保存独立预测、参数候选、验证集分数、版本清单及源码/输入摘要。恢复运行时摘要必须一致。独立统计程序检查训练、验证和评价版本关系，逐方法配置分母、标签对应及每个混淆矩阵，并从原始两类计数重算精确率、召回率、F1及准确率。

CLAP在考试数据库存在未评分回退，应分别报告完整记录和各方法共同有分数的结果。考试数据库多缺陷没有假通过正例，不能根据其100%准确率评价检出能力。PULP等量抽样与本地默认5%设置始终分列。

## 完整结果与论文导出

[完整报告](../experimental_results/classic_classifiers/full-20261129/published/report.md)已完成，70折、1054案例、16790配置，五种方法83950条预测全部有有限分数。独立核验288行两类别指标，并重新核对全部版本划分、验证集标签范围、参数选择及原始特征文件摘要。54项自动核验通过。

- [单缺陷指标](../experimental_results/classic_classifiers/full-20261129/published/single_metrics.csv)与[多缺陷指标](../experimental_results/classic_classifiers/full-20261129/published/multiple_metrics.csv)明确分开。
- [共同成功评分指标](../experimental_results/classic_classifiers/full-20261129/published/common_scored_metrics.csv)覆盖单缺陷11404、多缺陷4357配置。
- [四张ACM模板表格预览](../experimental_results/classic_classifiers/full-20261129/published/review_classics.pdf)，同目录保留四份LaTeX源码。
- `figures`目录提供五种新增方法与当前联合方法的单、多缺陷曲线、矢量图及曲线面积明细。

单缺陷新增方法中，两阶段正例学习总体假通过F1最高，为83.04%；当前联合为90.92%。多缺陷新增方法中，孤立森林总体假通过F1最高，为73.54%；当前联合为94.66%。这些为全部原本通过配置的微平均，不代表每个系统都最好，电梯单缺陷的孤立森林F1高于当前联合方法。

```powershell
python -m fp_research.evaluation.publish_classic_results --source experimental_results/classic_classifiers/new-full
python tools/plot_roc_tosem.py --input experimental_results/classic_classifiers/new-full/roc_input.csv --output experimental_results/classic_classifiers/new-full/figures --methods "K-Means,Hierarchical,Isolation Forest,One-class SVM,Two-stage PU,JBI-FPPD" --stratum single
```

将最后的`single`改为`multiple`可绘制多缺陷曲线。曲线按版本折等权平均，不能将其总面积等同于微平均分类指标。考试数据库多缺陷没有正例，曲线不适用；单缺陷只有一个正例时仅一个可评价折，面积估计不稳定。绘图代码同时支持原三方法输入。

## 两张逐系统三线表

[单缺陷表](../experimental_results/classic_classifiers/by-system-tables-20261129/single_by_system.tex)和[多缺陷表](../experimental_results/classic_classifiers/by-system-tables-20261129/multiple_by_system.tex)结构一致，列为系统、方法、准确率、精确率、召回率、F1。多缺陷按系统合并双、三缺陷的逐配置预测后重算，不平均两个缺陷层的百分数。

本轮独立核对60行统计计数；[排版预览](../experimental_results/classic_classifiers/by-system-tables-20261129/review.pdf)使用ACM模板编译为两页，无越界。`metrics.csv`保留混淆矩阵及分母，`verification.json`保留输入摘要。精确率分母为零时显示横线；完全没有假通过正例时不报告三项检出指标。该显示约定不修改原实验记录中的零值约定。
