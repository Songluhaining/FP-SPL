# 实验结果与统计口径

公开结果目录`experimental_results`仅包含`1-fault`、`2-fault`、`3-fault`三个目录；每层直接放置BankAccountTP、Elevator、Email、ExamDB、GPL和ZipMe六个系统的.xlsx文件，不再设置系统子目录。

每个“系统＋缺陷数量”只保存一个.xlsx文件，例如`1-fault/BankAccountTP-1-fault.xlsx`，共18个工作簿。各方法分别占一张工作表，每张表包含全部缺陷案例，恰有五列：`mutated_project_name`、`acc`、`pre`、`recall`、`f1-score`。第一列保留原始缺陷案例名，按案例编号排序；数值以0到1的小数保存，使用程序默认的常规数字格式，不额外转换为百分比显示。所有工作簿均使用默认字体和默认样式，未指定表头背景、加粗、边框、列宽、行高或冻结窗格。

共有9种方法设置：JBI-FPPD、CLAP、PULP、PULP-default、K-Means、Hierarchical、Isolation Forest、One-class SVM、Two-stage PU。PULP为主比较中的等量抽样设置，PULP-default为默认5%抽样，分别保存，不能混用。

评价对象为原本测试通过的产品，以假通过为正例。每个案例单独根据原始预测重算混淆矩阵和四项指标，并与原归档的逐案例记录交叉核对。单、双、三缺陷分别包含338、749、483个案例；各层的评价产品数分别为11465、16904、6011。各方法的案例和评价产品集合完全一致。

`acc=(TP+TN)/(TP+FP+TN+FN)`，`pre=TP/(TP+FP)`，`recall=TP/(TP+FN)`，`f1-score=2TP/(2TP+FP+FN)`。分母为0时标为`n.a.`，不替换成0；真实得分为0时保留数值0。无实际正例的案例仍计算准确率；若产生假报警，则精确率和F1的分母可能非零，应按公式计算。这与整系统无正例时论文不单独报告检测指标的排版约定不同。

ExamDB单缺陷有323个评价产品、1个假通过正例；双、三缺陷共968个评价产品、0个假通过正例。CLAP的原始单类训练回退预测用于准确率等指标；缺失连续分数不妨碍使用已保存的离散预测。工作簿不新增或修改预测。

每个案例的指标不能直接等权平均来还原论文合并产品后计算的总指标。论文总指标需要从原始逐产品记录合并混淆矩阵后计算。

完整研究归档已移出代码仓库。本机默认位于仓库同级的`实验结果`目录，也可用环境变量`JBI_FPPD_ARCHIVE`指定。`configs/artifacts.json`登记历史输入的逻辑路径，读取时映射至外部归档；原始记录只读。消融、定位、参数、旧方法和试跑结果不放入公开结果目录。

`configs/case_results.json`登记公开工作簿的摘要与案例数。`python -m fp_research verify`无需外部归档即可核对全部工作簿；完整历史统计复算需要外部归档，例如`python -m fp_research reproduce --archive-root "../实验结果" --output outputs/paper`。
