# 实验数据与统计口径

`configs/artifacts.json`登记当前论文输入；不要按目录修改日期猜测哪个结果最新。

|内容|权威记录|范围|
|---|---|---|
|主方法、CLAP/PULP及经典方法逐产品预测|`experimental_results/system_case_results/20261201`|单缺陷338案例/11465产品；多缺陷1232案例/22915产品；六系统|
|最终四项消融|`experimental_results/ablations/six-systems-complete-20261208`|与主对比相同六系统和相同产品|
|单缺陷组级定位|`experimental_results/rq3_group_localization/rq3-split-20261127/single_cases.csv`|六系统；最坏并列Rank和EXAM|
|多缺陷PBL与Hit|`experimental_results/rq3_group_localization/rq3-multiple-fault-hit-20261202`|六系统；每系统合并两、三缺陷|
|参数曲线|`experimental_results/parameter_analysis/full-with-small-particles-20261202`|单缺陷全六系统；多缺陷沿用845案例/6305产品的历史可用范围|

参数实验的多缺陷范围不包含GPL两、三缺陷和ZipMe两缺陷，不能称为六系统全量。本次代码整理没有追加参数实验。复算输出中保留该范围说明。

分类正例是假通过产品，评价对象是原本测试通过的产品。主表Total先合并逐产品记录，再计算混淆矩阵和指标，不是系统等权均值。消融表Average是单缺陷ACC/F1与多缺陷ACC/F1四项的等权平均；参数曲线则是单、多缺陷两项汇总F1等权平均，两者不同。

组定位中，同分取最坏名次。PBL按缺陷语句组比例逐案例计算后平均；Hit统计前X组内的缺陷语句数量，再除以系统全部缺陷语句数量。多个缺陷语句落在同组时，Hit可以一次增加多条。

ExamDB单缺陷有323个评价产品、1个假通过正例；多缺陷有968个评价产品、0个假通过正例。无正例时不单独报告该系统的假通过F1，但假报警仍计入合并统计。CLAP缺失连续分数的回退类别用于分类指标；曲线仅使用共同有连续分数的产品。

历史`verification.json`、逐配置预测、逐案例指标、粒子和输入摘要保留原路径及原字节。它们有跨目录来源引用，不能仅因文件名旧就移动、覆盖或删除。`reproduce`只读取已登记的正式输入，旧试跑与旧方法不会进入新主表。

外部原始数据不随代码复制。当前数据位置以`configs/datasets.json`为准，磁盘轮换可能导致部分层暂不可用；缺失时新推断报错，已有归档结果仍可独立核验和复算。
