# RQ3：按单缺陷与多缺陷分别评价

本轮按用户指定的实验口径报告：单缺陷仅使用Rank和EXAM，多缺陷仅使用PBL。比较方法为Barinel、Dstar、Ochiai、Op2、Tarantula。
评价对象均为覆盖等价语句组；六种方法使用完全相同的候选语句组和测试证据。频谱公式从原始缓存矩阵重新计算；本方法复用上一轮已核验的组后验概率。

单缺陷：1个案例，六系统；多缺陷：1个案例，双、三缺陷合并，银行账户、电梯、邮件、考试数据库。GPL和ZipMe多缺陷仍暂缓。

Rank为首个真实故障组的名次，EXAM为Rank除以候选组总数后乘100%。PBL(b)为前b个组内真实故障组数量除以真实故障组总数后乘100%。
沿用已声明的最坏并列名次：相同分数组不使用真值打破并列；PBL保守地计入最坏名次不超过预算的故障组。同组多个缺陷只计一个故障组。
所有均值先按案例计算，再对案例等量平均；多缺陷按合并后的全部案例平均，不将双、三缺陷的两个均值直接平均。

## 单缺陷：Rank和EXAM（越低越好）

|方法|案例数|平均Rank|平均EXAM(%)|
|---|---:|---:|---:|
|JBI-FPPD|1|2.0000|13.3333|
|Barinel|1|3.0000|20.0000|
|Dstar|1|1.0000|6.6667|
|Ochiai|1|2.0000|13.3333|
|Op2|1|1.0000|6.6667|
|Tarantula|1|3.0000|20.0000|

## 多缺陷：PBL（%，越高越好）

|方法|案例数|PBL@1|PBL@3|PBL@5|PBL@10|
|---|---:|---:|---:|---:|---:|
|JBI-FPPD|1|50.0000|100.0000|100.0000|100.0000|
|Barinel|1|50.0000|50.0000|100.0000|100.0000|
|Dstar|1|50.0000|100.0000|100.0000|100.0000|
|Ochiai|1|50.0000|100.0000|100.0000|100.0000|
|Op2|1|0.0000|100.0000|100.0000|100.0000|
|Tarantula|1|50.0000|50.0000|100.0000|100.0000|

## 可复核信息

Dstar采用指数2；零分母记正无穷。Barinel在此处指频谱可疑度公式，不是完整的贝叶斯诊断算法。Tarantula与Barinel在固定总测试数时排序相同，出现相同指标符合其数学性质。
分系统主表分别保存在两个中文CSV中；逐案例指标分开存放；group_rankings.csv.gz保存所有方法的逐组分数、最优及最坏名次、源码身份、真实故障标记和覆盖次数。
沿用来源实验清单；本次0个案例的组概率数值检查未达标状态、0个案例的候选外缺陷保留在逐案例元数据中，不删除。原始数据和历史结果未改写。
当前案例清单与稿件823个版本的统计范围仍不同，本轮只按已核验的实际清单分开汇报。

复现：python -m fp_research.evaluation.group_split --source "E:\Myself\投稿\work7\BRFL\experimental_results\rq3_group_localization\rq3-final-20261126" --output "E:\Myself\投稿\work7\BRFL\experimental_results\rq3_group_localization\rq3-split-smoke-final-20261127"
独立核验：python -m fp_research.evaluation.verify_group_split --output "E:\Myself\投稿\work7\BRFL\experimental_results\rq3_group_localization\rq3-split-smoke-final-20261127"
