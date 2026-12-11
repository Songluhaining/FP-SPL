# 代码架构

```text
fp_research/
  __main__.py          统一命令分发
  config.py            数据与外部工具位置
  io.py                原子写入、摘要、运行名校验
  data/                案例清单、配置报告、覆盖读取
  detection/           语句分组、先验、序贯采样和产品风险
  baselines/           CLAP/PULP及经典方法的适配和版本分折训练
  experiments/         通用消融、参数、组定位及VARCOP运行
  evaluation/          独立评价标签、定位指标、论文结果复算
  vendor/varcop/       固定官方源码快照，不修改
configs/               路径配置和论文输入清单
experimental_results/  三种缺陷层、六系统的逐案例检测工作簿
outputs/               新运行、复算及绘图输出，不纳入版本控制
```

主方法调用：`__main__ → detection.cli → runner.fit → evidence.load_evidence → model.infer_joint → 独立修正报告`。

所有产品的逐测试覆盖用于划分语句组；同组语句的完整逐测试二进制覆盖列相同，不是仅通过/失败覆盖次数相同。真实缺陷和真假通过标签仅在评价层读取。目录里的缺陷数只用于选择案例。

`detection/model.py`、`evidence.py`、`ablations.py`和`parameter_sampler.py`保持重构前原字节。默认主方法使用种子42、2026及原来的256→1024→4096自适应预算，按产品风险差异决定是否增加粒子。未把这种自适应过程改成30次重复实验。

四项消融的统一计算位于`experiments/variants.py`，计算函数从原来已核验的多缺陷实现直接提取。通用实验入口只负责选择输入、保存结果和最后评价，不改变其数学计算。

`baseline all`依次完成特征、CLAP/PULP和经典分类器。方法按缺陷版本分折；经典方法的验证版本取自训练折，评价版本不参与选参。PULP与PULP-default分别保留等量与5%抽样含义。

VARCOP入口默认使用六系统正式主表预测，也可指定新的识别目录。每种方法产生独立配置报告，仅把识别出的假通过产品最后一列从`__PASSED__`改为`__FAILED__`，保留全部配置，不制造失败覆盖。

历史源码摘要描述当时的实现。需要核查时从重构前标签读取；不能用现在的文件冒充历史代码。论文复算入口核对实际数据文件的摘要，发现不符即失败，不以历史副本掩盖被修改的数据。

公开仓库发布活动源码和正式实验输入；历史标签及完整研究记录保留在原始本地工作目录。

原始研究归档由`config.archive_root`在仓库外定位；`JBI_FPPD_ARCHIVE`可覆盖默认路径。公开工作簿由`evaluation.case_results`核验，原始预测的复算仍由`evaluation.publication`完成。
