# 运行示例

所有命令从仓库根目录运行；`python`应为已安装依赖的Python 3.11。各输出目录使用不同名称。

## 主方法

列出某个可用系统的案例，不进行推断：

```powershell
python -m fp_research detect --system gpl --stratum 2 --list
```

运行一个案例，结果写入仓库输出目录：

```powershell
python -m fp_research detect --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --protocol paper --output outputs/demo
```

去掉`--version`运行整个缺陷层；设`--system all --stratum all`运行全部已配置案例。任何原始层目录缺失都会报错，不把部分运行冒充全量。

结果在`输出目录/系统/案例/`：`joint.csv`逐产品分数和预测，`posterior-states.npz`粒子，`evidence.json`语句组和输入摘要，`joint.json`采样诊断，`config.report.joint.csv`独立修正报告。原报告不覆盖。

## 消融与参数

```powershell
python -m fp_research experiment --task ablation --protocol paper --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --evaluate --output outputs/ablation-demo
python -m fp_research experiment --task parameters --parameter particles --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --evaluate --output outputs/parameter-demo
```

`--workers`控制案例并行数。`--evaluate`只在所有预测落盘后读取基准标签，并分别汇总单缺陷、多缺陷的指标。没有该选项时只输出预测。参数分析还支持`sparsity`（先验强度）和`threshold`（判定阈值）；固定256粒子、2轮为其基线，不把它与主方法的自适应预算混写。

## 组级定位与频谱替换

```powershell
python -m fp_research experiment --task groups --protocol paper --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --output outputs/group-demo
python -m fp_research experiment --task sbfl --protocol paper --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --evaluate --output outputs/sbfl-demo
```

组定位采用最坏并列名次。逐案例目录保存组分数、语句身份、Rank、EXAM和PBL/Hit原始计数。频谱替换固定取前1、3、5组，使用同一产品包含关系，不按真实缺陷数量选组。

## CLAP、PULP与经典分类器

需要原作者的CLAP/PULP源码、Java工具与原始测试覆盖；位置在`configs/tools.json`配置。完整比较至少需要3个案例，以便在训练折中另取验证版本，不能用单案例训练并评价自身。

```powershell
python -m fp_research baseline all --system gpl --stratum 2 --run-name submission --output outputs/comparison
```

该命令生成两种公开特征，运行CLAP、PULP等量抽样、PULP默认5%以及五种经典方法。也可分别运行`prepare`、`classify`、`classics`、`evaluate`阶段以恢复长任务。特征和切片缓存写独立输出目录。经典方法保留训练/验证/测试版本清单。

## VARCOP

```powershell
python -m fp_research localize --system gpl --stratum 2 --version _MultipleBugs_.NOB_2.ID_25 --detection-dir outputs/demo --output outputs/localization-demo
```

不提供`--detection-dir`时，明确引用六系统已核验主表预测；比较方法也默认引用该主表。提供`--predictions-dir`可以改用新比较实验的`results/fold_predictions`目录。定位结果、独立修正报告和切片缓存写入指定输出目录。

## 论文表格与曲线

```powershell
python -m fp_research verify
python -m fp_research reproduce --archive-root "../实验结果" --output outputs/paper
python tools/plot_pr_with_fill.py
python tools/plot_roc_nature.py
python tools/plot_pr_multiple_with_fill.py
python tools/plot_roc_multiple_nature.py
python tools/plot_parameter_sensitivity.py
python tools/figPBL.py
```

绘图参数仍直接写在各脚本开头，保留现有配色、尺寸与样式；数据改为读取已复算CSV，不再手抄实验数值。图写入`outputs/figures`。精确率—召回率和受试者工作特征曲线分别绘制，不合并成一个图。共同分数缺失不填0；考试数据库单缺陷在共同分数子集中没有正例，相关限制保留在绘图诊断中。

`verify`默认核对已发布逐案例工作簿，不需要外部归档。`reproduce`需要仓库外的完整研究归档，是复算已有预测的统计，不是重新运行系统测试或重新训练所有模型。它要求新输出目录，保存数据摘要与统计范围。原始运行和结果复算的命令不能互相冒充。

## 提交材料打包

```powershell
python tools/build_submission.py --output result/FP-SPL-1.0.0.zip
```

包内包含活动源码、固定官方快照和整理后的逐案例工作簿，不包含原始数据集、本机缓存或未整理归档。默认工作簿核验可在解压目录独立执行；完整历史统计复算需要外部归档。`verify --deep`面向完整研究目录，不用于裁剪包。

论文案例重新推断时，在`detect`或`experiment`命令中加入`--protocol paper`，按`configs/paper_cases.json`保存的实际粒子数、更新轮数和原始证据摘要运行；默认`adaptive`用于新案例。历史论文部分案例曾依据定位稳定性增加粒子数，因此不能假设全部案例固定为256粒子。该清单不含真实缺陷位置或分类标签。参数实验仍按各参数的指定网格运行。

新基线与定位实验默认写入`outputs`。公开`experimental_results`目录只保留三种缺陷层和六系统的检测工作簿，不用它保存新运行、日志或中间数据。
