# 提交前重构记录

本文中的历史标签和备份路径仅适用于原始本地研究仓库，不随公开提交版发布。公开仓库仅包含整理后的活动源码和正式实验输入。

重构前版本标签：`archive/pre-submission-20261209`。未提交绘图修改、调试文件和其他未跟踪文件在清理前已备份到`result/submission-backup-20261209/working-state.zip`，逐文件摘要在同目录`manifest.json`；原有已修改论文图片没有被覆盖。

本次清理按依赖关系删除旧单故障模型、历史系统队列、试跑/恢复批处理、已被统一入口替代的评价脚本及仅针对旧脚本的测试。具体清单见`submission_cleanup.json`。不会把这些脚本移进新的活动源码目录制造第二套入口。

核心数学实现四个文件保持原字节：`detection/model.py`、`evidence.py`、`ablations.py`、`parameter_sampler.py`。四项消融函数直接从已核验原实现提取到`experiments/variants.py`。普通活动源码统一格式，官方VARCOP快照保持不变。

入口拆分为原始数据运行、结果核验复算、绘图。路径配置集中在`configs`，新运行支持集中输出，原始配置报告保持只读。定位默认来源更新为六系统正式主表，覆盖GPL和ZipMe多缺陷。

本次没有重跑所有系统实验，没有修改历史论文预测或调参。通过核心测试、真实GPL案例入口、逐方法分数对照及论文统计复算检查行为；具体验证命令、结果和摘要在`submission_verification.json`。

恢复旧脚本可用：

```powershell
git show archive/pre-submission-20261209:fp_research/experiments/gpl_ablation_completion.py
```

历史结果中的源码摘要应与对应历史提交比较，不能与格式化后的新源码直接比较。旧研究记录仍是可追溯的实验数据，不是推荐执行入口。

新增论文实际计算设置清单`configs/paper_cases.json`，覆盖1570案例；默认自适应预算与论文复现预算分开，防止重新计算时因粒子数量不同而误认为算法行为改变。输入摘要不同或案例未登记时拒绝套用论文设置。
