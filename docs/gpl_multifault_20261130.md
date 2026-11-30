# GPL 多缺陷新增实验

输入为用户在G盘补充的图处理系统双缺陷、三缺陷案例。双缺陷190个案例、18,810个配置，其中11,764个原本通过；三缺陷77个案例、7,623个配置，其中3,528个原本通过。ZipMe多缺陷继续暂缓。

## 输入与计算

- 数据位置通过 `configs/datasets.json` 的 `layers.gpl` 设置，GPL单缺陷仍读取D盘，其他系统路径保持原设置。
- 当前联合方法直接调用 `detection.runner.fit`，每个案例独立推断；两种种子核对并按原有规则增加粒子。不读取真实缺陷数、变异日志和评价标签。
- 比较包括CLAP、PULP等量抽样与默认5%抽样，以及此前五种经典分类器。按双、三缺陷层分别进行固定版本五折。经典分类器只在训练版本内划分验证版本选参。
- 切片只在全部相对源码字节、执行语句集合及工具版本相同的条件下复用，未采用近似相似度。51个真实产品的前向、后向切片依赖集合与直接运行一致。新特征入口与原入口在首个案例上的6项和50项特征逐值一致，最大差为0。
- 原始文件只读。切片及完整输入摘要位于G盘各案例的 `.fp_research` 及双缺陷层的共享 `.fp_research/slice-cache`；不复制整套数据集。

## 入口与结果

1. `python -m fp_research.experiments.gpl_multifault joint --workers 4`：当前联合方法。
2. `python -m fp_research.baselines.gpl_slice_cache index --workers 4`：首次建立切片输入索引；已建立索引的运行不要重复此步。
3. `python -m fp_research.experiments.gpl_slice_recover --workers 12`：逐项生成、登记异常和重试精确切片；每个代表产品使用独立调度报告。
4. `python -m fp_research.experiments.gpl_feature_queue --workers 12`：按去重后的文件依赖调度已具备全部切片的案例，实际特征计算入口不变。
5. `python -m fp_research.experiments.gpl_compare truth`：独立评价标签，不进入当前方法。
6. `python -m fp_research.experiments.gpl_driver`：等待准备完成后运行比较方法、汇总及独立统计核验。

结果输出至 `experimental_results/gpl_multifault/20261130`。只有 `verification.json` 标记为通过后，才视为完整比较。最终文件包括逐配置预测、双缺陷与三缺陷及合并指标、混淆矩阵、逐案例稳定性、源码标签核验、论文表格和中文报告。旧实验文件不覆盖，当前过程日志不代表最终实验成绩。

## 已通过的检查

运行 `python -m unittest tests.test_detection_cli tests.test_model tests.test_partitions tests.test_baseline_cache tests.test_classic tests.test_projection_audit -v`，26项通过；新增 `tests.test_gpl_compare` 的2项检查通过，验证了训练标签传递边界、恢复时协议核验及真假通过指标方向。真实小样例的联合推断同种子重放逐粒子一致，两个种子的配置风险最大差为0.015625。
