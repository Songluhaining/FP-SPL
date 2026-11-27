# 故障组定位与配置分类差异审计

本次只增加独立核查代码及结果，不修改主方法、原始数据或历史实验文件。核查范围为当前实际清单1054个案例、16790个原本通过配置，排除GPL和ZipMe多缺陷；这不是论文中尚待提供筛选规则的另一份案例清单。

详细结论见[审计报告](../experimental_results/projection_audit/20261127/审计结论.md)，逐配置结果见[configurations.csv](../experimental_results/projection_audit/20261127/configurations.csv)，当前模型与旧模型分别见[版本对照](../experimental_results/projection_audit/20261127/model_version_comparison.csv)。本轮配置分数与RQ3使用完全相同的粒子。

核查发现：不同语句组如果被编入相同产品，即使组定位错误，也可能产生正确的配置分类。GPL第134号案例提供了实际例证。同时，旧版单故障诊断的分类成绩不能用于说明当前联合模型的表现。当前联合模型仍有分类优势，但单缺陷上简单Op2最高分组的产品包含关系对照更好，不能将分类优势全部归因于联合推断。

9个真实小图的独立精确枚举与采样在首故障组名次和二值分类上一致；这只核验当前离散模型的小图实现。14个组概率数值检查未达标的大图仍保留原状态。源码检查验证的是缺陷位置的映射包含关系，不是全部配置的规格违例重放。

基准比较单列CLAP无分数的1029个配置，并提供三种比较方法均有分数的相同配置子集。版本划分检查未发现相同版本同时进入训练和评价，不代表已经排除基础变异复用。

## 复现

在仓库根目录使用Python解释器。输出目录必须为新的目录，历史结果不能覆盖。

```powershell
python -m fp_research.evaluation.audit_projection --source experimental_results/rq3_group_localization/rq3-final-20261126 --output experimental_results/projection_audit/new-run
python -m fp_research.evaluation.interpret_projection --source experimental_results/rq3_group_localization/rq3-final-20261126 --output experimental_results/projection_audit/new-run
python -m fp_research.evaluation.verify_projection --output experimental_results/projection_audit/new-run
python -m unittest discover -s tests -v
```

第一条核对历史摘要，独立重算配置风险、核对源码位置标签并导出明细；第二条检查比较方法评分覆盖、历史版本差异、真实小图精确结果，并构造频谱最高分组的分类诊断。该诊断是新增的简单对照，不是这些频谱公式原论文已报告的分类器。边际概率相乘对照只替换最终风险汇总，仍使用联合推断得到的边际概率，不代表完整的独立推断消融。

本轮全部44项自动核验通过，见[测试日志](../experimental_results/projection_audit-tests-20261127.log)。结果与摘要复核见[verification.json](../experimental_results/projection_audit/20261127/verification.json)。
