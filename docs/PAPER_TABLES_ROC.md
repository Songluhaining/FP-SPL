# 单缺陷论文表格与曲线

正式文件在[结果目录](../experimental_results/paper_assets/single-current-20261129/)。

- `single_f1_acc.tex`：沿用用户的双类别表格，统一替换为当前联合模型，重新计算总计。
- `single_pre_rec.tex`：同样格式的精确率、召回率表格。
- `review_tables.pdf`：ACM小开本期刊模板的三页编译预览，已检查无表格越界。
- `roc_input.csv`：真实连续分数、类别、配置、版本折；不填补缺失分数。
- `figures/roc_single_fold-mean.pdf`：六系统曲线矢量图；同时提供可编辑矢量格式及400像素每英寸位图。

PULP列保持原表对应的等量代理负例抽样版本，与用户提供论文第11页的等量抽样说明一致；不是本地源码默认5%抽样结果。它仍是本地实现的既有版本折外预测，不能据此声称与论文中的袋外平均实现完全一致。论文描述袋外平均，本地实现使用按代理负例训练准确率加权的集成；该差异应在复现说明中保留。

表格覆盖338个单缺陷案例、11465个原本通过配置，类别1为假通过。总计先合并所有配置再计算，不平均各系统百分数。原表银行账户、电梯、邮件和图处理的JBI-FPPD均含旧版结果，已统一为当前版本；考试数据库和压缩的准确率恰好保持不变。

CLAP在考试数据库有61个配置无法正常评分，表格保留已归档的真通过回退预测，并在表注披露；曲线仅使用所有方法共同有分数的配置。考试数据库剩余262个共同配置没有假通过正例，因此不绘制虚构曲线或曲线面积。

```powershell
python -m fp_research.evaluation.paper_assets --output experimental_results/paper_assets/new-run
python tools/plot_roc_tosem.py --input experimental_results/paper_assets/new-run/roc_input.csv --output experimental_results/paper_assets/new-run/figures
```

绘图代码为[tools/plot_roc_tosem.py](../tools/plot_roc_tosem.py)。默认逐版本折计算曲线，再对可评价折等权平均，避免直接混合不同模型的未经校准支持向量机分数。总图也是各可评价系统折的平均，不能解释为表格的微平均指标。曲线面积使用各折面积的算术平均；折间标准差不解释为置信区间。

绘图采用衬线字体、色觉友好配色、不同线型、嵌入字体和矢量输出。这是适合论文排版的样式选择，并非声称期刊强制指定这些颜色。可选`--aggregation pooled`输出合并分数曲线，但其支持向量机分数跨折、跨系统可比性需要额外说明。
