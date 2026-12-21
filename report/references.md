# 参考文献

[1] Lin S, Lin W, Hu X, Wu W, Mo R, Zhong H. [CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns](https://proceedings.neurips.cc/paper_files/paper/2024/file/bfe7998398779dde03cad7a73b1f81b6-Paper-Conference.pdf). NeurIPS, 2024, 37.

[2] ACAT-SCUT. [CycleNet 官方实现](https://github.com/ACAT-SCUT/CycleNet/tree/d807e51fc2dcd143885ee639d97965a7ab0926f4). GitHub, d807e51. [模型](https://github.com/ACAT-SCUT/CycleNet/blob/d807e51fc2dcd143885ee639d97965a7ab0926f4/models/CycleNet.py)、[数据加载器](https://github.com/ACAT-SCUT/CycleNet/blob/d807e51fc2dcd143885ee639d97965a7ab0926f4/data_provider/data_loader.py)、[ETTh1](https://github.com/ACAT-SCUT/CycleNet/blob/d807e51fc2dcd143885ee639d97965a7ab0926f4/scripts/CycleNet/Linear-Input-96/etth1.sh) 与 [Electricity](https://github.com/ACAT-SCUT/CycleNet/blob/d807e51fc2dcd143885ee639d97965a7ab0926f4/scripts/CycleNet/Linear-Input-96/electricity.sh) 实验脚本.

[3] 中国计算机学会. [中国计算机学会推荐国际学术会议和期刊目录·人工智能](https://www.ccf.org.cn/Academic_Evaluation/AI/).

[4] Zeng A, Chen M, Zhang L, Xu Q. [Are Transformers Effective for Time Series Forecasting?](https://doi.org/10.1609/aaai.v37i9.26317) AAAI, 2023, 37(9), 11121–11128.

[5] Lin S, Lin W, Wu W, Chen H, Yang J. [SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters](https://proceedings.mlr.press/v235/lin24n.html). ICML, 2024, 235, 30211–30226.

[6] Nie Y, Nguyen N H, Sinthong P, Kalagnanam J. [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/html/2211.14730v2). ICLR, 2023.

[7] Liu Y, Hu T, Zhang H, et al. [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/html/2310.06625v4). ICLR, 2024.

[8] Kim T, Kim J, Tae Y, et al. [Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift](https://openreview.net/pdf?id=cGDAkQo1C0p). ICLR, 2022.

[9] Zhou H, et al. [Electricity Transformer Dataset, ETTh1](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07). ETDataset, 1d16c8f.

[10] Lin S, Lin W, Hu X, et al. [CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns](https://arxiv.org/abs/2409.18479v2). arXiv:2409.18479v2, 2024.

[11] Trindade A. [ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014). UCI, 2015. DOI 10.24432/C58C86. [原始格式抽查文本](https://huggingface.co/spaces/affine/Time_Series_Model/blob/348f6fc414995c08f0eacbde92e87324ec5de9bc/data/LD2011_2014.txt).

[12] Lai G, Chang W, Yang Y, Liu H. Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks. SIGIR, 2018. [小时级数据](https://github.com/laiguokun/multivariate-time-series-data/tree/7f402f185cc2435b5e66aed13a3b560ed142e023).

[13] Godahewa R, Bergmeir C, Webb G, et al. [Electricity Hourly Dataset](https://zenodo.org/records/4656140). Zenodo, Version 3. DOI 10.5281/zenodo.4656140.

[14] THUML. [Time-Series-Library, Electricity 小时级数据表](https://huggingface.co/datasets/thuml/Time-Series-Library/blob/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/electricity/electricity.csv). Hugging Face, 2b66e59.

# 电子附件与代码获取

电子版分为三个目录。01_研究报告内含可编辑稿和打印稿。02_完整代码内含全部 Python 源码、运行环境、两份基准数据和训练结果。进入该目录，按 README.md 安装依赖后运行 python verify_all.py，即可重新加载 24 份权重，复核两项基线与配对误差区间。

表 8　电子附件中的关键文件

| 所在目录 | 文件或入口 | 用途 |
|:---|:---|:---|
| 02_完整代码 | run_experiment.py | ETTh1 复现及两种自主分组 |
| 02_完整代码 | etth1_weekly.py | ETTh1 完整周模板复现 |
| 02_完整代码 | experiments/electricity/forecast.py | 自主实验的跨数据集验证 |
| 03_报告附件 | 项目工作流.md | 从论文核对到打包验收 |
| 03_报告附件 | Agent关键指令对话.md | 原始任务指令及执行摘录 |
| 03_报告附件 | 我的专属skill.md | 独立核验时序预测结论 |

## 实验结果的核对方法

第一部分的原文数值见文献[1]表 6、表 7。进入 02_完整代码的 results 目录，表 1 对应 dataset.json，表 2 和表 3 的本地结果对应 summary.csv 与 etth1_weekly/summary.csv。图 1 和图 2 分别取自 by_lead.csv 和首个测试窗口的预测记录。

第二部分的表 4 对应 summary.csv 和 by_day.csv，表 5 对应 block_intervals.csv。图 3 的分通道结果见 by_channel.csv。表 6 和图 4 对应 template_comparison/summary.csv，表 7 对应 electricity/by_day.csv。

若只核对统计量，运行 python verify_all.py --tables-only 即可从已保存的误差重新生成区间。核查双模板的收益时，先看两种数据上分母的正负，再按式（13）和式（14）分别计算误差降幅比和周末贡献比例。两者使用不同的分母。

四幅图都由上述实验记录生成。绘图程序位于 scripts 目录，重建报告时会在临时目录生成图像并嵌入 Word。原始数据、处理细节及授权见 data/README.md。在线版本通过下列仓库获取，首次运行时按固定版本下载数据。

代码仓库　[https://github.com/maozhaxie/cyclenet-course-reproduction](https://github.com/maozhaxie/cyclenet-course-reproduction)
