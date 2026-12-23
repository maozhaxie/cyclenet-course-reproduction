# 多步电力负荷预测中的周期参数共享——基于 CycleNet 的周内分组与跨数据集验证

本项目复现 NeurIPS 2024 论文 *CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns* 的线性模型，并检验预测未来四天时是否需要为每周七天分别学习用电规律。实验在 ETTh1 的 7 个变压器观测通道和 Electricity 的 321 个客户上，使用过去 96 小时预测未来 96 小时，比较共享日模板、工作日／周末双模板和完整周模板。每种可训练方法均使用三个种子。

在 ETTh1 上，共享日模板的平均测试 MSE 最低（**0.38085**），加入完整周模板后升至 0.39996。在 Electricity 上，完整周模板的平均 MSE 最低（**0.14139**）。工作日／周末双模板为 0.15145，相对日模板取得了完整周模板 **80.27%** 的 MSE 降幅。该比例对应本实验固定的训练预算、数据切分与 96 小时预测任务。[跨数据集实测结果](results/template_comparison/summary.csv)

**第一部分　原论文复现**　ETTh1 的无模板消融、共享日模板与完整周模板对应[原论文表 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/bfe7998398779dde03cad7a73b1f81b6-Paper-Conference.pdf#page=8)。报告表 2 分列原文与本地 MSE，另用[原论文附录表 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/bfe7998398779dde03cad7a73b1f81b6-Paper-Conference.pdf#page=19)核对日模板的五种子均值。表 3 中的两项朴素基线和图 1、图 2 是本项目补做的分析。

**第二部分　自主实验**　用星期和小时选取两张日模板，检验周末单独建模是否有益。48 槽指两组各 24 个小时，按周重复。表 4、表 5 对照周末分组和周二周三分组。表 6、表 7 及图 3、图 4 分析跨数据集差异。Electricity 采用客户抽样训练，全部客户参与评价，日模板和完整周模板是按本次预算重新训练的对照。

**阅读和提交**　[中文报告 PDF（打印版）](report/CycleNet-研究报告.pdf) · [Word（公式可编辑）](report/CycleNet-研究报告.docx) · [三种模板的跨数据集结果](results/template_comparison/summary.csv) · [ETTh1 复现、消融与分组](results/summary.csv) · [Electricity 逐种子明细](results/electricity/metrics.csv) · [公开仓库](https://github.com/maozhaxie/cyclenet-course-reproduction)

**代码入口**　[一键核验](verify_all.py) · [ETTh1 训练](run_experiment.py) · [ETTh1 完整周模板](etth1_weekly.py) · [Electricity 训练](experiments/electricity/forecast.py)

**研究过程**　[从论文到提交的项目工作流](workflow/项目工作流.md) · [个人技能：核验时序预测结论](skills/forecast-claim-audit/SKILL.md)。前者包含研究卡、对照设计、执行顺序和排错方法，后者可以单独检查“误差下降了多少”之类的具体说法。在课程包中，技能文件位于 `03_报告附件/我的专属skill.md`。课程包另附与报告直接相关的 Agent 指令对话。

## 1　获取代码并配置环境

以下命令均在仓库根目录执行。训练与权重复核只需 CPU，不需要配置 CUDA。本次实验使用 **Python 3.10.22、PyTorch 2.6.0+cpu、NumPy 2.2.5、pandas 2.3.3**，运行平台为 Windows x86-64，处理器 Intel Core i5-1135G7。脚本固定 PyTorch 算子内线程数为 2，算子间线程数为 1，并启用确定性算法。跨操作系统、CPU 指令集、数学库或 PyTorch 版本时，浮点归约与早停轮次可能改变。[实测环境](results/environment.json)

```bash
git clone https://github.com/maozhaxie/cyclenet-course-reproduction.git
cd cyclenet-course-reproduction
```

如使用 Conda，可创建并激活专用环境。已有 Python 3.10 的读者也可以在自己的虚拟环境内执行后续 pip 命令。

```bash
conda create -n cyclenet-course python=3.10.22 pip -y
conda activate cyclenet-course
python -m pip install --upgrade pip
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
python -m pip install -r requirements.txt
python -m pip check
```

第一条安装 PyTorch 的命令选定 CPU 构建，下一条命令补齐训练依赖。最后一条检查环境中的包依赖是否一致。

如需同时锁定 Windows 上的间接依赖，安装 CPU 版 PyTorch 后执行 `python -m pip install -r requirements.txt -c environment/windows-cpu-constraints.txt`。该[版本清单](environment/windows-cpu-constraints.txt)由完成重训与作图的全新环境导出。

### 先复核全部结果

安装完成后，执行一条命令即可重评分两数据集上的 24 份模型权重、两项确定性基线，并重算配对区间。

```bash
python verify_all.py
```

首次运行会校验并按需获取两个固定版本的数据文件。通过后应显示 `Passed: 24 checkpoints, 2 deterministic baselines and 88,260 origin errors.`。可选的 `python verify_all.py --tables-only` 只需 NumPy 和 pandas，用保存的误差核对统计表，不加载权重。两种模式都在临时目录写入复核结果。

**阅读结果**　报告表 2、表 3 的本地结果对应 `results/summary.csv` 与 `results/etth1_weekly/summary.csv`。表 4 补充 `results/by_day.csv` 的分组均值，表 5 采用 `results/block_intervals.csv` 中涉及周末双模板的两项比较。表 6 见 `results/template_comparison/summary.csv`，表 7 见 `results/electricity/by_day.csv`。按式（14）重新加权时，ETTh1 的周末占总体误差增量的 74.82%，Electricity 的周末占总体误差降幅的 59.79%。两组变化方向不同。

## 2　从发布权重复算 ETTh1 原实验

```bash
python verify_results.py --output rerun-check/origin_mse.csv
```

首次运行会下载 ETTh1 原始 CSV 并保存在 `data/ETTh1.csv`。脚本用 SHA-256 核对原始文件字节，随后检查列顺序、逐小时的时间连续性，以及所有观测值是否有限。课程包已将原始 CSV 放入该位置。也可通过 `--data 路径/ETTh1.csv` 指定本地副本。如果校验值不同，请从固定版本重新保存原始文件，电子表格软件另存可能改变字节。公共仓库通过下载脚本取得原始数据。[固定版本原始数据](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv)

```text
ETTh1.csv SHA-256
f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066
```

复核脚本加载 12 份模型权重，重新计算 2 个确定性基线，用全部测试窗口核对 14 行 MSE／MAE 和 6 个模型汇总；对于训练模型，还校验跨种子的样本标准差。通过时显示 `Verified 14 runs and 6 model summaries. Wrote 33420 origin-level rows.`。参数 `--output` 将逐起点误差写入单独目录。

可选的模型一致性检查使用作者固定提交的 [CycleNet.py](https://raw.githubusercontent.com/ACAT-SCUT/CycleNet/d807e51fc2dcd143885ee639d97965a7ab0926f4/models/CycleNet.py)。将原始文件下载为 `upstream_CycleNet.py`，在上方命令末尾添加 `--upstream-model upstream_CycleNet.py`。脚本先核验代码指纹，再让两套模型共享同一组线性头与非零模板参数，在七个窗口起点逐元素比较预测。本机最大绝对差为 0。

## 3　从头训练 ETTh1 日模板、消融与两种分组

使用独立输出目录，既可保留论文报告引用的结果，也方便逐项核对。首次执行需要下载数据，已经有本地副本时可离线运行。

```bash
python run_experiment.py --out rerun
python verify_results.py --results rerun --output rerun/origin_mse.csv
python scripts/block_analysis.py --results rerun
```

训练结束后，在 `rerun/summary.csv` 查看总体结果，`rerun/metrics.csv` 查看每次运行，`rerun/weights/` 查找验证集选出的模型。以下命令按模型名核对发布结果与本次重跑的 MSE／MAE 均值。

```bash
python -c "import pandas as pd; cols=['mse_mean','mae_mean']; a=pd.read_csv('results/summary.csv').set_index('model')[cols].sort_index(); b=pd.read_csv('rerun/summary.csv').set_index('model')[cols].sort_index(); pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-5,atol=1e-7); print('Summary comparison passed')"
```

另在全新 Python 3.10.22 虚拟环境中，按上方步骤安装 CPU 版依赖，运行 `pip check` 通过。重新下载原始数据，复核发布权重，从头训练，再复核新权重并重算时间块区间后，十份结果 CSV（汇总、逐种子、训练历史、三种分项指标、示例预测与历史、逐起点误差、时间块区间）均与发布结果逐字节一致。上面的容差核对方便在其他 CPU 环境中判断差异。若出现差异，先核对数据摘要和软件版本，再查看逐种子结果、验证损失和最佳轮次。

## 4　ETTh1 数据与训练协议

ETTh1 含 17,420 条连续小时观测，始于 2016-07-01 00:00，终于 2018-06-26 19:00。输入和输出均包含 HUFL、HULL、MUFL、MULL、LUFL、LULL 六个负荷通道以及油温 OT。每次向前滑动 1 小时。沿用作者数据加载器的固定分段，使用前 14,400 行，余下 3,020 行未纳入本次基准。[原始变量说明](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07) · [作者数据加载器](https://github.com/ACAT-SCUT/CycleNet/blob/d807e51fc2dcd143885ee639d97965a7ab0926f4/data_provider/data_loader.py)

| 分区 | 行索引（从 0 计，左闭右开） | 首个预测目标时间 | 窗口数 |
|---|---|---|---:|
| 训练 | [0, 8640) | 2016-07-05 00:00 | 8,449 |
| 验证 | [8640, 11520) | 2017-06-26 00:00 | 2,785 |
| 测试 | [11520, 14400) | 2017-10-24 00:00 | 2,785 |

每个窗口的 96 个目标小时全部属于对应分区。验证与测试的首个窗口各向前取 96 小时可见历史。全局标准化按通道使用训练段均值及**总体标准差**（分母为训练行数）。网络内再对每条历史窗口、每个通道单独计算均值和**样本方差**（分母为 95），除以 `sqrt(var + 1e-5)`，输出端按该输入窗口的统计量还原。测试 MSE 与 MAE 在全局标准化尺度上，等权汇总 2,785 × 96 × 7 = 1,871,520 个预测误差。相邻窗口覆盖相同目标时刻，统计分析按预测起点处理这种依赖。[实际切分和标准化统计量](results/dataset.json)

四种训练模型使用相同线性头、配对初始化与打乱种子 2024、2025、2026。Adam 的初始学习率为 0.01，前 4 轮维持不变，从第 5 轮起每轮乘 0.8。每轮打乱 8,449 个训练窗口，取 33 个完整批次（每批 256），丢弃最后 1 个。最小化均方误差，训练至多 30 轮，验证集 MSE 连续 5 轮未严格下降即早停，并恢复最佳权重。验证与测试包含全部窗口。原作者 ETTh1 脚本覆盖 5 个种子和 4 个预测长度，作者验证加载器会打乱并丢弃尾批。ETTh1 复现固定预测长度 96，使用三个种子，并以全量验证集选模。[作者实验脚本](https://github.com/ACAT-SCUT/CycleNet/blob/d807e51fc2dcd143885ee639d97965a7ab0926f4/scripts/CycleNet/Linear-Input-96/etth1.sh)

## 5　ETTh1 对比、消融与自设实验

| 代码中的模型 | 实验作用 | 参数量 | 测试 MSE | 测试 MAE |
|---|---|---:|---:|---:|
| `persistence` | 将最后一小时的值外推至全窗口 | 0 | 1.294371 | 0.713181 |
| `seasonal24` | 重复最近 24 小时的观测 | 0 | 0.512225 | 0.433303 |
| `linear` | 消融日模板，保留窗口归一化和共享线性头 | 9,312 | 0.386588 | 0.394201 |
| `daily` | CycleNet/Linear，每个通道学习一个 24 小时模板 | 9,480 | **0.380852** | **0.391923** |
| `weekend` | 课程扩展，周六日与周一至五各用一张日模板 | 9,648 | 0.387732 | 0.396054 |
| `tue_wed` | 等参数量对照，按周二、周三与其余五天分组 | 9,648 | 0.387524 | 0.397337 |

`daily` 先减去对应历史相位的模板，用所有通道共享的线性头预测残差，再加回未来小时对应的模板。两种分表实验对每个历史和未来时刻按公开时间戳查表，可以处理跨日窗口。工作日／周末只按星期分类，未纳入法定假期和调休安排。三种子平均结果中，日模板比无模板降低 MSE 约 1.48%。周末分表相对日模板的 MSE 增加约 1.81%，等容量对照同样没有提高总体精度。原论文对应的 CycleNet/Linear 报告值为 MSE 0.378、MAE 0.391。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/bfe7998398779dde03cad7a73b1f81b6-Paper-Conference.pdf)

`summary.csv` 中的 `mse_sd` 和 `mae_sd` 是三个随机种子的**样本标准差**（分母 2）；确定性基线只有一个值，标准差留空。它衡量训练随机性。`block_intervals.csv` 给出条件于三组已训练权重的时间块重采样区间，衡量对测试时段构成的敏感性。程序先按相同预测起点和种子求 MSE 差，再对种子取均值，对相邻预测起点做循环块重采样（块长 96／168 小时，各 5,000 次，随机种子 20261130）。两种块长下，日模板减无模板的 95% 百分位区间均低于零；周末分表减日模板的区间均跨零，当前测试段不足以判定稳定劣势。[区间明细](results/block_intervals.csv)

## 6　新增实验：Electricity 和 ETTh1 的三种周内模板

保持 96 小时输入和 96 小时输出不变，分别比较每个客户或通道的 24 槽日模板、48 槽工作日／周末模板和 168 槽完整周模板。ETTh1 新补跑 3 份完整周模型，另两种直接复用原有同协议的权重。Electricity 三种模型均以种子 2024、2025、2026 独立训练。结果见[两数据集汇总](results/template_comparison/summary.csv)、[配对时间块区间](results/template_comparison/block_intervals.csv)及[报告图 4](report/CycleNet-研究报告.pdf)。

| 数据集 | 模板 | 总参数量 | 测试 MSE | 测试 MAE |
|---|---|---:|---:|---:|
| ETTh1 | 共享日 `daily` | 9,480 | **0.380852** | **0.391923** |
| ETTh1 | 工作日／周末 `weekend` | 9,648 | 0.387732 | 0.396054 |
| ETTh1 | 完整周 `weekly` | 10,488 | 0.399960 | 0.404256 |
| Electricity | 共享日 `daily` | 17,016 | 0.192367 | 0.274423 |
| Electricity | 工作日／周末 `weekend` | 24,720 | 0.151449 | 0.243706 |
| Electricity | 完整周 `weekly` | 63,240 | **0.141389** | **0.234444** |

表中为三个种子的均值，指标越小越好。Electricity 上，双模板与完整周模板分别使日模板的 MSE 降低 **21.27%** 和 **26.50%**。两者的绝对降幅之比为 (0.192367 − 0.151449) / (0.192367 − 0.141389) ≈ **80.27%**。双模板的总参数量比完整周模板少 **60.91%**，但仍多出 0.01006 的 MSE；按 168 小时块重采样，该差值的 95% 区间为 [0.00830, 0.01149]。这些数值描述模板容量和预测精度的取舍。ETTh1 上完整周模板比日模板高出 0.01911，区间为 [0.00536, 0.03424]，因此在该数据集上没有可供双模板保留的完整周模板收益。[逐种子结果](results/electricity/metrics.csv) · [区间估计](results/template_comparison/block_intervals.csv)

**先核验发布权重**。完成第 1 节的环境安装，在项目根目录运行：

```bash
python etth1_weekly.py --verify
python experiments/electricity/verify.py
```

第一条命令会在需要时自动取得 ETTh1 数据，重载三份完整周模板权重，核对 8,355 个逐起点 MSE。第二条命令从固定版本下载约 18 MB 的 `data/electricity.txt.gz` 并检查 SHA-256；课程电子包已附该原文件。每份 Electricity 权重在 5,165 个测试起点、96 个提前量及全部 321 个客户上评分，即 159,164,640 个误差。九次运行共有 46,485 个逐起点 MSE。作者的压缩矩阵未附时间戳，星期标签依据数值对齐的 Monash 档案重建，首小时为 2012-01-01 00:00（周日）。[数据说明](data/README.md) · [数值与日历核对记录](results/calendar_audit.json)

**另存并重训**。以下命令为 ETTh1 和 Electricity 分别设立输出目录。重新生成对比图需要指定版本的 Matplotlib。

```bash
python etth1_weekly.py --out rerun/etth1_weekly
python experiments/electricity/forecast.py --out rerun/electricity
python experiments/electricity/verify.py --results rerun/electricity
python -m pip install matplotlib==3.10.8
python scripts/compare_templates.py --etth1-weekly rerun/etth1_weekly --electricity rerun/electricity --out rerun/comparison --figure rerun/figures/template-comparison.png
```

最后一条默认对照发布版 ETTh1 日模板与双模板结果；若已按第 3 节重训这些模型，追加 `--etth1 rerun`。仅需由发布的逐起点数据重建汇总及图时，可直接运行 `python scripts/compare_templates.py --out rerun/comparison --figure rerun/figures/template-comparison.png`。

本机在不含数据与缓存的干净克隆中，用第 1 节的环境完成了 ETTh1 完整周模板的三种子重训，并用 `python etth1_weekly.py --out rerun/etth1_weekly --verify` 复核新权重。重训的 `metrics.csv`、`summary.csv`、`history.csv` 和 `origin_mse.csv` 均与发布文件逐字节一致。

**Electricity 的计算预算**。训练、验证、测试各含 18,412、2,632、5,260 行，分别对应 18,221、2,537、5,165 个起点。每轮随机打乱训练起点，取 284 个完整批次，每批 64 个起点，尾部 45 个起点略去。每个入选起点均匀抽取 16 个互异客户，因此每轮使用 284 × 64 × 16 = 290,816 个「起点－客户」训练样本，占全量 18,221 × 321 = 5,848,941 个组合的 **4.97%**。每轮覆盖全部 321 名客户，但同一客户只在部分起点参与梯度更新。同一种子下三种模型共用初始化的线性头、起点顺序和客户抽样；验证和测试均覆盖全部起点与全部客户。此预算下的模型比较与作者全通道训练的论文数值应分开解读。[实际训练配置](results/electricity/config.json) · [逐轮训练与全量验证损失](results/electricity/history.csv)

初始学习率为 0.01，最多训练 30 轮；全量验证 MSE 连续 5 轮未改善时早停并恢复最佳轮次。CPU 训练中断后，在相同代码、数据与环境下对同一个自建输出目录重复执行训练命令，可从上次保存的轮次继续。需要重新开始时指定新的空目录。

在前述 CPU 上，Electricity 九组训练各自的计时合计约 **25.6 分钟**，包含每轮的验证。部分运行并行，合计时间不能当作整套流程的挂钟耗时；下载和准备数据、最终全量测试及独立重评分还需另外计时。

## 7　按需重画图表和重建报告

报告内的四幅黑白图按中文论文格式绘制。图 1 和图 2 比较复现模型与基线的提前量误差和油温预测，图 3 为各通道误差变化，图 4 为两个数据集的模板比较。单独导出图片时执行下列命令，可将 `--results results` 换为包含完整重训记录的目录。

```bash
python -m pip install matplotlib==3.10.8
python scripts/make_figures.py --results results --out rerun/figures
python scripts/compare_templates.py --out rerun/comparison --figure rerun/figures/template-comparison.png
```

如需重建可编辑报告，请安装 Pandoc 3.8 或更新版并加入 PATH。代码使用已交付的 Word 作为封面和格式参照，读取 `report/` 下五份 Markdown 与 LaTeX 稿源，按 `results/` 中的实验记录在临时目录重画图片并嵌入正文。运行后打开 `rerun/CycleNet-研究报告.docx`。目录根据前两级标题生成，页码沿用模板中同名标题的上次排版结果。如修改稿源、字体或纸张，在 Word 中按 Ctrl+A 后按 F9 更新页码，再导出 PDF。报告正文的数值来自本次实验，若更换结果，应同步修订稿源和分析。

```bash
pandoc --version
python -m pip install python-docx==1.2.0 matplotlib==3.10.8
python scripts/build_report.py
```

脚本默认读取仓库的 `report/CycleNet-研究报告.docx`，课程包中自动查找相邻的 `01_研究报告`。也可用 `--template` 指定同版式的报告副本，用 `--out` 改变输出路径。仓库版封面不含个人信息，课程提交版保留已填写的四栏。用其他轮次重新绘图时，可传入 `--results rerun`，目录内应同时包含 ETTh1 主实验、`etth1_weekly/` 和 `electricity/` 的完整记录。表格、摘要与结论需同步核对并修改 Markdown 稿源。发布版用 Windows 上的 Microsoft Word 导出 PDF，正文使用宋体、黑体和 Times New Roman。若绘图环境缺少可用的中文字体，脚本自动采用英文坐标与图例。重建中文图可安装宋体或 Noto Serif CJK SC。

## 8　文件索引

| 位置 | 内容 |
|---|---|
| [dataset.py](dataset.py) | 下载并校验数据、训练段标准化、窗口和日历索引 |
| [model.py](model.py) | 线性 CycleNet、无模板消融、两种日历分组和确定性基线 |
| [run_experiment.py](run_experiment.py) · [verify_results.py](verify_results.py) | 完整训练、早停和测试；从权重独立重算 |
| [requirements.txt](requirements.txt) | 训练与复核使用的三个直接依赖 |
| [results/weights](results/weights) | 四个训练模型各三个最佳验证轮次的 PyTorch 权重 |
| [summary.csv](results/summary.csv) · [metrics.csv](results/metrics.csv) · [history.csv](results/history.csv) | 跨种子均值与标准差、逐种子指标与最佳轮次、逐轮训练和验证曲线 |
| [by_channel.csv](results/by_channel.csv) · [by_lead.csv](results/by_lead.csv) · [by_day.csv](results/by_day.csv) | 按通道、预测步长及实际目标时刻的工作日／周末汇总 |
| [example.csv](results/example.csv) · [example_history.csv](results/example_history.csv) | 固定窗口的油温预测、真实未来值和历史 |
| [origin_mse.csv](results/origin_mse.csv) · [block_intervals.csv](results/block_intervals.csv) | 四个训练模型逐种子、逐起点的 MSE，以及配对时间块分析 |
| [etth1_weekly.py](etth1_weekly.py) · [ETTh1 完整周模板结果](results/etth1_weekly/) | 沿用原实验训练循环，补跑完整周模板并核对三份权重 |
| [Electricity 训练](experiments/electricity/forecast.py) · [独立核验](experiments/electricity/verify.py) · [权重和结果](results/electricity/) | 三种模板、九次运行，逐客户／提前量／目标日型和预测起点数据 |
| [跨数据集分析](scripts/compare_templates.py) · [汇总和配对区间](results/template_comparison/) | 两个数据集的三种模板，并列给出 96／168 小时时间块区间 |
| [scripts](scripts) · [report](report) | 结果统计、制图与 Word 构建脚本、五份正文稿源及可打印报告 |
| [项目工作流](workflow/项目工作流.md) · [独立技能](skills/forecast-claim-audit/SKILL.md) | 跨论文的复现步骤与逐条实验结论核验方法 |
| [上游代码与许可](licenses/README.md) · [数据与许可](data/README.md) | 作者代码归属及 Apache 2.0 许可，ETTh1 和 Electricity 的来源、许可与日历依据 |

CycleNet 的残差周期预测方法与线性架构归原作者。课程工作包括按公开实现重写实验入口、运行部分基准、设计日历分组和等容量对照、保存权重和逐起点误差并分析适用边界。论文作者为 Shengsheng Lin、Weiwei Lin、Xinyi Hu、Wentai Wu、Ruichao Mo、Haocheng Zhong。ETTh1 数据来自 Zhou 等发布的 ETDataset，在引用 ETTh1 时亦应引用其 Informer 论文。[作者代码固定版本](https://github.com/ACAT-SCUT/CycleNet/tree/d807e51fc2dcd143885ee639d97965a7ab0926f4) · [Informer 正式论文](https://doi.org/10.1609/aaai.v35i12.17325)
