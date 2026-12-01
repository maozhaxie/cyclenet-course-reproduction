# 实验数据来源

## ETTh1

数据由 Haoyi Zhou 等在 [Electricity Transformer Dataset](https://github.com/zhouhaoyi/ETDataset) 中公开。课程电子包随附的 ETTh1.csv 是原始文件的完整、未修改副本。GitHub 版在首次运行时从相同的[固定提交](https://github.com/zhouhaoyi/ETDataset/blob/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv)下载；也可把原始 CSV 置于本目录进行离线实验。

原文件 SHA-256 为 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`。数据发布方采用 [Creative Commons Attribution–NoDerivatives 4.0 International](https://creativecommons.org/licenses/by-nd/4.0/)，详见[数据仓库许可与免责声明](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/LICENSE)。

## Electricity

Artur Trindade 向 UCI 发布了葡萄牙 370 位客户的 15 分钟负荷观测，数据使用 CC BY 4.0。本项目读取 Lai 等人发布的 321 通道小时级基准，共 26,304 行。训练缺省文件名为 `data/electricity.txt.gz`，课程电子包附带该压缩文件的未改动副本。文件校验针对压缩后的原始字节，SHA-256 为 `3c4c069588198c1fcc95cace7bb69c99922129edfd673b7286661dad20badefa`。[UCI 原始数据、署名及许可](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) · [LSTNet 固定版本数据](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/7f402f185cc2435b5e66aed13a3b560ed142e023/electricity/electricity.txt.gz)

该数值矩阵不含日期列。实验按带日期的 Monash 小时档案重建基准日历，首行归入 2012-01-01（星期日）的 00 时小时桶，随后每行推进一小时。Monash 压缩档的 MD5 为 `18096614662b02640d265ad2a6a416bd`，321 条序列的数值与训练文件逐元素一致。星期分组只按此小时日历计算，未编码节假日。[Monash Hourly 档案及引用](https://zenodo.org/records/4656140) · [GluonTS 的小时索引约定](https://github.com/awslabs/gluonts/blob/dev/src/gluonts/dataset/repository/_lstnet.py)

THUML 公开 CSV 里相同数值矩阵的起点标签为 2016-07-01 02:00（星期五）。我们对三份档案的所有 8,443,584 个值核验了内容和顺序，另在 UCI 格式的四天、11 个客户样本上验证了 1,056 个小时值的对齐。三个档案的固定下载链接、SHA-256 及样本范围均在[校验记录](../results/calendar_audit.json)中。下载记录中的 Monash ZIP 和 THUML CSV 后，可运行以下命令独立复核：

```bash
python scripts/audit_electricity_calendar.py --lstnet data/electricity.txt.gz --monash electricity_hourly_dataset.zip --thuml electricity.csv --output rerun/calendar_audit.json
```

若还持有原始 15 分钟文本，可追加 `--uci LD2011_2014.txt` 检查首 96 小时。三方档案和原始文本只在独立检查日历时使用，训练和权重复核只需前述 LSTNet 压缩文件。
