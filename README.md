# 分类器评价的不确定性

本目录包含两项分类任务的训练、统计推断和逐样本测试预测。原始数据按照发布方许可获取，未收入归档。

## 数据与环境

Fashion-MNIST 来自 [Zalando Research 官方仓库](https://github.com/zalandoresearch/fashion-mnist)，仓库采用 MIT 许可，下载文件逐个校验公布的 MD5。信用卡违约数据由 I-Cheng Yeh 发布于 [UCI 数据集 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，许可 CC BY 4.0；下载使用[公开镜像中的原格式工作簿](https://github.com/marcelortizv/default-credit-card/blob/main/data/default%20of%20credit%20card%20clients.xls)，校验 `src/download_data.py` 中固定的 SHA-256。镜像是分发途径，原始出处仍为 UCI。软件版本见 `results/environment.json` 和 `requirements.txt`，推荐 Python 3.12、CPU。

在项目根目录依次运行：

```text
python -m pip install -r requirements.txt
python src/download_data.py
python src/self_check.py
python src/run_experiment.py --stage all
python src/check_results.py
```

`--stage train` 只训练并保存预测；`--stage inference` 基于保存的预测重算统计结果。现有结果可直接用 `python src/check_results.py` 校验。独立抽样下的功效估计由 `python src/power_planning.py` 生成；AP 精度探索由 `python src/ap_precision.py` 生成。运行这两项分析后，`python src/plot_sample_size_power.py` 生成论文图 2，将区间宽度、固定测试池内的条件检出比例和独立抽样的估计功效并列展示。

## 实验设置

数据划分种子为 2026，训练种子为 42—46；主推断固定使用种子 42，其他种子只用于稳定性诊断。Fashion-MNIST 官方测试集独立于训练文件；官方训练部分进一步划分为 50,000 张训练图和 10,000 张预留图。信用数据分层划分为 18,000 条训练、6,000 条预留、6,000 条测试记录。早停验证从训练部分内部划出；预留数据未参与本文推断。信用数据的标准化只在训练部分拟合。超参数、区间和检验设置见 `configs/experiment.json`，运行代码中的固定值与其一致。

| 文件 | 内容 |
| --- | --- |
| `results/split_fashion.npz`、`split_credit.npz` | 数据划分索引；Fashion 测试索引属于独立文件的索引空间。 |
| `results/<数据集>_<种子>_<模型>.npz` | 20 份逐样本输出：`y`、`pred`、`prob`、`index`。 |
| `results/all_seed_metrics.csv` | 五种子指标、训练轮数、用时；论文表 4。 |
| `results/main_ci.csv`、`estimates.png` | 各指标点估计、95% 区间；论文表 1、表 2、图 1。 |
| `results/comparisons.csv` | 配对检验、差值区间及 Holm 校正；论文表 3。 |
| `results/sample_size.csv`、`sample_size.png` | 固定测试池内子抽样的 Wilson 区间宽度和条件检出比例。 |
| `results/prevalence_sensitivity.csv`、`class_diagnostics.csv` | 类别比例分析与逐类错误诊断；论文表 5、表 6。 |
| `results/power_planning.csv`、`power_planning.png` | 假设未来样本独立同分布时的 McNemar 功效估计。 |
| `results/sample_size_and_power.png` | Wilson 区间宽度、固定池条件检出比例与独立抽样估计功效的合并图；论文图 2。 |
| `results/ap_precision.csv` | 固定信用数据原有正类比例时，各样本量的 AP 重抽样精度与正类数；补充规划分析。 |
| `results/environment.json`、`configs/experiment.json` | 运行环境和实验设置记录。 |

单模型准确率区间使用 Wilson 方法；宏 F1、AUC、AP 使用真实类别内分层百分位 Bootstrap（1,000 次）。差值区间配对重抽样，准确率采用精确 McNemar，其他指标由 999 次逐样本配对随机化计算双侧 p 值；二元 OvR AUC 使用 DeLong。两项数据任务共十次检验作 Holm 校正。

图 2 的检出比例来自固定测试池中每个样本量的 200 次不放回抽样，仅对该测试池条件成立。补充功效分析以测试集的 b、c 比率为规划假设，每个样本量模拟 20,000 份独立配对样本并用精确 McNemar 判定；它仍依赖观察到的效应，不是未来总体的保证。AP 精度探索在信用测试池的正负类内按当前正类比例各有放回抽样 500 次，以重抽样 AP 的 2.5%—97.5% 分位跨度作描述；其样本量大于原测试池时属于观察分布下的外推。类别比例敏感性分析每场景 5,000 条，模型和阈值均固定。
