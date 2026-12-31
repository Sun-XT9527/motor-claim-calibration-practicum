# 少量校准样本下的车险年度出险概率估计

> 本仓库为实训Ⅱ课程的实验代码仓库，包含该课程项目的实验代码、实验结果及论文复现材料。

本项目研究满一年车险保单在观察期内至少发生一次索赔的概率，比较小样本下的原始概率、常规逻辑校准和向原概率收缩的逻辑校准。每轮训练与校准使用的保单编号见[划分清单](data/split_ids.csv)，各模型在固定测试集上的结果见[指标汇总](results/summary.csv)。

## 数据

使用 OpenML 数据集 41214 第 1 版，获取日期为 2026 年 12 月 3 日，平台标注许可为 CC0。原始文件位于 `data/freMTPL2freq.arff`。以下命令核对原始文件和保单划分。本机已验证用原始文件重新生成的划分与保存的清单逐字节一致。[OpenML 数据说明](https://www.openml.org/search?id=41214&sort=runs&type=data)

```powershell
py -3.12 prepare_data.py
```

在新环境中获取原始数据，可运行 `py -3.12 prepare_data.py --download`。脚本校验文件后再保存，并生成 `data/split_ids.csv`。实验代码按数值型 `IDpol` 连接，模型输入排除保单编号、结果字段及用于筛选年度样本的暴露时长。

原始 ARFF 中的 `VehGas` 是字符串类型，本机的 SciPy `loadarff` 无法读取这种字段。已有 [年度保单 CSV](data/freMTPL2freq_annual.csv) 可以直接用 `pandas.read_csv` 读取。脚本增加 `--export-annual` 可重新生成该文件。已逐行核对 CSV 的 168,125 条记录和 12 列均对应原始 ARFF 的 `Exposure == 1` 记录，且划分清单中的每条记录都能按 `IDpol` 连接。先按种子和用途选出清单中的保单，再构建训练、校准和测试数据。

## 模型环境

本机项目环境位于 `.venv`。已用 Python 3.12.7、scikit-learn 1.6.1、XGBoost 3.0.2 和 LightGBM 4.6.0 验证三个经典模型均能对玩具数据输出有限且有效的概率。pandas 2.2.3 可导入，Matplotlib 3.10.3 已验证能生成 PNG。实际安装版本见 [requirements.txt](requirements.txt)，并已通过 `pip check`。

Prior Labs 发布的 `tabpfn-v2-classifier.ckpt` 已下载到 `.venv`。SHA-256 为 `f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`，与发布页一致。使用 TabPFN 2.0.9 和 PyTorch 2.7.1 的 CPU 版，已在离线状态下加载该权重并验证概率输出。[官方权重及校验值](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/758fe2b/tabpfn-v2-classifier.ckpt)

本机 CPU 已通过与正式测试同等记录数的运行检查。使用随机生成的 9 列输入，含 4 个类别字段。拟合 3,000 条记录，将 10,000 条预测记录分成每批 1,000 条。设定 4 个线程、`n_estimators=1`、`fit_mode="fit_with_cache"`、`memory_saving_mode=True` 和 `TABPFN_ALLOW_CPU_LARGE_DATASET=1`。拟合耗时 42.92 秒，完整过程含复查批次共 163.77 秒。全部概率有限且每行概率和为 1。将前 200 条记录单独预测，与这些记录在原批次中的结果相比，最大绝对差约为 0.00000048。

如用 CPU 分批运行正式实验，对同一轮训练保单只拟合一次，再用同一个已拟合的模型预测各档校准集和测试集。模拟检查只记录运行耗时与输出有效性。正式实验的时间仍取决于特征编码、集成次数和机器负载。CUDA 版曾因 Windows 临时文件锁安装失败，当前项目使用 CPU 版。

## 实验复现

四个基础模型按种子 41 至 45 重复拟合，每轮在 150、375 和 750 份校准保单上分别比较原始概率、常规逻辑校准和向原概率收缩的逻辑校准。三个经典模型的调参只使用训练集的三折分层验证。固定测试集有 10,000 份保单。

在 Windows PowerShell 中进入本目录，在新环境中先安装依赖并保存同一份官方权重。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe -fL 'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/758fe2b/tabpfn-v2-classifier.ckpt' -o '.\.venv\tabpfn-v2-classifier.ckpt'
.\.venv\Scripts\python.exe prepare_data.py --export-annual
```

**从头训练并复现全部结果。** 首次运行时使用一个尚不存在的输出目录。以下命令重新训练五个种子，并在同一目录生成汇总表和图。中途退出后可用相同命令续跑，程序会核验并跳过已完成的轮次。

```powershell
.\.venv\Scripts\python.exe run_experiment.py --output results_reproduced
.\.venv\Scripts\python.exe analyze_results.py --input results_reproduced
```

**复核包内已有预测。** 以下命令按保单编号核对测试标签，复算概率指标，并在 `results` 中重新生成汇总表和图。单轮训练可使用 `run_experiment.py --seed 41 --output results_seed41`，汇总脚本需要五轮预测全部齐备。

```powershell
.\.venv\Scripts\python.exe analyze_results.py --input results
```

`results/seed_*_probabilities.csv.gz` 保留每个测试保单的逐行概率。`seed_*.json` 保存候选参数及各组合的三折平均验证 Brier 分数、获选参数、校准系数、耗时和校验值。`summary.csv` 按方法和校准规模汇总，`paired.csv` 保存同轮配对差值，`reliability_bins.csv` 与 `high_risk.csv` 支持复核概率诊断图和固定高风险组。权重文件体积约 29 MB，允许使用的条件见其官方仓库。代码在加载前核对上述 SHA-256。

## 补充验证：外层五折，重复五次

**复核提交包的 25 折结果。** 在项目目录运行下面的命令。程序核对保单划分、测试标签和预测文件，并从逐保单预测复算 900 行 Brier 分数，更新汇总表。这个步骤可以使用包内预测，无需下载 TabPFN 权重。

```powershell
.\.venv\Scripts\python.exe repeated_cv.py summarize --output results_repeated_cv
```

**从头训练并复现 25 折。** 先按上文下载权重，首次运行时选一个尚不存在或为空的目录。第一条命令生成划分并训练第一折。第二条核验该折、继续训练其余 24 折，随后汇总。中断后沿用同一输出目录即可续跑。原始结果保留在 `results_repeated_cv`。

```powershell
.\.venv\Scripts\python.exe repeated_cv.py run --first-fold --output results_repeated_cv_reproduced
.\.venv\Scripts\python.exe repeated_cv.py run --output results_repeated_cv_reproduced
```

从原实验未使用的 140,203 份年度保单中，按确定性哈希分层选出 50,000 份（3,335 份有索赔）。外层重复种子为 101–105，折编号为 1–5，训练种子为“重复种子 × 10 + 折编号”。每次重复的五个测试折各含 10,000 份保单、667 份有索赔。每折从另外四折抽取 3,000 份训练保单及另外 750 份校准保单，校准集仍按 150、375、750 份嵌套，分别含 10、25、50 个出险正例。四种模型共用本折的划分。经典模型仍在训练集内部按三折选参。

所选目录中的 `pool.csv` 和 `manifest.json` 记录保单名单与校验值，每个 `repeat_*/fold_*` 目录保存该折的划分和训练输出。只检查研究设计时可使用 `repeated_cv.py prepare --output 目录名`。

- `summary.csv` 按四个模型和三种校准规模给出 12 行，分别统计收缩减常规、收缩减原始的平均 Brier 差、折间样本标准差和改善折数。差值小于零计一次改善。
- `ranking_summary.csv` 给出 750 份校准集下 TabPFN 收缩输出减原始 XGBoost 的平均差、双方领先折数及平局数。`ranking_by_fold.csv` 保存这项比较的逐折分数；`paired.csv` 和 `metrics.csv` 保存校准比较差值和全量指标。
- 25 个折描述同一保单总体内重复划分的波动。每一折的 JSON 记录各模型的实际运行秒数。当内存有限时，请依次运行原实验和补充验证。两个 TabPFN 训练进程同时运行时，本机曾出现 CPU 内存分配失败。

## 论文表格与复现记录

表 2、表 3 使用 `results` 中的原五轮结果。表 4 使用 `results_repeated_cv/summary.csv` 的 12 行汇总，每行对应一个模型和一档校准规模。每个对照均列出 25 个配对差值的均值、样本标准差和改善折数。均值和标准差在表中乘以 10,000，原始 CSV 保留原量纲。比较 TabPFN 与 XGBoost 时，请读取 `ranking_by_fold.csv`，同一折的两列按照同一批测试保单计算。

五个原始种子的独立重跑核对记录见 `results_reproduction_41_45/verification.json`。其中列出了重新生成的预测文件哈希与训练耗时，预测文件与 `results` 下对应种子的文件逐字节相同。

**重建 Word 论文。** 在项目目录运行以下命令。依赖清单包含 `python-docx==1.2.0`。构建脚本读取 `论文正文.md`、论文模板和两个实验目录的结果，在 `交付` 目录下生成 Word 论文。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_paper.py
```

## 公开交付

从 [Releases](../../releases) 下载公开版论文和复现材料。
