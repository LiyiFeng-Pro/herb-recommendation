# 面向 F1@5 的中药处方推荐

北京交通大学《WEB 搜索与推荐系统导论》课程项目。输入一条记录中的症状，从 805 味候选中药中推荐 5 味，按整张处方计算 F1@5，再对所有记录取平均。项目用于课程数据上的推荐实验，不提供临床用药建议。

本仓库只包含最终方案。使用课程包里的原始数据和预计算名称向量即可从头训练、生成预测并校验结果。无需历史实验目录、预训练权重或外部数据。

## 复现方法

### 1. 准备环境

本机复现环境为 Windows、Python 3.12.7、PyTorch 2.12.0+cpu、NumPy 1.26.4、SciPy 1.13.1、threadpoolctl 3.5.0。全程使用 CPU。在 PowerShell 中执行以下命令。

```powershell
git clone https://github.com/LiyiFeng-Pro/herb-recommendation.git
cd herb-recommendation
conda create -n herb-top5 python=3.12.7 pip -y
conda activate herb-top5
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 2. 指定课程数据

从课程平台获取中药处方推荐算法竞赛 2026 数据包，将解压后的 `data` 和 `features` 两个目录放入仓库根目录下的 `course`。名称向量由课程包提供，无需下载 BGE 模型。

```text
course/
├── data/
│   ├── items.csv
│   ├── symptoms.csv
│   ├── user_features.csv
│   ├── train_interactions.csv
│   └── test.csv
└── features/
    ├── herb_bge.npz
    └── symptom_bge.npz
```

也可以保留文件的原位置。在运行前把环境变量设为同时包含这两个目录的上级目录，例如 `$env:HERB_DATA = "D:\course\Herb_Recommendation_2026"`。程序会按 `herb/inputs.sha256` 核对七个文件。请保持原始文件编码和行顺序。

### 3. 运行训练和预测

```powershell
python run.py
```

默认依次训练四个折和全量数据上的初排模型，每个进程使用两个计算线程。如果 CPU 核心与内存充足，可改用 `python run.py --jobs 5` 同时完成五次拟合。最后训练交叉重排网络，输出 `work/submission.csv`。若已有同一份数据和代码生成的五份初排分数，可运行 `python run.py --finish` 重新训练重排网络并生成提交文件。

### 4. 核对结果

每条测试记录对应五个互不重复的药品编号。程序检查 CSV 的 SHA-256，目标值如下。

```text
784da9aad02aabdf82fd64164b5bd3de8ca64c5b461a844b8df78862089828a9
```

该值对应本项目归档的 6,753 条预测，包含行顺序、药品顺序和文件编码。不同平台的浮点运算可能造成临界名次变化，若校验失败，请先检查依赖版本及 CPU 环境。测试标签由课程平台保管，本地校验确认预测文件是否一致，不能直接计算线上分数。

## 模型思路

一张真实处方包含 $m$ 味药时，每命中一味药，F1@5 增加 $2/(5+m)$。模型用这一贡献衡量不同长度处方中的命中价值。

1. **症状检索与神经预测**。将症状组合相同的训练记录归组，在组内统计各味药的平均贡献。用加权 Tversky 相似度寻找邻近症状组，并根据完全匹配记录的数量融合神经网络与核回归的预测。
2. **共现图双塔**。把经常一起出现的症状、药品分别编码为向量。症状塔和药品塔通过内积匹配。图模型占初始融合分的 30%，上一步占 70%。再对低频症状补充检索，并根据待预测批次的无标签症状分布调整分数。
3. **交叉重排**。按记录编号分成 100 个连续块，用种子 46171 打乱块序并轮流分入四折。每折的候选和特征只由另外三折产生。对初排前 20 味药各提取 19 个特征，分别经过两层交叉网络与全连接网络，拼接后预测对数分数的修正量。三个随机种子 4661、4663、4679 各训练 5 轮，取修正量均值。
4. **统计校正与输出**。用重排后前 30 味药的共现关系调整搭配得分，并对初排前 20 味药修正重复处方带来的偏差。最终对全部药品按分数降序排列，同分时编号小的在前，取前 5 味。

## 项目结构

从根目录运行 `python run.py` 即可。模型实现集中在 `herb/`，其中的模块由入口统一调用。

```text
run.py                  训练、预测与最终文件校验
requirements.txt        Python 依赖
herb/
├── settings.py         数据目录
├── dataset.py          输入校验与数据读写
├── inputs.sha256       七个课程文件的校验值
├── prepare.py          四折划分与全量训练
├── retrieval.py        相似症状检索
├── neural.py           神经网络预测
├── profile_kernel.py   核回归
├── graph.py            共现图双塔
├── scoring.py          初排融合与批次校正
└── ranking.py          交叉网络重排与统计校正
course/                 本地课程数据
work/                   运行后生成的中间文件与提交文件
```
