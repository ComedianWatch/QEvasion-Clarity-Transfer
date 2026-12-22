# QEvasion-Clarity-Transfer

面向政治访谈问答回避检测的跨场景迁移边界与低资源数据效率研究（自然语言处理课程期末大作业可复现代码与实验结果仓库）。

- **源任务数据集**：[`ailsntua/QEvasion`](https://huggingface.co/datasets/ailsntua/QEvasion)（commit `3afc18f0b582b3cfdb927822cff57ddc6e871f9c`，train=3,448，test=308）
- **跨场景迁移数据集**：[`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) `qnli` 子集（分层采样 train=3,000，test=500）
- **选定扩展研究**：**数据效率（Data Efficiency）**——在 `0% / 10% / 30% / 100%` 四档标注规模与 3 组随机种子（`42 / 102 / 202`）下系统对比 `TF-IDF+LR`、`MiniLM+LR`、`RoBERTa-base (Vanilla)` 与 `QEvasion→QNLI RoBERTa-base (Warm-Start)`。
- **作者**：邹瀚泓（深圳大学 计算机与软件学院，2023级 软件工程（腾班））| GitHub: [`ComedianWatch`](https://github.com/ComedianWatch)

---

## 核心实验结果

### 1. QEvasion 官方测试集（n=308）

| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 | Clear F1 | Ambivalent F1 | Non-Reply F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 多数类基线 | 0.6688 | 0.2229 | 0.3333 | 0.2672 | 0.000 | 0.802 | 0.000 |
| TF-IDF (1,2) + balanced LR | 0.5065 | 0.4193 | 0.4153 | 0.4150 | 0.253 | 0.644 | 0.348 |
| `all-MiniLM-L6-v2` + LR | 0.5292 | 0.4320 | 0.4708 | 0.4345 | 0.417 | 0.641 | 0.246 |
| **`RoBERTa-base` 句对微调** | **0.6266** | **0.5518** | **0.6534** | **0.5784** | **0.505** | **0.707** | **0.523** |

### 2. QNLI 跨场景迁移对比（n=500）

| 实验设置 | Accuracy | Macro-F1 | entailment F1 (R) | not_entailment F1 (R) |
| :--- | :---: | :---: | :---: | :---: |
| QNLI TF-IDF + LR 基线 | 0.5960 | 0.5928 | 0.557 (51.4%) | 0.629 (67.6%) |
| 直接迁移（QEvasion→QNLI，原运行） | 0.5240 | 0.3934 | 0.112 (6.1%) | 0.675 (97.6%) |
| **适配后训练（QNLI RoBERTa-base）** | **0.8560** | **0.8558** | **0.851 (83.0%)** | **0.861 (88.1%)** |

### 3. QNLI 数据效率与 Warm-Start 迁移增益（扩展核心）

| 模型系列 | 0% (0条) | 10% (300条, 3-seed) | 30% (900条, 3-seed) | 100% (3,000条, s=42) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + LR | — | 0.5332 ± 0.0214 (89.9%) | 0.5611 ± 0.0155 (94.7%) | 0.5928 (100.0%) |
| MiniLM + LR (双塔) | — | 0.7050 ± 0.0266 (92.0%) | 0.7438 ± 0.0134 (97.1%) | 0.7659 (100.0%) |
| RoBERTa-base (Vanilla) | — | 0.7212 ± 0.1045 (84.3%) | 0.8124 ± 0.0027 (94.9%) | **0.8558 (100.0%)** |
| **QEvasion→QNLI (Warm-Start)** | 0.3637 (43.2%) | **0.7786 ± 0.0111 (92.5%)** | **0.8129 ± 0.0160 (96.6%)** | 0.8420 (100.0%) |
| **迁移增益 Δ_warm** | — | **`+0.0574`（方差降 9.4×）** | **`+0.0005`（交叉收敛）** | **`-0.0138`（轻度负迁移）** |

> 括号内百分比为相对该模型 100% 全量 Macro-F1 的保持率 `R(p) = F1(p) / F1(100%)`。复现 `QEvasion RoBERTa-base` 源编码器获得 Test `Acc=0.6429, Macro-F1=0.5841`（与原实验 `0.5784` 仅差 `+0.0057`）。

---

## 核心图表预览

![数据效率缩放曲线与保持率](experiment_outputs/figures/fig5_data_efficiency_curves.png)
![QNLI 四阶段混淆矩阵演变](experiment_outputs/figures/fig6_qnli_confusion_progression.png)

---

## 目录结构

```text
QEvasion-Clarity-Transfer/
├── README.md
├── requirements.txt
├── .gitignore
├── run_experiment.py                      # 源任务 QEvasion + QNLI 跨场景迁移完整实验脚本
├── run_extension.py                       # QNLI 0%/10%/30%/100% 数据效率与 Warm-Start 扩展脚本
└── experiment_outputs/
    ├── REPRODUCE.md                       # 硬件环境与随机种子复现说明
    ├── data_stats.csv                     # 数据集统计表
    ├── metrics.json / metrics.csv         # QEvasion 全模型总体与类别级指标
    ├── tfidf_ablation.csv                 # TF-IDF n-gram 与 class_weight 四组消融
    ├── migration_config.json              # QNLI 统一 DataAdapter 字段映射配置
    ├── migration.json / migration_metrics.csv
    ├── extension_data_efficiency.json / .csv
    ├── extension_case_transitions.csv     # QNLI 逐样本跨比例预测翻转记录
    ├── group_analysis.csv                 # 回答长度分桶与总统来源分组诊断
    ├── typical_errors.csv / error_analyses.json
    ├── predictions.csv                    # QEvasion 测试集逐样本预测概率
    ├── train_clarity_counts.csv / train_evasion_counts.csv
    └── figures/                           # fig1 ~ fig6.png 高分辨率图表
```

## 一键复现

```bash
pip install -r requirements.txt
python -X utf8 run_experiment.py    # 源任务 + QNLI 跨场景迁移（约 8 分钟 / RTX 4060）
python -X utf8 run_extension.py     # 数据效率与 Warm-Start 扩展（约 16 分钟 / RTX 4060）
```

> 说明：本仓库已通过 `.gitignore` 排除 `.hf_cache/`、大体积原始快照 CSV 与模型权重文件，运行脚本时会自动通过 Hugging Face 加载缓存并对齐相同随机种子与 `StratifiedGroupKFold` 分组划分。
