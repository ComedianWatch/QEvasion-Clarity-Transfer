# 对话问答回避检测与跨场景迁移分析 — 复现说明

- **运行日期**：2026-12-23
- **随机种子**：`42`（Python / NumPy / PyTorch / CUDA 全固定）
- **硬件环境**：NVIDIA GeForce RTX 4060 Laptop GPU
- **软件环境**：Python 3.12.5, PyTorch 2.6.0+cu124, Transformers 4.49.0, Datasets 3.5.0, scikit-learn 1.7.2
- **数据集快照**：`ailsntua/QEvasion` (`3afc18f0b582b3cfdb927822cff57ddc6e871f9c`)；迁移数据集 `nyu-mll/glue` (`qnli`)

## 一键复现命令

```powershell
python -X utf8 run_experiment.py
```

## 产出文件

- `experiment_outputs/metrics.json` / `metrics.csv`：全部模型总体与类别级指标
- `experiment_outputs/tfidf_ablation.csv`：TF-IDF n-gram 与 class_weight 消融结果
- `experiment_outputs/predictions.csv`：测试集逐样本 `gold / prediction / prob_*`
- `experiment_outputs/migration_config.json`：QNLI 统一字段适配器配置
- `experiment_outputs/migration.json` / `migration_metrics.csv`：跨场景迁移实验结果
- `experiment_outputs/group_analysis.csv`：回答长度分桶与验证折 `president` 分组指标
- `experiment_outputs/typical_errors.csv`：精选 10 条典型误判案例
- `experiment_outputs/figures/*.png`：全部报告图表
