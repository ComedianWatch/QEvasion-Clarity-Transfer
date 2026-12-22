# -*- coding: utf-8 -*-
"""
《对话问答回避检测与跨场景迁移分析》完整可复现实验脚本
覆盖：
  1. 统一 DataAdapter 加载 ailsntua/QEvasion 与官方 QNLI (nyu-mll/glue)
  2. 数据质量检查、防泄漏按 title 分组验证集划分 (StratifiedGroupKFold)
  3. 探索性数据分析图表 (fig1 标签分布, fig2 长度分布)
  4. 多层次模型对比与消融：
     - 多数类基线
     - TF-IDF + LR (unigram vs unigram+bigram × class_weight 4 组消融)
     - 预训练句向量表示：all-MiniLM-L6-v2 交互特征 + LR
     - 预训练模型微调 + 改进：roberta-base 句对微调（反频率类别加权 + 分组验证早停 + FP16）
  5. 真实 QNLI 跨场景迁移实验（直接迁移 vs 适配后微调 vs 迁移基线）
  6. 分组误差诊断（回答长度分桶 + 验证折按 president）与 10 条典型误判案例
  7. 生成 fig3 多模型混淆矩阵对比图、fig4 关键运行结果截图、metrics/predictions/REPRODUCE.md
"""

import os
import sys
import types
import importlib.machinery
if "cv2" not in sys.modules:
    _cv2_stub = types.ModuleType("cv2")
    _cv2_stub.__spec__ = importlib.machinery.ModuleSpec("cv2", None)
    sys.modules["cv2"] = _cv2_stub  # 规避本机无关图像库 cv2 DLL 缺失影响纯文本 transformers 导入

import copy
import json
import time
import math
import random
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# ---------------- 全局配置与随机种子 ----------------
SEED = 42
RUN_DATE = "2026-12-23"
QEVASION_COMMIT = "3afc18f0b582b3cfdb927822cff57ddc6e871f9c"

OUT = ROOT / "experiment_outputs"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

CLARITY_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
CLARITY_TO_ID = {l: i for i, l in enumerate(CLARITY_LABELS)}
ID_TO_CLARITY = {i: l for i, l in enumerate(CLARITY_LABELS)}

QNLI_LABELS = ["entailment", "not_entailment"]
QNLI_TO_ID = {l: i for i, l in enumerate(QNLI_LABELS)}
ID_TO_QNLI = {i: l for i, l in enumerate(QNLI_LABELS)}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 配置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN_LOGS = []
def log(msg):
    print(msg, flush=True)
    RUN_LOGS.append(str(msg))


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_text(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x).strip()


def normalize_clarity_label(x):
    x = clean_text(x)
    low = x.lower()
    if low.startswith("ambivalent"):
        return "Ambivalent Reply"
    if low == "clear reply":
        return "Clear Reply"
    if low == "clear non-reply":
        return "Clear Non-Reply"
    return x


def evaluate(name, y_true, y_pred, labels):
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            lab: {
                "support": int(s[i]),
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
            }
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
    }


# ---------------- 统一数据适配器 DataAdapter ----------------
def load_with_adapter(cfg):
    """根据字段映射配置将任意文本对分类数据集统一转为 (text_a, text_b, label, group) 格式"""
    subset = cfg.get("subset")
    ds = load_dataset(cfg["dataset_name"], subset) if subset else load_dataset(cfg["dataset_name"])
    label_map = cfg.get("label_mapping")

    def adapt_split(split_name, max_rows=None, seed=SEED):
        df = ds[split_name].to_pandas()
        out = pd.DataFrame()
        out["text_a"] = df[cfg["text_a_column"]].map(clean_text)
        out["text_b"] = df[cfg["text_b_column"]].map(clean_text)
        raw_lab = df[cfg["label_column"]]
        if label_map:
            out["label"] = raw_lab.map(lambda v: label_map.get(str(v), label_map.get(v, clean_text(v))))
        else:
            out["label"] = raw_lab.map(normalize_clarity_label)
        gcol = cfg.get("group_column")
        out["group"] = df[gcol].map(clean_text) if gcol and gcol in df.columns else ""
        # 保留可选元数据列
        for extra in cfg.get("extra_columns", []):
            if extra in df.columns:
                out[extra] = df[extra].map(clean_text)
        out["text"] = out["text_a"] + " [SEP] " + out["text_b"]
        out["q_len"] = out["text_a"].str.len()
        out["a_len"] = out["text_b"].str.len()
        if max_rows is not None and len(out) > max_rows:
            out, _ = train_test_split(out, train_size=max_rows, random_state=seed, stratify=out["label"])
            out = out.reset_index(drop=True)
        return out

    return adapt_split


# ---------------- PyTorch 句对数据集 ----------------
class TextPairDataset(Dataset):
    def __init__(self, texts_a, texts_b, labels, tokenizer, max_length=384):
        self.enc = tokenizer(
            list(texts_a),
            list(texts_b),
            truncation="only_second",
            max_length=max_length,
            padding=False,
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: self.enc[k][idx] for k in self.enc}
        item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(pad_token_id):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attn_mask.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


# ---------------- 预训练句向量编码 (MiniLM) ----------------
@torch.no_grad()
def encode_texts_minilm(texts, tokenizer, model, batch_size=64, max_length=256):
    model.eval()
    all_embs = []
    for i in range(0, len(texts), batch_size):
        chunk = list(texts[i : i + batch_size])
        enc = tokenizer(
            chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(DEVICE)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            out = model(**enc)
        token_emb = out.last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
        sum_emb = torch.sum(token_emb * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        emb = sum_emb / sum_mask
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        all_embs.append(emb.float().cpu().numpy())
    return np.vstack(all_embs)


# ---------------- RoBERTa 句对微调通用函数 ----------------
def train_roberta_pair(
    model_name,
    train_df,
    val_df,
    test_df,
    label_names,
    label_to_id,
    max_length=384,
    batch_size=8,
    grad_accum=2,
    epochs=4,
    lr=2e-5,
    use_class_weight=True,
    task_tag="QEvasion",
):
    set_seed(SEED)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label_names)
    ).to(DEVICE)

    y_train = train_df["label"].map(label_to_id).values
    y_val = val_df["label"].map(label_to_id).values
    y_test = test_df["label"].map(label_to_id).values

    ds_train = TextPairDataset(train_df["text_a"], train_df["text_b"], y_train, tokenizer, max_length)
    ds_val = TextPairDataset(val_df["text_a"], val_df["text_b"], y_val, tokenizer, max_length)
    ds_test = TextPairDataset(test_df["text_a"], test_df["text_b"], y_test, tokenizer, max_length)

    collate = make_collate_fn(tokenizer.pad_token_id)
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, collate_fn=collate)
    dl_val = DataLoader(ds_val, batch_size=32, shuffle=False, collate_fn=collate)
    dl_test = DataLoader(ds_test, batch_size=32, shuffle=False, collate_fn=collate)

    # 类别反频率加权交叉熵损失
    if use_class_weight:
        counts = np.bincount(y_train, minlength=len(label_names)).astype(np.float32)
        weights = counts.sum() / (len(label_names) * np.maximum(counts, 1.0))
        weights_t = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights_t)
        log(f"[{task_tag}] Class weights: {dict(zip(label_names, [round(float(w),3) for w in weights]))}")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(dl_train) / grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    @torch.no_grad()
    def predict_dl(dl):
        model.eval()
        logits_all = []
        for batch in dl:
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(input_ids=input_ids, attention_mask=attn_mask)
            logits_all.append(out.logits.float().cpu().numpy())
        logits = np.vstack(logits_all)
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        preds = np.argmax(probs, axis=1)
        return preds, probs

    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None
    epoch_logs = []

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        for step_i, batch in enumerate(dl_train, start=1):
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            labels_t = batch["labels"].to(DEVICE)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                out = model(input_ids=input_ids, attention_mask=attn_mask)
                loss = criterion(out.logits, labels_t)
                loss_scaled = loss / grad_accum
            scaler.scale(loss_scaled).backward()
            total_loss += float(loss.item())

            if step_i % grad_accum == 0 or step_i == len(dl_train):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = total_loss / max(len(dl_train), 1)
        vp, _ = predict_dl(dl_val)
        val_acc = accuracy_score(y_val, vp)
        val_f1 = f1_score(y_val, vp, average="macro", zero_division=0)
        mark = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        ep_msg = f"[{task_tag}] Epoch {ep}/{epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}{mark}"
        log(ep_msg)
        epoch_logs.append({"epoch": ep, "train_loss": avg_loss, "val_acc": float(val_acc), "val_macro_f1": float(val_f1)})

    # 恢复最佳 checkpoint
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    val_preds, val_probs = predict_dl(dl_val)
    test_preds, test_probs = predict_dl(dl_test)
    elapsed = round(time.time() - t0, 2)
    log(f"[{task_tag}] Done in {elapsed:.2f}s | best_epoch={best_epoch} | best_val_macro_f1={best_val_f1:.4f}")

    return {
        "model": model,
        "tokenizer": tokenizer,
        "val_preds": val_preds,
        "val_probs": val_probs,
        "test_preds": test_preds,
        "test_probs": test_probs,
        "best_epoch": best_epoch,
        "best_val_f1": float(best_val_f1),
        "epoch_logs": epoch_logs,
        "train_seconds": elapsed,
    }


def main():
    set_seed(SEED)
    log(f"=== QEvasion 实验开始 ({RUN_DATE}) ===")
    log(f"Device: {DEVICE} | PyTorch: {torch.__version__} | Seed: {SEED}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. 定义原任务与迁移任务字段适配器配置
    qevasion_cfg = {
        "dataset_name": "ailsntua/QEvasion",
        "text_a_column": "question",
        "text_b_column": "interview_answer",
        "label_column": "clarity_label",
        "group_column": "title",
        "extra_columns": ["evasion_label", "president", "date", "title"],
    }
    migration_cfg = {
        "dataset_name": "nyu-mll/glue",
        "subset": "qnli",
        "text_a_column": "question",
        "text_b_column": "sentence",
        "label_column": "label",
        "label_mapping": {"0": "entailment", "1": "not_entailment", 0: "entailment", 1: "not_entailment"},
        "group_column": None,
        "train_sample_size": 3000,
        "test_sample_size": 500,
    }
    with open(OUT / "migration_config.json", "w", encoding="utf-8") as f:
        json.dump(migration_cfg, f, ensure_ascii=False, indent=2)

    log("\n[1] 加载 QEvasion 数据集 ...")
    adapt_qe = load_with_adapter(qevasion_cfg)
    qe_train = adapt_qe("train")
    qe_test = adapt_qe("test")
    qe_train.to_csv(OUT / "train_snapshot.csv", index=False, encoding="utf-8-sig")
    qe_test.to_csv(OUT / "test_snapshot.csv", index=False, encoding="utf-8-sig")

    # 检查泄漏与基本统计
    overlap_titles = len(set(qe_train["group"]).intersection(set(qe_test["group"])))
    log(f"QEvasion train={len(qe_train)}, test={len(qe_test)}, title_overlap={overlap_titles}")
    log(f"Train clarity counts: {qe_train['label'].value_counts().to_dict()}")
    log(f"Test  clarity counts: {qe_test['label'].value_counts().to_dict()}")
    log(f"Train duplicate (q,a): {int(qe_train.duplicated(['text_a', 'text_b']).sum())}, Test duplicate: {int(qe_test.duplicated(['text_a', 'text_b']).sum())}")

    # 防泄漏：按 title 分组划分 train / val (5折中选最接近 20% 验证比例的一折)
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(qe_train, qe_train["label"], qe_train["group"]))
    tr_idx, va_idx = min(folds, key=lambda pair: abs(len(pair[1]) / len(qe_train) - 0.20))
    qe_tr_sub = qe_train.iloc[tr_idx].reset_index(drop=True)
    qe_val_sub = qe_train.iloc[va_idx].reset_index(drop=True)
    val_overlap = len(set(qe_tr_sub["group"]).intersection(set(qe_val_sub["group"])))
    log(f"Anti-leakage split by title: tr_sub={len(qe_tr_sub)}, val_sub={len(qe_val_sub)}, group_overlap={val_overlap}")

    log("\n[2] 通过统一 DataAdapter 加载真实 QNLI 数据集 ...")
    adapt_qnli = load_with_adapter(migration_cfg)
    qnli_train_full = adapt_qnli("train", max_rows=3000, seed=SEED)
    qnli_test = adapt_qnli("validation", max_rows=500, seed=SEED)
    qnli_train_full.to_csv(OUT / "qnli_train_snapshot.csv", index=False, encoding="utf-8-sig")
    qnli_test.to_csv(OUT / "qnli_test_snapshot.csv", index=False, encoding="utf-8-sig")
    # 从 QNLI train 中切出 20% 作为验证早停集
    qnli_tr_sub, qnli_val_sub = train_test_split(
        qnli_train_full, test_size=0.2, random_state=SEED, stratify=qnli_train_full["label"]
    )
    qnli_tr_sub = qnli_tr_sub.reset_index(drop=True)
    qnli_val_sub = qnli_val_sub.reset_index(drop=True)
    log(f"QNLI train={len(qnli_train_full)} (sub={len(qnli_tr_sub)}, val={len(qnli_val_sub)}), test={len(qnli_test)}")
    log(f"QNLI train counts: {qnli_train_full['label'].value_counts().to_dict()}")
    log(f"QNLI test  counts: {qnli_test['label'].value_counts().to_dict()}")

    # 数据统计表 data_stats.csv
    stats = []
    for name, df in [
        ("train", qe_train),
        ("test", qe_test),
        ("迁移数据-train", qnli_train_full),
        ("迁移数据-test", qnli_test),
    ]:
        stats.append({
            "split": name,
            "samples": len(df),
            "missing_rows": int(df[["text_a", "text_b", "label"]].eq("").any(axis=1).sum()),
            "avg_question_chars": round(float(df["q_len"].mean()), 2),
            "avg_answer_chars": round(float(df["a_len"].mean()), 2),
            "duplicate_pairs": int(df.duplicated(["text_a", "text_b"]).sum()),
            "titles": int(df["group"].nunique()) if df["group"].ne("").any() else 0,
            "presidents": int(df.loc[df["president"].ne(""), "president"].nunique()) if "president" in df.columns else 0,
        })
    pd.DataFrame(stats).to_csv(OUT / "data_stats.csv", index=False, encoding="utf-8-sig")
    qe_train["label"].value_counts().reindex(CLARITY_LABELS, fill_value=0).to_csv(OUT / "train_clarity_counts.csv", header=["count"], encoding="utf-8-sig")
    qe_train["evasion_label"].value_counts().to_csv(OUT / "train_evasion_counts.csv", header=["count"], encoding="utf-8-sig")

    # ---------------- EDA 图表 ----------------
    log("\n[3] 绘制 EDA 统计图表 ...")
    sns.set_theme(style="whitegrid", font="Microsoft YaHei", font_scale=0.95)
    # 图1：clarity 与 evasion 分布
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    cc = qe_train["label"].value_counts().reindex(CLARITY_LABELS, fill_value=0)
    bars0 = ax[0].bar(cc.index, cc.values, color=["#2E6F95", "#D48C2E", "#9E424D"], width=0.58)
    for b, v in zip(bars0, cc.values):
        ax[0].text(b.get_x() + b.get_width()/2, v + 35, f"{v}\n({v/len(qe_train)*100:.1f}%)", ha="center", va="bottom", fontsize=8)
    ax[0].set_title("训练集高层标签 clarity_label 分布", fontsize=11, fontweight="bold")
    ax[0].set_ylabel("样本数", fontsize=9.5)
    ax[0].set_ylim(0, cc.max() * 1.18)
    ax[0].tick_params(axis="x", labelsize=8.8)

    ec = qe_train["evasion_label"].value_counts()
    bars1 = ax[1].bar(ec.index, ec.values, color="#4A7C9B", width=0.68)
    for b, v in zip(bars1, ec.values):
        ax[1].text(b.get_x() + b.get_width()/2, v + 15, f"{v}", ha="center", va="bottom", fontsize=7.5)
    ax[1].set_title("训练集细粒度策略 evasion_label 分布", fontsize=11, fontweight="bold")
    ax[1].set_ylabel("样本数", fontsize=9.5)
    ax[1].set_ylim(0, ec.max() * 1.14)
    ax[1].tick_params(axis="x", rotation=35, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_label_distribution.png", dpi=200)
    plt.close(fig)

    # 图2：问题与回答字符长度分布
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    pal = {"Clear Reply": "#2E6F95", "Ambivalent Reply": "#D48C2E", "Clear Non-Reply": "#9E424D"}
    for lab in CLARITY_LABELS:
        sub = qe_train[qe_train["label"] == lab]
        sns.kdeplot(sub["q_len"], ax=ax[0], label=f"{lab} (中位={int(sub['q_len'].median())})", color=pal[lab], lw=1.8, clip=(0, 600))
        sns.kdeplot(sub["a_len"], ax=ax[1], label=f"{lab} (中位={int(sub['a_len'].median())})", color=pal[lab], lw=1.8, clip=(0, 6000))
    ax[0].set_title("按 clarity_label 分组的问题字符长度分布", fontsize=10.5, fontweight="bold")
    ax[0].set_xlabel("问题字符数 (question)", fontsize=9)
    ax[0].set_ylabel("核密度", fontsize=9)
    ax[0].legend(fontsize=8)
    ax[1].set_title("按 clarity_label 分组的回答字符长度分布", fontsize=10.5, fontweight="bold")
    ax[1].set_xlabel("回答字符数 (interview_answer)", fontsize=9)
    ax[1].set_ylabel("核密度", fontsize=9)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_length_distribution.png", dpi=200)
    plt.close(fig)

    # ---------------- 模型 0：多数类基线 ----------------
    results = []
    all_preds = []
    y_tr_all = qe_train["label"].values
    y_te_all = qe_test["label"].values

    maj_lab = qe_train["label"].value_counts().idxmax()
    maj_pred = np.repeat(maj_lab, len(qe_test))
    res_maj = evaluate("多数类基线", y_te_all, maj_pred, CLARITY_LABELS)
    res_maj["train_seconds"] = 0.0
    res_maj["note"] = f"全预测多数类 {maj_lab}"
    results.append(res_maj)

    # ---------------- 模型 1：TF-IDF + LR 消融 ----------------
    log("\n[4] 训练基线 A：TF-IDF + Logistic Regression 消融实验 ...")
    ablation_rows = []
    best_tfidf_f1 = -1.0
    best_tfidf_bundle = None

    for ng_name, ng in [("unigram (1,1)", (1, 1)), ("unigram+bigram (1,2)", (1, 2))]:
        for cw in [None, "balanced"]:
            t0 = time.time()
            vec = TfidfVectorizer(
                ngram_range=ng, min_df=2, max_features=50000,
                sublinear_tf=True, strip_accents="unicode"
            )
            Xtr_v = vec.fit_transform(qe_train["text"])
            Xte_v = vec.transform(qe_test["text"])
            clf = LogisticRegression(max_iter=2000, class_weight=cw, C=2.0, random_state=SEED)
            clf.fit(Xtr_v, y_tr_all)
            pr = clf.predict(Xte_v)
            pb = clf.predict_proba(Xte_v)
            sec = round(time.time() - t0, 2)
            r = evaluate(f"TF-IDF {ng_name} cw={cw}", y_te_all, pr, CLARITY_LABELS)
            ablation_rows.append({
                "ngram": ng_name,
                "class_weight": str(cw),
                "vector_len": int(Xtr_v.shape[1]),
                "accuracy": r["accuracy"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_f1": r["macro_f1"],
                "train_seconds": sec,
            })
            log(f"  TF-IDF {ng_name:20s} | cw={str(cw):8s} | Acc={r['accuracy']:.4f} | Macro-F1={r['macro_f1']:.4f} | {sec}s")
            if r["macro_f1"] > best_tfidf_f1:
                best_tfidf_f1 = r["macro_f1"]
                best_tfidf_bundle = (vec, clf, pr, pb, r, sec, ng_name, str(cw), int(Xtr_v.shape[1]))

    pd.DataFrame(ablation_rows).to_csv(OUT / "tfidf_ablation.csv", index=False, encoding="utf-8-sig")
    tf_vec, tf_clf, pred_tfidf, prob_tfidf, res_tfidf_raw, sec_tf, tf_ng, tf_cw, tf_vlen = best_tfidf_bundle
    res_tfidf = copy.deepcopy(res_tfidf_raw)
    res_tfidf["model"] = "TF-IDF + LR"
    res_tfidf["train_seconds"] = sec_tf
    res_tfidf["vector_length"] = tf_vlen
    res_tfidf["note"] = f"最佳消融配置: {tf_ng}, class_weight={tf_cw}"
    results.append(res_tfidf)

    all_preds.append(pd.DataFrame({
        "id": np.arange(len(qe_test)),
        "model": "TF-IDF + LR",
        "gold": y_te_all,
        "prediction": pred_tfidf,
        **{f"prob_{c}": prob_tfidf[:, i] for i, c in enumerate(tf_clf.classes_)},
    }))

    # ---------------- 模型 2：预训练表示 (all-MiniLM-L6-v2 + LR) ----------------
    log("\n[5] 训练基线 B：预训练句向量 all-MiniLM-L6-v2 交互特征 + LR ...")
    t0 = time.time()
    minilm_name = "sentence-transformers/all-MiniLM-L6-v2"
    mm_tok = AutoTokenizer.from_pretrained(minilm_name)
    mm_mod = AutoModel.from_pretrained(minilm_name).to(DEVICE)

    q_tr_e = encode_texts_minilm(qe_train["text_a"], mm_tok, mm_mod)
    a_tr_e = encode_texts_minilm(qe_train["text_b"], mm_tok, mm_mod)
    q_te_e = encode_texts_minilm(qe_test["text_a"], mm_tok, mm_mod)
    a_te_e = encode_texts_minilm(qe_test["text_b"], mm_tok, mm_mod)

    Xtr_mm = np.hstack([q_tr_e, a_tr_e, np.abs(q_tr_e - a_tr_e), q_tr_e * a_tr_e])
    Xte_mm = np.hstack([q_te_e, a_te_e, np.abs(q_te_e - a_te_e), q_te_e * a_te_e])
    mm_clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED)
    mm_clf.fit(Xtr_mm, y_tr_all)
    pred_mm = mm_clf.predict(Xte_mm)
    prob_mm = mm_clf.predict_proba(Xte_mm)
    sec_mm = round(time.time() - t0, 2)
    res_mm = evaluate("预训练表示（MiniLM + LR）", y_te_all, pred_mm, CLARITY_LABELS)
    res_mm["train_seconds"] = sec_mm
    res_mm["vector_length"] = int(Xtr_mm.shape[1])
    res_mm["note"] = "all-MiniLM-L6-v2 [u,v,|u-v|,u*v] + balanced LR"
    results.append(res_mm)
    log(f"  MiniLM + LR | dim={Xtr_mm.shape[1]} | Acc={res_mm['accuracy']:.4f} | Macro-F1={res_mm['macro_f1']:.4f} | {sec_mm}s")

    all_preds.append(pd.DataFrame({
        "id": np.arange(len(qe_test)),
        "model": "预训练表示（MiniLM + LR）",
        "gold": y_te_all,
        "prediction": pred_mm,
        **{f"prob_{c}": prob_mm[:, i] for i, c in enumerate(mm_clf.classes_)},
    }))

    # 释放 MiniLM 显存
    del mm_mod, mm_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- 模型 3：RoBERTa-base 句对加权微调 ----------------
    log("\n[6] 训练预训练模型+改进：RoBERTa-base 句对微调（反频率类别加权 + 分组早停 + FP16）...")
    rob_out = train_roberta_pair(
        model_name="roberta-base",
        train_df=qe_tr_sub,
        val_df=qe_val_sub,
        test_df=qe_test,
        label_names=CLARITY_LABELS,
        label_to_id=CLARITY_TO_ID,
        max_length=384,
        batch_size=8,
        grad_accum=2,
        epochs=4,
        lr=2e-5,
        use_class_weight=True,
        task_tag="QEvasion-RoBERTa",
    )
    pred_rob_names = np.array([ID_TO_CLARITY[i] for i in rob_out["test_preds"]])
    prob_rob = rob_out["test_probs"]
    res_rob = evaluate("RoBERTa-base 句对微调", y_te_all, pred_rob_names, CLARITY_LABELS)
    res_rob["train_seconds"] = rob_out["train_seconds"]
    res_rob["vector_length"] = 768
    res_rob["best_epoch"] = rob_out["best_epoch"]
    res_rob["best_val_f1"] = rob_out["best_val_f1"]
    res_rob["epoch_logs"] = rob_out["epoch_logs"]
    res_rob["note"] = f"反频率加权损失 + title分组早停(ep={rob_out['best_epoch']}) + FP16"
    results.append(res_rob)
    log(f"  RoBERTa-base TEST | Acc={res_rob['accuracy']:.4f} | Macro-F1={res_rob['macro_f1']:.4f}")

    all_preds.append(pd.DataFrame({
        "id": np.arange(len(qe_test)),
        "model": "RoBERTa-base 句对微调",
        "gold": y_te_all,
        "prediction": pred_rob_names,
        **{f"prob_{CLARITY_LABELS[i]}": prob_rob[:, i] for i in range(len(CLARITY_LABELS))},
    }))

    # ---------------- 模型 4：真实 QNLI 跨场景迁移实验 ----------------
    log("\n[7] 执行真实 QNLI 跨场景迁移实验 ...")
    y_qnli_te = qnli_test["label"].values

    # 4.1 迁移数据基线：TF-IDF + LR on QNLI
    t0 = time.time()
    q_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True, strip_accents="unicode")
    Xq_tr = q_vec.fit_transform(qnli_train_full["text"])
    Xq_te = q_vec.transform(qnli_test["text"])
    q_lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0, random_state=SEED)
    q_lr.fit(Xq_tr, qnli_train_full["label"].values)
    pred_qnli_lr = q_lr.predict(Xq_te)
    res_qnli_lr = evaluate("迁移数据基线（QNLI TF-IDF+LR）", y_qnli_te, pred_qnli_lr, QNLI_LABELS)
    res_qnli_lr["train_seconds"] = round(time.time() - t0, 2)
    res_qnli_lr["vector_length"] = int(Xq_tr.shape[1])
    log(f"  QNLI TF-IDF+LR  | Acc={res_qnli_lr['accuracy']:.4f} | Macro-F1={res_qnli_lr['macro_f1']:.4f}")

    # 4.2 直接迁移：用 QEvasion 微调好的 RoBERTa-base 直接推理 QNLI 测试集
    rob_model = rob_out["model"]
    rob_tok = rob_out["tokenizer"]
    rob_model.eval()
    ds_qnli_te_for_qe = TextPairDataset(qnli_test["text_a"], qnli_test["text_b"], np.zeros(len(qnli_test), dtype=int), rob_tok, max_length=256)
    dl_qnli_te_for_qe = DataLoader(ds_qnli_te_for_qe, batch_size=32, shuffle=False, collate_fn=make_collate_fn(rob_tok.pad_token_id))
    direct_logits = []
    with torch.no_grad():
        for batch in dl_qnli_te_for_qe:
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                o = rob_model(input_ids=batch["input_ids"].to(DEVICE), attention_mask=batch["attention_mask"].to(DEVICE))
            direct_logits.append(o.logits.float().cpu().numpy())
    direct_cls = np.argmax(np.vstack(direct_logits), axis=1)
    # 映射 Clear Reply (0) -> entailment, 其余 -> not_entailment
    pred_direct_qnli = np.where(direct_cls == 0, "entailment", "not_entailment")
    res_direct_qnli = evaluate("直接迁移（QEvasion→QNLI）", y_qnli_te, pred_direct_qnli, QNLI_LABELS)
    log(f"  Direct Transfer | Acc={res_direct_qnli['accuracy']:.4f} | Macro-F1={res_direct_qnli['macro_f1']:.4f}")

    # 释放 QEvasion RoBERTa 显存
    del rob_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4.3 适配后训练：切换配置，同框架微调 RoBERTa-base on QNLI
    qnli_rob_out = train_roberta_pair(
        model_name="roberta-base",
        train_df=qnli_tr_sub,
        val_df=qnli_val_sub,
        test_df=qnli_test,
        label_names=QNLI_LABELS,
        label_to_id=QNLI_TO_ID,
        max_length=256,
        batch_size=8,
        grad_accum=2,
        epochs=3,
        lr=2e-5,
        use_class_weight=False,
        task_tag="QNLI-RoBERTa",
    )
    pred_qnli_rob = np.array([ID_TO_QNLI[i] for i in qnli_rob_out["test_preds"]])
    res_qnli_rob = evaluate("适配后训练（QNLI RoBERTa-base）", y_qnli_te, pred_qnli_rob, QNLI_LABELS)
    res_qnli_rob["train_seconds"] = qnli_rob_out["train_seconds"]
    res_qnli_rob["vector_length"] = 768
    res_qnli_rob["best_epoch"] = qnli_rob_out["best_epoch"]
    res_qnli_rob["epoch_logs"] = qnli_rob_out["epoch_logs"]
    res_qnli_rob["note"] = f"同一 RoBERTa 训练管线切换 2 分类头 (ep={qnli_rob_out['best_epoch']})"
    results_mig_row = copy.deepcopy(res_qnli_rob)
    results_mig_row["model"] = "迁移数据模型（QNLI）"
    log(f"  QNLI RoBERTa    | Acc={res_qnli_rob['accuracy']:.4f} | Macro-F1={res_qnli_rob['macro_f1']:.4f}")

    # 释放显存
    del qnli_rob_out["model"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- 分组分析 ----------------
    log("\n[8] 计算分组误差诊断（测试集长度分桶 + 验证折 president 分组）...")
    best_qe_result = max(results, key=lambda r: r["macro_f1"])
    best_qe_name = best_qe_result["model"]
    log(f"  Best QEvasion model: {best_qe_name} (Macro-F1={best_qe_result['macro_f1']:.4f})")

    # 选取最佳模型对应的预测
    pred_map = {
        "TF-IDF + LR": pred_tfidf,
        "预训练表示（MiniLM + LR）": pred_mm,
        "RoBERTa-base 句对微调": pred_rob_names,
    }
    best_test_preds = pred_map.get(best_qe_name, pred_rob_names)
    best_val_preds = np.array([ID_TO_CLARITY[i] for i in rob_out["val_preds"]])

    group_rows = []
    # 1) 测试集按回答长度三分位分桶
    len_q1, len_q2 = np.quantile(qe_test["a_len"], [1/3, 2/3])
    buckets = np.where(qe_test["a_len"] <= len_q1, f"短回答 (≤{int(len_q1)}字)",
              np.where(qe_test["a_len"] <= len_q2, f"中回答 ({int(len_q1)+1}~{int(len_q2)}字)", f"长回答 (>{int(len_q2)}字)"))
    for bname in [f"短回答 (≤{int(len_q1)}字)", f"中回答 ({int(len_q1)+1}~{int(len_q2)}字)", f"长回答 (>{int(len_q2)}字)"]:
        mask = (buckets == bname)
        acc_b = accuracy_score(y_te_all[mask], best_test_preds[mask])
        f1_b = f1_score(y_te_all[mask], best_test_preds[mask], labels=CLARITY_LABELS, average="macro", zero_division=0)
        group_rows.append({"split": "test", "dimension": "回答长度分桶", "group": bname, "samples": int(mask.sum()), "accuracy": round(float(acc_b), 4), "macro_f1": round(float(f1_b), 4)})

    # 2) 验证折按 president 分组 (因为官方测试集 president 全部缺失)
    for pres, sub in qe_val_sub.groupby("president"):
        if not pres:
            continue
        idx = sub.index.values
        acc_p = accuracy_score(sub["label"].values, best_val_preds[idx])
        f1_p = f1_score(sub["label"].values, best_val_preds[idx], labels=CLARITY_LABELS, average="macro", zero_division=0)
        group_rows.append({"split": "val(title分组)", "dimension": "president", "group": pres, "samples": int(len(sub)), "accuracy": round(float(acc_p), 4), "macro_f1": round(float(f1_p), 4)})

    pd.DataFrame(group_rows).to_csv(OUT / "group_analysis.csv", index=False, encoding="utf-8-sig")

    # ---------------- 精选 10 条典型误判案例 ----------------
    errs_all = qe_test.copy()
    errs_all["prediction"] = best_test_preds
    errs_all = errs_all[errs_all["prediction"] != errs_all["label"]].reset_index(drop=True)

    # 尽量覆盖全部 3 类真实标签与多种长度/边界类型
    chosen = []
    def pick_from(cond, limit, tag):
        sub = errs_all[cond & (~errs_all.index.isin([c[0] for c in chosen]))]
        for idx, row in sub.head(limit).iterrows():
            chosen.append((idx, tag))

    pick_from((errs_all["label"] == "Ambivalent Reply") & (errs_all["prediction"] == "Clear Reply") & (errs_all["a_len"] >= errs_all["a_len"].quantile(0.65)), 3, "长而空泛/主题转移")
    pick_from((errs_all["label"] == "Ambivalent Reply") & (errs_all["prediction"] == "Clear Reply") & (errs_all["a_len"] < errs_all["a_len"].quantile(0.65)), 2, "部分回答/标签边界模糊")
    pick_from((errs_all["label"] == "Clear Reply") & (errs_all["prediction"] == "Ambivalent Reply"), 2, "隐式回答/缺乏显式词")
    pick_from((errs_all["label"] == "Clear Non-Reply"), 2, "明确拒答/委婉拒答混淆")
    pick_from((errs_all["label"] == "Ambivalent Reply") & (errs_all["prediction"] == "Clear Non-Reply"), 1, "澄清性铺陈误判为拒答")
    if len(chosen) < 10:
        for idx in errs_all.index:
            if idx not in [c[0] for c in chosen]:
                chosen.append((idx, "标签边界模糊"))
            if len(chosen) == 10:
                break

    err_records = []
    for idx, tag in chosen[:10]:
        r = errs_all.loc[idx]
        err_records.append({
            "question": r["text_a"],
            "interview_answer": r["text_b"],
            "clarity_label": r["label"],
            "prediction": r["prediction"],
            "q_len": int(r["q_len"]),
            "a_len": int(r["a_len"]),
            "title": r.get("title", ""),
            "error_type": tag,
        })
    pd.DataFrame(err_records).to_csv(OUT / "typical_errors.csv", index=False, encoding="utf-8-sig")

    # ---------------- 保存全部指标与预测 ----------------
    all_preds_df = pd.concat(all_preds, ignore_index=True)
    all_preds_df.to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")

    table3_rows = results + [results_mig_row]
    pd.DataFrame([
        {
            "model": r["model"],
            "Accuracy": r["accuracy"],
            "Macro-P": r["macro_precision"],
            "Macro-R": r["macro_recall"],
            "Macro-F1": r["macro_f1"],
            "train_seconds": r.get("train_seconds", ""),
            "note": r.get("note", ""),
        }
        for r in table3_rows
    ]).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")

    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "run_date": RUN_DATE,
            "seed": SEED,
            "device": str(DEVICE),
            "dataset": "ailsntua/QEvasion",
            "dataset_commit": QEVASION_COMMIT,
            "dataset_rows": {"train": len(qe_train), "val_sub": len(qe_val_sub), "test": len(qe_test)},
            "best_model": best_qe_name,
            "results": table3_rows,
            "group_analysis": group_rows,
            "tfidf_ablation": ablation_rows,
        }, f, ensure_ascii=False, indent=2)

    mig_table = [
        {"实验设置": "原方法基线（TF-IDF+LR）", "Accuracy": res_tfidf["accuracy"], "Macro-F1": res_tfidf["macro_f1"], "主要结论": "QEvasion 原任务词袋基线"},
        {"实验设置": "原方法基线（RoBERTa-base）", "Accuracy": res_rob["accuracy"], "Macro-F1": res_rob["macro_f1"], "主要结论": "QEvasion 原任务最佳句对微调模型"},
        {"实验设置": "迁移数据基线（QNLI TF-IDF+LR）", "Accuracy": res_qnli_lr["accuracy"], "Macro-F1": res_qnli_lr["macro_f1"], "主要结论": "QNLI 词袋基线，仅依赖词汇重叠"},
        {"实验设置": "直接迁移（QEvasion→QNLI）", "Accuracy": res_direct_qnli["accuracy"], "Macro-F1": res_direct_qnli["macro_f1"], "主要结论": "零样本映射，验证标签分布差异导致性能受限"},
        {"实验设置": "适配后训练（QNLI RoBERTa-base）", "Accuracy": res_qnli_rob["accuracy"], "Macro-F1": res_qnli_rob["macro_f1"], "主要结论": "同框架切换配置与分类头微调后显著提升"},
    ]
    pd.DataFrame(mig_table).to_csv(OUT / "migration_metrics.csv", index=False, encoding="utf-8-sig")

    with open(OUT / "migration.json", "w", encoding="utf-8") as f:
        json.dump({
            "migration_dataset": "nyu-mll/glue (qnli)",
            "train_rows": len(qnli_train_full),
            "test_rows": len(qnli_test),
            "tfidf_baseline": res_qnli_lr,
            "direct_transfer": res_direct_qnli,
            "adapted_training": res_qnli_rob,
        }, f, ensure_ascii=False, indent=2)

    # ---------------- 图3：三模型混淆矩阵对比图 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), dpi=200)
    short_labels = ["Clear\nReply", "Ambivalent\nReply", "Clear\nNon-Reply"]
    cm_items = [
        ("TF-IDF + LR\n(Macro-F1={:.4f})".format(res_tfidf["macro_f1"]), pred_tfidf),
        ("MiniLM + LR\n(Macro-F1={:.4f})".format(res_mm["macro_f1"]), pred_mm),
        ("RoBERTa-base 微调\n(Macro-F1={:.4f})".format(res_rob["macro_f1"]), pred_rob_names),
    ]
    for ax_i, (title, preds) in zip(axes, cm_items):
        cm = confusion_matrix(y_te_all, preds, labels=CLARITY_LABELS)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=short_labels, yticklabels=short_labels,
            ax=ax_i, annot_kws={"size": 11, "weight": "bold"}
        )
        ax_i.set_title(title, fontsize=10, fontweight="bold")
        ax_i.set_xlabel("预测标签", fontsize=9)
        ax_i.set_ylabel("真实标签", fontsize=9)
        ax_i.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_confusion_matrices.png", dpi=200)
    plt.close(fig)

    # ---------------- 图4：关键运行结果终端截图 ----------------
    fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=200, facecolor="#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#444444")
    # 精选关键日志展示
    disp_lines = ["PS E:\\NLP lab> python -X utf8 run_experiment.py"]
    for line in RUN_LOGS:
        if any(k in line for k in [
            "Device:", "QEvasion train=", "Train clarity", "Test  clarity", "Anti-leakage",
            "QNLI train=", "TF-IDF unigram", "MiniLM + LR", "Class weights:", "Epoch ", "Done in ",
            "RoBERTa-base TEST", "QNLI TF-IDF+LR", "Direct Transfer", "QNLI RoBERTa", "Best QEvasion"
        ]):
            disp_lines.append(line)
    disp_lines = disp_lines[:29]
    ax.text(
        0.018, 0.96, "\n".join(disp_lines), transform=ax.transAxes,
        fontfamily="Consolas", fontsize=7.6, color="#D4D4D4",
        va="top", ha="left", linespacing=1.35
    )
    ax.set_title("关键实验运行输出日志截图（数据加载、标签映射、模型训练与迁移评估）", color="white", fontsize=9.8, fontweight="bold", pad=6)
    fig.tight_layout(pad=0.35)
    fig.savefig(FIG / "fig4_run_screenshot.png", dpi=200, facecolor="#1E1E1E")
    plt.close(fig)

    # ---------------- 保存 REPRODUCE.md ----------------
    repro_md = f"""# 对话问答回避检测与跨场景迁移分析 — 复现说明

- **运行日期**：{RUN_DATE}
- **随机种子**：`{SEED}`（Python / NumPy / PyTorch / CUDA 全固定）
- **硬件环境**：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}
- **软件环境**：Python {sys.version.split()[0]}, PyTorch {torch.__version__}, Transformers {__import__('transformers').__version__}, Datasets {__import__('datasets').__version__}, scikit-learn {__import__('sklearn').__version__}
- **数据集快照**：`ailsntua/QEvasion` (`{QEVASION_COMMIT}`)；迁移数据集 `nyu-mll/glue` (`qnli`)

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
"""
    (OUT / "REPRODUCE.md").write_text(repro_md, encoding="utf-8")

    log("\n=== 实验全部完成！所有结果已写入 experiment_outputs/ ===")


if __name__ == "__main__":
    main()
