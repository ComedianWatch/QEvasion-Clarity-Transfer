# -*- coding: utf-8 -*-
"""
自然语言处理期末大作业 —— 数据效率（Data Efficiency）扩展实验脚本
在 QNLI (nyu-mll/glue, train=3000, test=500) 上系统比较：
  - 0%（直接迁移 QEvasion -> QNLI）
  - 10%（300 条，嵌套分层采样，3 组随机种子 42/102/202）
  - 30%（900 条，嵌套分层采样，3 组随机种子 42/102/202）
  - 100%（3000 条，seed=42）
四类模型：
  1. TF-IDF (1,2) + balanced LR
  2. all-MiniLM-L6-v2 [u,v,|u-v|,u*v] (1536d) + balanced LR
  3. RoBERTa-base (Vanilla)
  4. QEvasion -> QNLI RoBERTa-base (Warm-Start 中间任务预热)
产出：
  - experiment_outputs/extension_data_efficiency.json / .csv
  - experiment_outputs/extension_case_transitions.csv
  - experiment_outputs/figures/fig5_data_efficiency_curves.png
  - experiment_outputs/figures/fig6_qnli_confusion_progression.png
"""

import os
import sys
import types
import importlib.machinery

if "cv2" not in sys.modules:
    _cv2_stub = types.ModuleType("cv2")
    _cv2_stub.__spec__ = importlib.machinery.ModuleSpec("cv2", None)
    sys.modules["cv2"] = _cv2_stub

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["HF_HOME"] = os.path.join(ROOT, ".hf_cache")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, ".mplconfig"))

import json
import time
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# ---------------- 全局配置 ----------------
SEEDS = [42, 102, 202]
MAIN_SEED = 42
OUT = Path(ROOT) / "experiment_outputs"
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def log(msg):
    print(msg, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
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


class TextPairDataset(Dataset):
    def __init__(self, texts_a, texts_b, labels, tokenizer, max_length=256):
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


def train_roberta_pair(
    model_name,
    train_df,
    val_df,
    test_df,
    label_names,
    label_to_id,
    max_length=256,
    batch_size=8,
    grad_accum=2,
    epochs=4,
    lr=2e-5,
    use_class_weight=False,
    seed=MAIN_SEED,
    init_backbone_state=None,
    return_backbone_state=False,
    task_tag="Task",
):
    set_seed(seed)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label_names)
    )
    if init_backbone_state is not None:
        model.roberta.load_state_dict(init_backbone_state, strict=True)
    model = model.to(DEVICE)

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

    if use_class_weight:
        counts = np.bincount(y_train, minlength=len(label_names)).astype(np.float32)
        weights = counts.sum() / (len(label_names) * np.maximum(counts, 1.0))
        weights_t = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights_t)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(dl_train) / grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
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
        log(f"  [{task_tag}] ep={ep}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}{mark}")
        epoch_logs.append({
            "epoch": ep,
            "train_loss": avg_loss,
            "val_acc": float(val_acc),
            "val_macro_f1": float(val_f1),
        })

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    test_preds, test_probs = predict_dl(dl_test)
    elapsed = round(time.time() - t0, 2)

    backbone_state = None
    if return_backbone_state:
        backbone_state = {k: v.detach().cpu().clone() for k, v in model.roberta.state_dict().items()}

    out = {
        "test_preds": test_preds,
        "test_probs": test_probs,
        "best_epoch": best_epoch,
        "best_val_f1": float(best_val_f1),
        "epoch_logs": epoch_logs,
        "train_seconds": elapsed,
        "backbone_state": backbone_state,
    }
    return model, tokenizer, out


def make_nested_indices(labels, seed):
    all_idx = np.arange(len(labels))
    idx_30, _ = train_test_split(
        all_idx, train_size=900, random_state=seed, stratify=labels
    )
    idx_10, _ = train_test_split(
        idx_30, train_size=300, random_state=seed, stratify=labels[idx_30]
    )
    idx_100 = all_idx.copy()
    # sanity check strict nesting
    assert set(idx_10).issubset(set(idx_30))
    assert set(idx_30).issubset(set(idx_100))
    return {"10%": idx_10, "30%": idx_30, "100%": idx_100}


def main():
    t_start = time.time()
    log("=== 期末大作业数据效率（Data Efficiency）扩展实验开始 ===")
    log(f"Device: {DEVICE} | PyTorch: {torch.__version__} | Seeds: {SEEDS}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. 读取已有快照与迁移基线结果
    qe_train = pd.read_csv(OUT / "train_snapshot.csv").fillna("")
    qe_test = pd.read_csv(OUT / "test_snapshot.csv").fillna("")
    qnli_train = pd.read_csv(OUT / "qnli_train_snapshot.csv").fillna("")
    qnli_test = pd.read_csv(OUT / "qnli_test_snapshot.csv").fillna("")

    with open(OUT / "metrics.json", "r", encoding="utf-8") as f:
        orig_metrics = json.load(f)
    with open(OUT / "migration.json", "r", encoding="utf-8") as f:
        orig_mig = json.load(f)

    y_qe_te = qe_test["label"].values
    y_qnli_tr = qnli_train["label"].values
    y_qnli_te = qnli_test["label"].values

    log(f"Loaded snapshots: QEvasion train={len(qe_train)}, test={len(qe_test)} | QNLI train={len(qnli_train)}, test={len(qnli_test)}")
    log(f"Original QEvasion RoBERTa-base test Macro-F1 = {orig_metrics['results'][3]['macro_f1']:.4f}")
    log(f"Original QNLI direct_transfer Macro-F1       = {orig_mig['direct_transfer']['macro_f1']:.4f}")
    log(f"Original QNLI adapted_training Macro-F1      = {orig_mig['adapted_training']['macro_f1']:.4f}")

    # 2. 复现 QEvasion RoBERTa-base 获取源任务编码器权重（用于 Warm-Start）+ 0% 直接迁移逐样本预测
    log("\n[1] 复现 QEvasion RoBERTa-base 获取 Warm-Start 源域编码器 ...")
    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(qe_train, qe_train["label"], qe_train["group"]))
    tr_idx, va_idx = min(folds, key=lambda pair: abs(len(pair[1]) / len(qe_train) - 0.20))
    qe_tr_sub = qe_train.iloc[tr_idx].reset_index(drop=True)
    qe_val_sub = qe_train.iloc[va_idx].reset_index(drop=True)
    log(f"  Anti-leakage split: tr_sub={len(qe_tr_sub)}, val_sub={len(qe_val_sub)}, overlap={len(set(qe_tr_sub['group']).intersection(set(qe_val_sub['group'])))}")

    qe_model, qe_tok, qe_out = train_roberta_pair(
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
        seed=MAIN_SEED,
        return_backbone_state=True,
        task_tag="QEvasion-Repro",
    )
    qe_pred_names = np.array([ID_TO_CLARITY[i] for i in qe_out["test_preds"]])
    qe_repro_res = evaluate("QEvasion RoBERTa-base (Repro)", y_qe_te, qe_pred_names, CLARITY_LABELS)
    qe_repro_f1 = qe_repro_res["macro_f1"]
    orig_qe_f1 = orig_metrics["results"][3]["macro_f1"]
    log(f"  Repro QEvasion Test Acc={qe_repro_res['accuracy']:.4f} | Macro-F1={qe_repro_f1:.4f} (diff vs orig={qe_repro_f1 - orig_qe_f1:+.4f})")

    # 获取 0% 直接迁移在 QNLI test 上的逐样本预测
    qe_model.eval()
    ds_d = TextPairDataset(qnli_test["text_a"], qnli_test["text_b"], np.zeros(len(qnli_test), dtype=int), qe_tok, max_length=256)
    dl_d = DataLoader(ds_d, batch_size=32, shuffle=False, collate_fn=make_collate_fn(qe_tok.pad_token_id))
    direct_logits = []
    with torch.no_grad():
        for batch in dl_d:
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                o = qe_model(input_ids=batch["input_ids"].to(DEVICE), attention_mask=batch["attention_mask"].to(DEVICE))
            direct_logits.append(o.logits.float().cpu().numpy())
    direct_cls = np.argmax(np.vstack(direct_logits), axis=1)
    direct_preds_repro = np.where(direct_cls == 0, "entailment", "not_entailment")
    direct_res_repro = evaluate("直接迁移 (QEvasion→QNLI)", y_qnli_te, direct_preds_repro, QNLI_LABELS)
    log(f"  Direct Transfer (Repro) Acc={direct_res_repro['accuracy']:.4f} | Macro-F1={direct_res_repro['macro_f1']:.4f}")

    qe_backbone_state = qe_out["backbone_state"]
    del qe_model, qe_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. 预编码 all-MiniLM-L6-v2 句向量
    log("\n[2] 使用 all-MiniLM-L6-v2 预编码 QNLI train/test 句向量 ...")
    t_mm = time.time()
    minilm_name = "sentence-transformers/all-MiniLM-L6-v2"
    mm_tok = AutoTokenizer.from_pretrained(minilm_name)
    mm_mod = AutoModel.from_pretrained(minilm_name).to(DEVICE)

    q_tr_e = encode_texts_minilm(qnli_train["text_a"], mm_tok, mm_mod)
    s_tr_e = encode_texts_minilm(qnli_train["text_b"], mm_tok, mm_mod)
    q_te_e = encode_texts_minilm(qnli_test["text_a"], mm_tok, mm_mod)
    s_te_e = encode_texts_minilm(qnli_test["text_b"], mm_tok, mm_mod)

    Xtr_mm_all = np.hstack([q_tr_e, s_tr_e, np.abs(q_tr_e - s_tr_e), q_tr_e * s_tr_e])
    Xte_mm = np.hstack([q_te_e, s_te_e, np.abs(q_te_e - s_te_e), q_te_e * s_te_e])
    mm_encode_sec = round(time.time() - t_mm, 2)
    log(f"  MiniLM embeddings ready: shape={Xtr_mm_all.shape}, encode_time={mm_encode_sec}s")

    del mm_mod, mm_tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. 运行四类模型 × {10%, 30%, 100%} 矩阵
    raw_runs = []
    seed42_preds = {"0%_Direct": direct_preds_repro}
    seed42_cms = {"0%_Direct": direct_res_repro["confusion_matrix"]}

    ratio_cfg = [
        ("10%", SEEDS, 5),
        ("30%", SEEDS, 4),
        ("100%", [MAIN_SEED], 3),
    ]

    for ratio, seeds, n_epochs in ratio_cfg:
        log(f"\n[3] === 数据比例 {ratio} (seeds={seeds}, roberta_epochs={n_epochs}) ===")
        for seed in seeds:
            nested = make_nested_indices(y_qnli_tr, seed)
            sub_idx = nested[ratio]
            sub_df = qnli_train.iloc[sub_idx].reset_index(drop=True)
            y_sub = sub_df["label"].values
            n_sub = len(sub_df)

            # 4.1 TF-IDF (1,2) + balanced LR
            t0 = time.time()
            vec = TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=50000,
                sublinear_tf=True, strip_accents="unicode"
            )
            Xtr_tf = vec.fit_transform(sub_df["text"])
            Xte_tf = vec.transform(qnli_test["text"])
            clf_tf = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0, random_state=seed)
            clf_tf.fit(Xtr_tf, y_sub)
            pr_tf = clf_tf.predict(Xte_tf)
            sec_tf = round(time.time() - t0, 2)
            res_tf = evaluate(f"TF-IDF+LR@{ratio}", y_qnli_te, pr_tf, QNLI_LABELS)
            res_tf.update({"model_family": "TF-IDF+LR", "ratio": ratio, "n_train": n_sub, "seed": seed, "train_seconds": sec_tf})
            raw_runs.append(res_tf)
            log(f"  [TF-IDF+LR   | {ratio:4s} | s={seed}] n={n_sub:4d} | Acc={res_tf['accuracy']:.4f} | Macro-F1={res_tf['macro_f1']:.4f} ({sec_tf}s)")
            if seed == MAIN_SEED:
                seed42_preds[f"{ratio}_TF-IDF"] = pr_tf

            # 4.2 all-MiniLM-L6-v2 + balanced LR
            t0 = time.time()
            Xtr_mm = Xtr_mm_all[sub_idx]
            clf_mm = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed)
            clf_mm.fit(Xtr_mm, y_sub)
            pr_mm = clf_mm.predict(Xte_mm)
            sec_mm = round(time.time() - t0, 2)
            res_mm = evaluate(f"MiniLM+LR@{ratio}", y_qnli_te, pr_mm, QNLI_LABELS)
            res_mm.update({"model_family": "MiniLM+LR", "ratio": ratio, "n_train": n_sub, "seed": seed, "train_seconds": sec_mm})
            raw_runs.append(res_mm)
            log(f"  [MiniLM+LR   | {ratio:4s} | s={seed}] n={n_sub:4d} | Acc={res_mm['accuracy']:.4f} | Macro-F1={res_mm['macro_f1']:.4f} ({sec_mm}s)")
            if seed == MAIN_SEED:
                seed42_preds[f"{ratio}_MiniLM"] = pr_mm

            # 80/20 分层切分供 RoBERTa 验证早停
            tr_sub_df, val_sub_df = train_test_split(
                sub_df, test_size=0.2, random_state=seed, stratify=y_sub
            )
            tr_sub_df = tr_sub_df.reset_index(drop=True)
            val_sub_df = val_sub_df.reset_index(drop=True)

            # 4.3 RoBERTa-base (Vanilla)
            m_van, _, out_van = train_roberta_pair(
                model_name="roberta-base",
                train_df=tr_sub_df,
                val_df=val_sub_df,
                test_df=qnli_test,
                label_names=QNLI_LABELS,
                label_to_id=QNLI_TO_ID,
                max_length=256,
                batch_size=8,
                grad_accum=2,
                epochs=n_epochs,
                lr=2e-5,
                use_class_weight=False,
                seed=seed,
                init_backbone_state=None,
                task_tag=f"Vanilla-{ratio}-s{seed}",
            )
            pr_van = np.array([ID_TO_QNLI[i] for i in out_van["test_preds"]])
            res_van = evaluate(f"RoBERTa-Vanilla@{ratio}", y_qnli_te, pr_van, QNLI_LABELS)
            res_van.update({
                "model_family": "RoBERTa-base (Vanilla)",
                "ratio": ratio,
                "n_train": n_sub,
                "n_tr_sub": len(tr_sub_df),
                "n_val_sub": len(val_sub_df),
                "seed": seed,
                "epochs": n_epochs,
                "best_epoch": out_van["best_epoch"],
                "best_val_f1": out_van["best_val_f1"],
                "train_seconds": out_van["train_seconds"],
                "epoch_logs": out_van["epoch_logs"],
            })
            raw_runs.append(res_van)
            log(f"  => Vanilla   | {ratio:4s} | s={seed} | best_ep={out_van['best_epoch']} | Acc={res_van['accuracy']:.4f} | Macro-F1={res_van['macro_f1']:.4f} ({out_van['train_seconds']}s)")
            if seed == MAIN_SEED:
                seed42_preds[f"{ratio}_Vanilla"] = pr_van
                seed42_cms[f"{ratio}_Vanilla"] = res_van["confusion_matrix"]
            del m_van
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 4.4 QEvasion -> QNLI RoBERTa-base (Warm-Start)
            m_ws, _, out_ws = train_roberta_pair(
                model_name="roberta-base",
                train_df=tr_sub_df,
                val_df=val_sub_df,
                test_df=qnli_test,
                label_names=QNLI_LABELS,
                label_to_id=QNLI_TO_ID,
                max_length=256,
                batch_size=8,
                grad_accum=2,
                epochs=n_epochs,
                lr=2e-5,
                use_class_weight=False,
                seed=seed,
                init_backbone_state=qe_backbone_state,
                task_tag=f"WarmStart-{ratio}-s{seed}",
            )
            pr_ws = np.array([ID_TO_QNLI[i] for i in out_ws["test_preds"]])
            res_ws = evaluate(f"QEvasion→QNLI Warm-Start@{ratio}", y_qnli_te, pr_ws, QNLI_LABELS)
            res_ws.update({
                "model_family": "QEvasion→QNLI (Warm-Start)",
                "ratio": ratio,
                "n_train": n_sub,
                "n_tr_sub": len(tr_sub_df),
                "n_val_sub": len(val_sub_df),
                "seed": seed,
                "epochs": n_epochs,
                "best_epoch": out_ws["best_epoch"],
                "best_val_f1": out_ws["best_val_f1"],
                "train_seconds": out_ws["train_seconds"],
                "epoch_logs": out_ws["epoch_logs"],
            })
            raw_runs.append(res_ws)
            log(f"  => WarmStart | {ratio:4s} | s={seed} | best_ep={out_ws['best_epoch']} | Acc={res_ws['accuracy']:.4f} | Macro-F1={res_ws['macro_f1']:.4f} ({out_ws['train_seconds']}s)")
            if seed == MAIN_SEED:
                seed42_preds[f"{ratio}_WarmStart"] = pr_ws
                seed42_cms[f"{ratio}_WarmStart"] = res_ws["confusion_matrix"]
            del m_ws
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 5. 聚合统计表（含 mean ± std, 相对全量保持率 R(p), 每百样本边际增益, Warm-Start 增益 Δ_warm）
    log("\n[4] 汇总统计指标 ...")
    model_order = [
        "TF-IDF+LR",
        "MiniLM+LR",
        "RoBERTa-base (Vanilla)",
        "QEvasion→QNLI (Warm-Start)",
    ]
    ratio_n = {"0%": 0, "10%": 300, "30%": 900, "100%": 3000}

    summary_rows = []
    # 加入 0% 直接迁移记录
    direct_ref = orig_mig["direct_transfer"]
    summary_rows.append({
        "model_family": "QEvasion→QNLI (Warm-Start)",
        "ratio": "0%",
        "n_train": 0,
        "n_seeds": 1,
        "seed42_acc": direct_res_repro["accuracy"],
        "seed42_macro_f1": direct_res_repro["macro_f1"],
        "mean_acc": direct_res_repro["accuracy"],
        "std_acc": 0.0,
        "mean_macro_p": direct_res_repro["macro_precision"],
        "mean_macro_r": direct_res_repro["macro_recall"],
        "mean_macro_f1": direct_res_repro["macro_f1"],
        "std_macro_f1": 0.0,
        "mean_entail_f1": direct_res_repro["per_class"]["entailment"]["f1"],
        "mean_not_entail_f1": direct_res_repro["per_class"]["not_entailment"]["f1"],
        "mean_train_sec": 0.0,
        "orig_migration_json_f1": direct_ref["macro_f1"],
        "note": "零样本直接迁移 (Clear Reply -> entailment)",
    })

    for mf in model_order:
        for ratio in ["10%", "30%", "100%"]:
            grp = [r for r in raw_runs if r["model_family"] == mf and r["ratio"] == ratio]
            accs = [r["accuracy"] for r in grp]
            f1s = [r["macro_f1"] for r in grp]
            mps = [r["macro_precision"] for r in grp]
            mrs = [r["macro_recall"] for r in grp]
            ef1s = [r["per_class"]["entailment"]["f1"] for r in grp]
            nef1s = [r["per_class"]["not_entailment"]["f1"] for r in grp]
            secs = [r["train_seconds"] for r in grp]
            s42 = [r for r in grp if r["seed"] == MAIN_SEED][0]
            summary_rows.append({
                "model_family": mf,
                "ratio": ratio,
                "n_train": ratio_n[ratio],
                "n_seeds": len(grp),
                "seed42_acc": s42["accuracy"],
                "seed42_macro_f1": s42["macro_f1"],
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                "mean_macro_p": float(np.mean(mps)),
                "mean_macro_r": float(np.mean(mrs)),
                "mean_macro_f1": float(np.mean(f1s)),
                "std_macro_f1": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                "mean_entail_f1": float(np.mean(ef1s)),
                "mean_not_entail_f1": float(np.mean(nef1s)),
                "mean_train_sec": float(np.mean(secs)),
            })

    sum_df = pd.DataFrame(summary_rows)

    # 计算相对全量保持率 R(p) = F1(p) / F1(100%)
    f1_100 = {}
    for mf in model_order:
        f1_100[mf] = sum_df.loc[(sum_df["model_family"] == mf) & (sum_df["ratio"] == "100%"), "mean_macro_f1"].values[0]
    sum_df["retention_rate"] = sum_df.apply(lambda r: r["mean_macro_f1"] / f1_100[r["model_family"]], axis=1)

    # 计算每百样本边际 Macro-F1 增益（相对于上一档数据量）
    prev_map = {"10%": "0%", "30%": "10%", "100%": "30%"}
    marginal_list = []
    for _, row in sum_df.iterrows():
        mf, rt = row["model_family"], row["ratio"]
        if rt == "0%":
            marginal_list.append(np.nan)
            continue
        prev_rt = prev_map[rt]
        prev_rows = sum_df[(sum_df["model_family"] == mf) & (sum_df["ratio"] == prev_rt)]
        if len(prev_rows) == 0:
            marginal_list.append(np.nan)
            continue
        dn = row["n_train"] - prev_rows.iloc[0]["n_train"]
        df1 = row["mean_macro_f1"] - prev_rows.iloc[0]["mean_macro_f1"]
        marginal_list.append(df1 / (dn / 100.0) if dn > 0 else np.nan)
    sum_df["marginal_f1_per_100"] = marginal_list

    # 计算 Warm-Start 相对 Vanilla 的增益 Δ_warm
    delta_warm = []
    for _, row in sum_df.iterrows():
        if row["model_family"] == "QEvasion→QNLI (Warm-Start)" and row["ratio"] in ["10%", "30%", "100%"]:
            van_f1 = sum_df.loc[
                (sum_df["model_family"] == "RoBERTa-base (Vanilla)") & (sum_df["ratio"] == row["ratio"]),
                "mean_macro_f1",
            ].values[0]
            delta_warm.append(row["mean_macro_f1"] - van_f1)
        else:
            delta_warm.append(np.nan)
    sum_df["delta_warm_vs_vanilla"] = delta_warm

    sum_df.to_csv(OUT / "extension_data_efficiency.csv", index=False, encoding="utf-8-sig")
    log("\n--- 数据效率汇总表 ---")
    for _, r in sum_df.iterrows():
        dw = f" | Δ_warm={r['delta_warm_vs_vanilla']:+.4f}" if pd.notna(r["delta_warm_vs_vanilla"]) else ""
        log(f"  {r['model_family']:27s} | {r['ratio']:4s} (n={int(r['n_train']):4d}) | F1={r['mean_macro_f1']:.4f}±{r['std_macro_f1']:.4f} | R={r['retention_rate']*100:5.1f}%{dw}")

    # 6. 逐样本演变与案例筛选（seed=42）
    trans_df = pd.DataFrame({
        "id": np.arange(len(qnli_test)),
        "question": qnli_test["text_a"],
        "sentence": qnli_test["text_b"],
        "gold": y_qnli_te,
        "pred_0pct_direct": seed42_preds["0%_Direct"],
        "pred_10pct_vanilla": seed42_preds["10%_Vanilla"],
        "pred_10pct_warmstart": seed42_preds["10%_WarmStart"],
        "pred_30pct_vanilla": seed42_preds["30%_Vanilla"],
        "pred_30pct_warmstart": seed42_preds["30%_WarmStart"],
        "pred_100pct_vanilla": seed42_preds["100%_Vanilla"],
        "pred_100pct_warmstart": seed42_preds["100%_WarmStart"],
    })
    trans_df["ok_0"] = trans_df["pred_0pct_direct"] == trans_df["gold"]
    trans_df["ok_10"] = trans_df["pred_10pct_vanilla"] == trans_df["gold"]
    trans_df["ok_30"] = trans_df["pred_30pct_vanilla"] == trans_df["gold"]
    trans_df["ok_100"] = trans_df["pred_100pct_vanilla"] == trans_df["gold"]
    trans_df["ok_10_ws"] = trans_df["pred_10pct_warmstart"] == trans_df["gold"]

    # 标记翻转类型
    def tag_case(r):
        if (not r["ok_0"]) and r["ok_10"] and r["ok_30"] and r["ok_100"]:
            return "0%错→10%对(持续正确)"
        if (not r["ok_10"]) and r["ok_30"] and r["ok_100"]:
            return "10%错→30%对(持续正确)"
        if (not r["ok_30"]) and r["ok_100"]:
            return "30%错→100%对"
        if (not r["ok_100"]) and (not r["ok_30"]):
            return "全比例仍错(难题)"
        return "其他"

    trans_df["transition_tag"] = trans_df.apply(tag_case, axis=1)
    trans_df.to_csv(OUT / "extension_case_transitions.csv", index=False, encoding="utf-8-sig")

    flip_stats = {
        "0pct_wrong_to_10pct_right": int(((~trans_df["ok_0"]) & trans_df["ok_10"]).sum()),
        "0pct_right_to_10pct_wrong": int((trans_df["ok_0"] & (~trans_df["ok_10"])).sum()),
        "10pct_wrong_to_30pct_right": int(((~trans_df["ok_10"]) & trans_df["ok_30"]).sum()),
        "10pct_right_to_30pct_wrong": int((trans_df["ok_10"] & (~trans_df["ok_30"])).sum()),
        "30pct_wrong_to_100pct_right": int(((~trans_df["ok_30"]) & trans_df["ok_100"]).sum()),
        "30pct_right_to_100pct_wrong": int((trans_df["ok_30"] & (~trans_df["ok_100"])).sum()),
        "all_correct_0_10_30_100": int((trans_df["ok_0"] & trans_df["ok_10"] & trans_df["ok_30"] & trans_df["ok_100"]).sum()),
        "all_wrong_10_30_100": int(((~trans_df["ok_10"]) & (~trans_df["ok_30"]) & (~trans_df["ok_100"])).sum()),
        "ws10_beats_van10": int((trans_df["ok_10_ws"] & (~trans_df["ok_10"])).sum()),
        "van10_beats_ws10": int((trans_df["ok_10"] & (~trans_df["ok_10_ws"])).sum()),
    }
    log(f"\nFlip stats (seed=42): {flip_stats}")

    # 7. 保存完整 JSON
    ext_json = {
        "run_date": "2026-12-23",
        "device": str(DEVICE),
        "seeds": SEEDS,
        "qnli_train_total": len(qnli_train),
        "qnli_test_total": len(qnli_test),
        "minilm_encode_seconds": mm_encode_sec,
        "qevasion_repro": {
            "accuracy": qe_repro_res["accuracy"],
            "macro_f1": qe_repro_res["macro_f1"],
            "orig_macro_f1": orig_qe_f1,
            "diff_vs_orig": qe_repro_res["macro_f1"] - orig_qe_f1,
            "best_epoch": qe_out["best_epoch"],
            "train_seconds": qe_out["train_seconds"],
        },
        "direct_transfer_repro": direct_res_repro,
        "direct_transfer_orig_json": orig_mig["direct_transfer"],
        "adapted_100pct_orig_json": orig_mig["adapted_training"],
        "summary": sum_df.replace({np.nan: None}).to_dict(orient="records"),
        "flip_stats_seed42": flip_stats,
        "raw_runs": raw_runs,
        "total_seconds": round(time.time() - t_start, 2),
    }
    with open(OUT / "extension_data_efficiency.json", "w", encoding="utf-8") as f:
        json.dump(ext_json, f, ensure_ascii=False, indent=2)

    # 8. 绘制 fig5：双子图（缩放曲线 + 保持率与 Warm-Start 增益）
    log("\n[5] 绘制 fig5 与 fig6 高分辨率图表 ...")
    sns.set_theme(style="whitegrid", font="Microsoft YaHei", font_scale=0.95)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=200)
    x_pos = np.array([0, 1, 2, 3])
    x_labels = ["0%\n(0条)", "10%\n(300条)", "30%\n(900条)", "100%\n(3000条)"]

    style_map = {
        "TF-IDF+LR": ("#7F8C8D", "s", "--", "TF-IDF + LR"),
        "MiniLM+LR": ("#27AE60", "^", "-.", "MiniLM + LR (双塔)"),
        "RoBERTa-base (Vanilla)": ("#2E6F95", "o", "-", "RoBERTa-base (Vanilla)"),
        "QEvasion→QNLI (Warm-Start)": ("#C0392B", "D", "-", "QEvasion→QNLI (Warm-Start)"),
    }

    ax0 = axes[0]
    for mf in model_order:
        color, marker, ls, label = style_map[mf]
        sub = sum_df[sum_df["model_family"] == mf].copy()
        xs, ys, es = [], [], []
        for idx_p, rt in enumerate(["0%", "10%", "30%", "100%"]):
            m_row = sub[sub["ratio"] == rt]
            if len(m_row) > 0:
                xs.append(x_pos[idx_p])
                ys.append(m_row.iloc[0]["mean_macro_f1"])
                es.append(m_row.iloc[0]["std_macro_f1"])
        ax0.errorbar(
            xs, ys, yerr=es, color=color, marker=marker, linestyle=ls,
            linewidth=2.1, markersize=6.8, capsize=3.5, label=label
        )
        # 标注关键点数值
        for x_i, y_i in zip(xs, ys):
            dy = 0.022
            if mf == "RoBERTa-base (Vanilla)" and x_i in [1, 2]:
                dy = -0.042
            if mf == "QEvasion→QNLI (Warm-Start)" and x_i == 3:
                dy = -0.042
            ax0.text(x_i, y_i + dy, f"{y_i:.3f}", ha="center", va="center", fontsize=7.6, color=color, fontweight="bold")

    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(x_labels, fontsize=9)
    ax0.set_ylim(0.32, 0.94)
    ax0.set_ylabel("QNLI 测试集 Macro-F1", fontsize=10, fontweight="bold")
    ax0.set_xlabel("目标域 QNLI 标注训练数据比例（样本量）", fontsize=9.5)
    ax0.set_title("(a) 四类模型随标注规模的 Macro-F1 缩放曲线\n（10% 与 30% 为 3 个随机种子均值 ± 标准差）", fontsize=10, fontweight="bold")
    ax0.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax0.grid(True, linestyle=":", alpha=0.6)

    # 右子图：10%/30%/100% 相对全量保持率 + Δ_warm 注释
    ax1 = axes[1]
    rts_bar = ["10%", "30%", "100%"]
    bx = np.arange(len(rts_bar))
    bw = 0.19
    for k, mf in enumerate(model_order):
        color, _, _, label = style_map[mf]
        vals = [
            sum_df.loc[(sum_df["model_family"] == mf) & (sum_df["ratio"] == rt), "retention_rate"].values[0] * 100.0
            for rt in rts_bar
        ]
        bars = ax1.bar(bx + (k - 1.5) * bw, vals, width=bw, color=color, alpha=0.9, label=label)
        for b, v in zip(bars, vals):
            if rt != "100%" or k == 0:
                pass
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6, rotation=0, color="#222222")

    # 在底部/顶部标注 Warm-Start Δ_warm
    dw_texts = []
    for rt in rts_bar:
        dw_val = sum_df.loc[
            (sum_df["model_family"] == "QEvasion→QNLI (Warm-Start)") & (sum_df["ratio"] == rt),
            "delta_warm_vs_vanilla",
        ].values[0]
        dw_texts.append(f"{rt}: {dw_val:+.3f}")
    ax1.text(
        0.5, 0.04,
        "Warm-Start 迁移增益 Δ_warm (QE→QNLI − Vanilla):  " + "  |  ".join(dw_texts),
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF8E7", edgecolor="#D4A017", alpha=0.95),
    )
    ax1.axhline(100, color="#555555", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(bx)
    ax1.set_xticklabels(["10% (300条)", "30% (900条)", "100% (3000条)"], fontsize=9)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("相对 100% 全量 Macro-F1 保持率 (%)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("目标域 QNLI 标注训练数据比例", fontsize=9.5)
    ax1.set_title("(b) 不同标注预算下的性能保持率与预热迁移增益\n（100% 时各模型基准定义为 100%）", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.4, ncol=2, frameon=True)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIG / "fig5_data_efficiency_curves.png", dpi=200)
    plt.close(fig)

    # 9. 绘制 fig6：QNLI 四阶段混淆矩阵演变图 (seed=42, Vanilla RoBERTa)
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), dpi=200)
    cm_specs = [
        ("0% 直接迁移\n(QEvasion→QNLI)", seed42_cms["0%_Direct"], direct_res_repro["macro_f1"], direct_res_repro["per_class"]["entailment"]["recall"]),
        ("10% 标注 (300条)\nRoBERTa-base (s=42)", seed42_cms["10%_Vanilla"],
         sum_df.loc[(sum_df["model_family"] == "RoBERTa-base (Vanilla)") & (sum_df["ratio"] == "10%"), "seed42_macro_f1"].values[0],
         seed42_cms["10%_Vanilla"][0][0] / 247.0),
        ("30% 标注 (900条)\nRoBERTa-base (s=42)", seed42_cms["30%_Vanilla"],
         sum_df.loc[(sum_df["model_family"] == "RoBERTa-base (Vanilla)") & (sum_df["ratio"] == "30%"), "seed42_macro_f1"].values[0],
         seed42_cms["30%_Vanilla"][0][0] / 247.0),
        ("100% 标注 (3000条)\nRoBERTa-base (s=42)", seed42_cms["100%_Vanilla"],
         sum_df.loc[(sum_df["model_family"] == "RoBERTa-base (Vanilla)") & (sum_df["ratio"] == "100%"), "seed42_macro_f1"].values[0],
         seed42_cms["100%_Vanilla"][0][0] / 247.0),
    ]
    lbls_short = ["entailment", "not_\nentailment"]
    for ax_i, (title, cm, mf1, ent_rec) in zip(axes, cm_specs):
        cm_arr = np.array(cm)
        sns.heatmap(
            cm_arr, annot=True, fmt="d", cmap="Blues", cbar=False,
            vmin=0, vmax=253,
            xticklabels=lbls_short, yticklabels=lbls_short,
            ax=ax_i, annot_kws={"size": 11.5, "weight": "bold"},
        )
        ax_i.set_title(f"{title}\nF1={mf1:.3f} | Entail-R={ent_rec*100:.1f}%", fontsize=9.2, fontweight="bold")
        ax_i.set_xlabel("预测标签", fontsize=8.8)
        ax_i.set_ylabel("真实标签", fontsize=8.8)
        ax_i.tick_params(labelsize=8.2)
    fig.suptitle("QNLI 测试集 (n=500) 上随标注比例提升的混淆矩阵演变（seed=42）", fontsize=11.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_qnli_confusion_progression.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    log(f"\n=== 扩展实验全部完成！总耗时 {time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    main()
