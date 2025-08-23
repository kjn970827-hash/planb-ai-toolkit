# -*- coding: utf-8 -*-
"""
@file name  : common_tools.py
@brief      : AID-Scratch 구조 기반 학습/검증/시각화/추론 유틸리티 (GPU 연동 + tqdm + AMP 옵션)
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt

# seaborn이 없는 환경 대비 (선택적)
try:
    import seaborn as sns
    _HAVE_SNS = True
except Exception:
    _HAVE_SNS = False


# ───────────── Metrics helpers ─────────────
def metrics_from_confmat(conf_mat: np.ndarray):
    """Binary(2x2) or multi-class 혼동행렬에서 macro 평균 Precision/Recall/F1 계산."""
    conf = conf_mat.astype(float)
    eps = 1e-7
    precisions, recalls, f1s = [], [], []
    for i in range(conf.shape[0]):
        tp = conf[i, i]
        fp = conf[:, i].sum() - tp
        fn = conf[i, :].sum() - tp
        prec = tp / (tp + fp + eps)
        rec  = tp / (tp + fn + eps)
        f1   = 2 * prec * rec / (prec + rec + eps)
        precisions.append(prec); recalls.append(rec); f1s.append(f1)
    return {
        "precision_macro": float(np.mean(precisions)),
        "recall_macro": float(np.mean(recalls)),
        "f1_macro": float(np.mean(f1s)),
        "acc": float(conf.trace() / (conf.sum() + 1e-7))
    }


# ───────────── Trainer ─────────────
class ModelTrainer(object):

    @staticmethod
    def train(data_loader, model, loss_f, optimizer, epoch_id, device, max_epoch, num_labels, use_amp=False):
        model.train()
        conf_mat = np.zeros((num_labels, num_labels), dtype=np.int64)
        loss_sum, sample_cnt = 0.0, 0

        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        pbar = tqdm(data_loader, desc=f"Training Epoch {epoch_id+1}/{max_epoch}")
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.int64, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(inputs)
                loss = loss_f(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # update stats
            with torch.no_grad():
                _, predicted = torch.max(outputs, 1)
                for j in range(labels.size(0)):
                    cate_i = int(labels[j].item())
                    pre_i = int(predicted[j].item())
                    conf_mat[cate_i, pre_i] += 1
                bs = labels.size(0)
                loss_sum += float(loss.item()) * bs
                sample_cnt += bs

            acc_now = conf_mat.trace() / max(1, conf_mat.sum())
            pbar.set_postfix(loss=f"{loss_sum/max(1,sample_cnt):.4f}", acc=f"{acc_now:.4f}")

        acc_avg = conf_mat.trace() / max(1, conf_mat.sum())
        return (loss_sum / max(1, sample_cnt)), acc_avg, conf_mat

    @staticmethod
    @torch.no_grad()
    def valid(data_loader, model, loss_f, device, num_labels, use_amp=False):
        model.eval()
        conf_mat = np.zeros((num_labels, num_labels), dtype=np.int64)
        loss_sum, sample_cnt = 0.0, 0

        pbar = tqdm(data_loader, desc="Validation")
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.int64, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(inputs)
                loss = loss_f(outputs, labels)

            _, predicted = torch.max(outputs, 1)
            for j in range(labels.size(0)):
                cate_i = int(labels[j].item())
                pre_i = int(predicted[j].item())
                conf_mat[cate_i, pre_i] += 1

            bs = labels.size(0)
            loss_sum += float(loss.item()) * bs
            sample_cnt += bs

            acc_now = conf_mat.trace() / max(1, conf_mat.sum())
            pbar.set_postfix(loss=f"{loss_sum/max(1,sample_cnt):.4f}", acc=f"{acc_now:.4f}")

        acc_avg = conf_mat.trace() / max(1, conf_mat.sum())
        return (loss_sum / max(1, sample_cnt)), acc_avg, conf_mat


# ───────────── Inference helpers for PR/ROC/Threshold ─────────────
@torch.no_grad()
def infer_probs_labels(data_loader, model, device, use_amp=False):
    """
    검증 세트에서 양성 클래스 확률(probs)과 GT 라벨(labels)을 수집.
    returns: probs (N,), labels (N,)
    """
    model.eval()
    all_probs, all_labels = [], []
    pbar = tqdm(data_loader, desc="Collecting probs/labels")
    for inputs, labels in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.int64, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(inputs)              # (B, 2)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
    probs = np.concatenate(all_probs) if all_probs else np.array([])
    labels = np.concatenate(all_labels) if all_labels else np.array([])
    return probs, labels


def find_best_threshold(probs, labels, mode="max_f1", step=0.01, min_recall=None, min_precision=None):
    """
    probs ∈ [0,1], labels ∈ {0,1}
    mode:
      - "max_f1" (기본)
      - "max_precision_at_recall" (min_recall 필요)
      - "max_recall_at_precision" (min_precision 필요)
    returns: best_t, stats(dict)
    """
    eps = 1e-7
    ts = np.arange(0.0, 1.0 + 1e-9, step)
    best_t, best_score = 0.5, -1
    best = {"precision": 0, "recall": 0, "f1": 0}

    for t in ts:
        pred = (probs >= t).astype(int)
        tp = ((pred == 1) & (labels == 1)).sum()
        fp = ((pred == 1) & (labels == 0)).sum()
        fn = ((pred == 0) & (labels == 1)).sum()
        prec = tp / (tp + fp + eps)
        rec  = tp / (tp + fn + eps)
        f1   = 2 * prec * rec / (prec + rec + eps)

        if mode == "max_f1":
            score = f1
            cond_ok = True
        elif mode == "max_precision_at_recall":
            if min_recall is None: raise ValueError("min_recall is required")
            score = prec
            cond_ok = (rec >= min_recall)
        elif mode == "max_recall_at_precision":
            if min_precision is None: raise ValueError("min_precision is required")
            score = rec
            cond_ok = (prec >= min_precision)
        else:
            raise ValueError("unknown mode")

        if cond_ok and score > best_score:
            best_score = score
            best_t = float(t)
            best = {"precision": float(prec), "recall": float(rec), "f1": float(f1)}

    return best_t, {"mode": mode, "score": float(best_score), **best}


def plot_pr_curve(probs, labels, out_path):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    prec, rec, _ = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    plt.figure()
    plt.plot(rec, prec, label=f"AP={ap:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve"); plt.legend()
    plt.tight_layout(); plt.savefig(out_path); plt.close()
    return float(ap)


def plot_roc_curve(probs, labels, out_path):
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(out_path); plt.close()
    return float(roc_auc)


def save_threshold_report(out_json, threshold, stats_dict, ap=None, roc_auc=None, extra=None):
    payload = {
        "recommended_threshold": float(threshold),
        "criterion": stats_dict.get("mode", "max_f1"),
        "precision_at_best": stats_dict.get("precision"),
        "recall_at_best": stats_dict.get("recall"),
        "f1_at_best": stats_dict.get("f1"),
        "score": stats_dict.get("score"),
        "average_precision": ap,
        "roc_auc": roc_auc,
    }
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_json


# ───────────── Visualization ─────────────
def show_confMat(confusion_mat, classes, set_name, out_dir, verbose=False):
    os.makedirs(out_dir, exist_ok=True)

    cls_num = len(classes)
    confusion_mat = confusion_mat.astype(float)

    # 행 정규화 버전(표시용)
    confusion_mat_N = confusion_mat.copy()
    for i in range(cls_num):
        row_sum = confusion_mat[i, :].sum()
        if row_sum > 0:
            confusion_mat_N[i, :] /= row_sum

    plt.figure()
    plt.imshow(confusion_mat_N, cmap=plt.cm.Greys, vmin=0.0, vmax=1.0)
    plt.colorbar(label="Row-Normalized")

    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=60)
    plt.yticks(ticks, classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - {set_name}')

    # 원시 카운트를 텍스트로 표기
    for i in range(cls_num):
        for j in range(cls_num):
            plt.text(j, i, int(confusion_mat[i, j]), va='center', ha='center',
                     color='red', fontsize=10)

    save_path = os.path.join(out_dir, f'Confusion_Matrix_{set_name}.png')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    if verbose:
        for i in range(cls_num):
            row_sum = confusion_mat[i, :].sum()
            col_sum = confusion_mat[:, i].sum()
            recall = confusion_mat[i, i] / (row_sum + 1e-7)
            precision = confusion_mat[i, i] / (col_sum + 1e-7)
            print(f"Class {classes[i]} | Total: {row_sum:.0f} | "
                  f"Correct: {confusion_mat[i, i]:.0f} | Recall: {recall:.2%} | Precision: {precision:.2%}")

    return save_path


def show_confMat_simple(confusion, classes=["Not Scratch", "Scratch"]):
    """seaborn 없으면 matplotlib로 대체."""
    if _HAVE_SNS:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('Confusion Matrix')
        return fig
    else:
        plt.figure(figsize=(5, 4))
        plt.imshow(confusion, cmap='Blues')
        for i in range(len(classes)):
            for j in range(len(classes)):
                plt.text(j, i, int(confusion[i, j]), ha='center', va='center')
        plt.xticks(np.arange(len(classes)), classes, rotation=45)
        plt.yticks(np.arange(len(classes)), classes)
        plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix')
        fig = plt.gcf()
        return fig


def plot_line(train_x, train_y, valid_x, valid_y, mode, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure()
    plt.plot(train_x, train_y, label='Train')
    plt.plot(valid_x, valid_y, label='Valid')
    plt.ylabel(mode.capitalize())
    plt.xlabel('Epoch')
    location = 'upper right' if mode == 'loss' else 'upper left'
    plt.legend(loc=location)
    plt.title(mode.upper())
    save_path = os.path.join(out_dir, f'{mode}.png')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return save_path


# ───────────── Misc ─────────────
def seconds_to_str(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02}"
