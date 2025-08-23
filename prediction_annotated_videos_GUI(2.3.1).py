# evaluate_from_gray_folders_multi.py
# -*- coding: utf-8 -*-
"""
Evaluate CRNN using multiple external gray-frame folders.

- no-discard (border padding) → windows == total frames (N)
- frame scores = window probs "vote-averaged" to frames
- Metrics:
  • Frame-based: Precision / Recall / F1 (+ confusion matrix)
  • Event-based (IoU≥event_iou_thresh): Precision / Recall / F1 (bout-level)
- Adds reference-based preprocessing (histogram match + scale normalization)
- Adds threshold auto-sweep (no-label) and best-F1 (with GT) reporting
- Matplotlib offscreen (Agg) to avoid GUI conflicts.
"""

import os, re, sys, itertools, json
from datetime import datetime
from pathlib import Path

# ---- Prevent GUI/plot backend conflicts (must be before pyplot)
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2, crnn

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, precision_recall_curve

# ---- Tk GUI helpers ------------------------------------------------
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    sys.exit("❌ tkinter is required. (conda install tk)")

# ---- Config (unified with prediction_new_videos.py) ----------------
window_size       = 45
sliding_size      = 1          # for no-discard we still shift center by 1
frame_interval    = 1
frame_threshold   = 0.3        # config threshold (as-is)
fps               = 30.0
event_iou_thresh  = 0.3        # for bout-level metrics
AUTO_SWEEP_ENABLE = True       # no-label thresholding (“prediction” style)

model_dir = r"C:\Users\user\Scratch-AID\results\07-24_17-28_Window45_no_discard_train1-32"
ckpt_path = os.path.join(model_dir, "checkpoint_best.pkl")
label_tsv = r"C:\Users\user\Scratch-AID\annotation\Video_finetuning.tsv"  # if exists, will be used

cnn_encoder_params = dict(cnn_out_dim=256, drop_prob=0.20, bn_momentum=0.01)
rnn_decoder_params = dict(use_gru=True, cnn_out_dim=256, rnn_hidden_layers=2,
                          rnn_hidden_nodes=512, num_classes=2, drop_prob=0.20,
                          bidirectional=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🖥️ device:", device)

# ===================================================================
# Reference-based preprocessing (Histogram match + Scale normalize)
# ===================================================================
REF_GRAY = None           # (300x300, uint8)
TARGET_AREA = None        # px^2, estimated from REF_GRAY

def _ask_ref_image():
    """Ask for a reference gray image (300x300). Return path or None."""
    tk.Tk().withdraw()
    f = filedialog.askopenfilename(
        title="Select reference gray image (300x300). Cancel = auto-generate from first folder",
        filetypes=[("Image", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"), ("All files", "*.*")]
    )
    return f or None

def _load_ref_gray_from_image(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise RuntimeError(f"Failed to read reference image: {path}")
    if g.shape != (300,300):
        g = cv2.resize(g, (300,300), interpolation=cv2.INTER_AREA)
    return g

def _build_ref_from_folder(gray_folder: Path, take_n=300):
    imgs = sorted(gray_folder.glob("img*.*"),
                  key=lambda p: int(re.search(r'img(\d+)', p.stem).group(1)))
    if not imgs:
        raise RuntimeError(f"No frames in {gray_folder}")
    frames = []
    for p in imgs[:take_n]:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None: continue
        if g.shape != (300,300):
            g = cv2.resize(g, (300,300), interpolation=cv2.INTER_AREA)
        frames.append(g)
    if not frames:
        raise RuntimeError("Failed to accumulate frames for reference.")
    ref = np.median(np.stack(frames,0), axis=0).astype(np.uint8)
    return ref

def _estimate_mouse_area(gray300):
    g = cv2.GaussianBlur(gray300, (5,5), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    th = 255 - th  # mouse is often darker
    cnts,_ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max((cv2.contourArea(c) for c in cnts), default=0.0)

def _match_histogram_gray(src_gray, ref_gray):
    s_hist,_ = np.histogram(src_gray.ravel(), 256, [0,256])
    r_hist,_ = np.histogram(ref_gray.ravel(), 256, [0,256])
    s_cdf = np.cumsum(s_hist).astype(np.float32); s_cdf /= (s_cdf[-1] + 1e-9)
    r_cdf = np.cumsum(r_hist).astype(np.float32); r_cdf /= (r_cdf[-1] + 1e-9)
    lut = np.zeros(256, np.uint8); r_idx = 0
    for s_idx in range(256):
        while r_idx < 255 and r_cdf[r_idx] < s_cdf[s_idx]:
            r_idx += 1
        lut[s_idx] = r_idx
    return cv2.LUT(src_gray, lut)

def _scale_to_target(gray300, target_area):
    A = _estimate_mouse_area(gray300)
    if A <= 1.0:
        return gray300
    s = (target_area / A)**0.5
    newsz = max(64, int(round(300*s)))
    resized = cv2.resize(gray300, (newsz, newsz), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((300,300), np.uint8)
    y0 = max(0, (300-newsz)//2); x0 = max(0, (300-newsz)//2)
    y1 = min(300, y0+newsz);     x1 = min(300, x0+newsz)
    canvas[y0:y1, x0:x1] = resized[:y1-y0, :x1-x0]
    return canvas

def _preprocess_with_reference(gray300):
    if REF_GRAY is None:
        return gray300
    g = _match_histogram_gray(gray300, REF_GRAY)
    if TARGET_AREA is not None and TARGET_AREA > 0:
        g = _scale_to_target(g, TARGET_AREA)
    return g

def _choose_threshold_no_label(probs, bins=100):
    """No-GT threshold from prob distribution (knee)."""
    probs = np.asarray(probs).clip(0,1)
    hist, edges = np.histogram(probs, bins=bins, range=(0,1), density=True)
    cdf = np.cumsum(hist); cdf /= (cdf[-1] + 1e-9)
    grad = np.gradient(cdf)
    knee = edges[1:][np.argmax(grad)]
    return float(np.clip(knee, 0.10, 0.60))

def _choose_best_threshold_by_f1(probs, y_true):
    """With GT: pick threshold that maximizes F1 (frame-level)."""
    prec, rec, thr = precision_recall_curve(y_true, probs)
    f1s = 2*prec*rec/(prec+rec+1e-9)
    i   = int(np.nanargmax(f1s))
    th  = thr[max(0, i-1)] if len(thr) > 0 else 0.5   # thr len = len(prec)-1
    return float(np.clip(th, 0.0, 1.0)), float(f1s[i]), float(prec[i]), float(rec[i])

# ---- Dialogs (EN) --------------------------------------------------
def choose_gray_dirs():
    """Select one or more *_gray_resize folders (or roots that contain them)."""
    tk.Tk().withdraw()
    selected = []
    while True:
        d = filedialog.askdirectory(title="Select a *_gray_resize folder OR a parent folder (Cancel = Done)")
        if not d:
            if not selected:
                sys.exit("❌ No folder selected.")
            break
        selected.append(Path(d))
        if not messagebox.askyesno("Add more?", "Do you want to select another folder or root?"):
            break

    pattern = re.compile(r'[A-Za-z0-9]+_gray_resize$', re.IGNORECASE)
    gray_folders = []
    for p in selected:
        if pattern.match(p.name):
            gray_folders.append(p)
        else:
            gray_folders += [q for q in p.iterdir()
                             if q.is_dir() and pattern.match(q.name)]
    if not gray_folders:
        sys.exit("❌ Could not find any *_gray_resize folders.")
    return gray_folders

def choose_out_root():
    tk.Tk().withdraw()
    d = filedialog.askdirectory(title="Choose output root for results")
    if not d:
        sys.exit("❌ Output folder not specified.")
    return Path(d)

# ---- Model ---------------------------------------------------------
def load_model(ckpt_path, device):
    net = nn.Sequential(
        crnn.CNNEncoder(**cnn_encoder_params),
        crnn.RNNDecoder(**rnn_decoder_params)
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        net.load_state_dict(ckpt["model_state_dict"])
    else:
        net.load_state_dict(ckpt)
    return net.to(device).eval()

net = load_model(ckpt_path, device)

# ---- GT for IoU (optional) ----------------------------------------
gt_all = None
if os.path.isfile(label_tsv):
    # file with columns: start, end, video (no header, TSV/whitespace OK)
    gt_all = pd.read_csv(label_tsv, sep=r"\s+",
                         names=["start","end","video"], header=None)
    gt_all["video"] = gt_all["video"].astype(str)

def iou(a, b):
    s = max(a["start"], b["start"]); e = min(a["end"], b["end"])
    inter = max(0, e - s + 1)
    union = (a["end"]-a["start"]+1) + (b["end"]-b["start"]+1) - inter
    return inter/union if union else 0.0

# ---- Dataset (no-discard, border replicate padding) ----------------
def clamp_index(i, n):
    if i < 0: return 0
    if i >= n: return n-1
    return i

class GrayDataset(Dataset):
    """
    no-discard: every frame is the window 'center' → windows == total frames.
    window_indices[k]: frame indices (with padding) covered by the k-th window.
    """
    def __init__(self, folder: Path):
        imgs = sorted(folder.glob("img*.*"),
                      key=lambda p: int(re.search(r'img(\d+)', p.stem).group(1)))
        if not imgs:
            raise FileNotFoundError(f"No frames in {folder}")
        self.paths  = [str(p) for p in imgs]
        self.total  = len(self.paths)
        self.starts = list(range(self.total))
        half_left  = (window_size - 1) // 2
        self.window_indices = []
        for c in self.starts:
            idxs = [clamp_index(c - half_left + j*frame_interval, self.total)
                    for j in range(window_size)]
            self.window_indices.append(idxs)

    def __len__(self): return len(self.starts)

    def __getitem__(self, i):
        idxs = self.window_indices[i]
        frames = []
        for k in idxs:
            g = cv2.imread(self.paths[k], cv2.IMREAD_GRAYSCALE)
            # reference-based preprocessing (match + scale)
            g = _preprocess_with_reference(g)
            frames.append(g)
        arr = np.stack(frames)[:, None, :, :]  # (T,1,H,W)
        return torch.from_numpy(arr).float() / 255.

# ---- Per-folder evaluation ----------------------------------------
def evaluate_folder(folder: Path, out_root: Path):
    tag = folder.name.split('_')[0]  # 'A5', 'V1', etc.
    print(f"\n▶ {tag}")

    ds = GrayDataset(folder)
    dl = DataLoader(ds, batch_size=8, shuffle=False,
                    num_workers=0, pin_memory=(device.type == "cuda"))

    # 1) Window predictions (windows == N)
    win_probs = []
    with torch.no_grad():
        for x in tqdm(dl, ncols=100, desc=f"{tag} predict"):
            logits = net(x.to(device, non_blocking=True))
            if logits.dim() == 3 and logits.size(-1) == 2:
                logits = logits.mean(1)
            p1 = torch.softmax(logits, 1)[:, 1].cpu().tolist()
            win_probs.extend(p1)

    assert len(win_probs) == ds.total, f"windows({len(win_probs)}) != frames({ds.total})"

    # 2) Frame score reconstruction (vote average)
    nF = ds.total
    frame_prob = np.zeros(nF, dtype=np.float32)
    frame_cnt  = np.zeros(nF, dtype=np.float32)

    for wi, idxs in enumerate(ds.window_indices):
        p = win_probs[wi]
        for fi in idxs:
            frame_prob[fi] += p
            frame_cnt[fi]  += 1

    frame_prob /= np.maximum(frame_cnt, 1e-6)

    # thresholds:
    th_cfg = frame_threshold
    th_auto = _choose_threshold_no_label(frame_prob) if AUTO_SWEEP_ENABLE else th_cfg

    # If GT available, compute best-F1 threshold (frame-level)
    th_best = None; bestF1 = bestP = bestR = None
    y_true = None
    if gt_all is not None:
        y_true = np.zeros(nF, dtype=int)
        for _, row in gt_all[gt_all.video == tag][["start","end"]].iterrows():
            s = max(int(row.start) - 1, 0)
            e = min(int(row.end)   - 1, nF - 1)
            y_true[s:e+1] = 1
        th_best, bestF1, bestP, bestR = _choose_best_threshold_by_f1(frame_prob, y_true)

    # Predictions at each threshold
    frame_pred_cfg  = (frame_prob >= th_cfg ).astype(int)
    frame_pred_auto = (frame_prob >= th_auto).astype(int)
    frame_pred_best = (frame_prob >= th_best).astype(int) if th_best is not None else None

    # 3) Frame-based metrics
    metrics_frame = {}
    cm_cfg = cm_auto = cm_best = None
    def _frame_metrics(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        TN, FP, FN, TP = cm.ravel()
        return dict(
            TN=int(TN), FP=int(FP), FN=int(FN), TP=int(TP),
            Precision=precision_score(y_true, y_pred, zero_division=0),
            Recall=recall_score(y_true, y_pred, zero_division=0),
            F1=f1_score(y_true, y_pred, zero_division=0),
        ), cm

    if y_true is not None:
        metrics_frame["config"], cm_cfg = _frame_metrics(y_true, frame_pred_cfg)
        metrics_frame["auto"],  cm_auto = _frame_metrics(y_true, frame_pred_auto)
        if frame_pred_best is not None:
            metrics_frame["bestF1"], cm_best = _frame_metrics(y_true, frame_pred_best)
    else:
        metrics_frame = None

    # 4) Bout extraction (from auto threshold by default)
    #    → 파일 저장은 auto 결과로, 필요시 config/best도 함께 저장 가능
    use_pred = frame_pred_auto
    bouts = []
    in_run = False; start_i = 0
    for i, v in enumerate(use_pred):
        if v == 1 and not in_run:
            in_run = True; start_i = i
        elif v == 0 and in_run:
            in_run = False
            s, e = start_i, i-1
            bouts.append(dict(
                start_frame=s+1, end_frame=e+1,
                duration_frames=e-s+1,
                start_sec=round(s/fps,6),
                end_sec=round(e/fps,6),
                duration_sec=round((e-s+1)/fps,6),
            ))
    if in_run:
        s, e = start_i, nF-1
        bouts.append(dict(
            start_frame=s+1, end_frame=e+1,
            duration_frames=e-s+1,
            start_sec=round(s/fps,6),
            end_sec=round(e/fps,6),
            duration_sec=round((e-s+1)/fps,6),
        ))
    df_bouts = pd.DataFrame(bouts)

    # 5) Event-based (IoU≥event_iou_thresh) metrics (if GT available)
    metrics_event = {}
    if gt_all is not None:
        gt = gt_all[gt_all.video == tag][["start","end"]].reset_index(drop=True)
        def _event_metrics(df_pred):
            TP_iou = 0; matched = set()
            for _, p in df_pred.iterrows():
                best_i, best_v = None, 0
                pa = dict(start=int(p.start_frame), end=int(p.end_frame))
                for gi, g in gt.iterrows():
                    ga = dict(start=int(g.start), end=int(g.end))
                    v = iou(pa, ga)
                    if v > best_v:
                        best_v, best_i = v, gi
                if best_v >= event_iou_thresh:
                    TP_iou += 1
                    matched.add(best_i)
            FP_iou = len(df_pred) - TP_iou
            FN_iou = len(gt) - len(matched)
            P = TP_iou / (TP_iou + FP_iou) if TP_iou + FP_iou else 0.0
            R = TP_iou / (TP_iou + FN_iou) if TP_iou + FN_iou else 0.0
            F1 = 2*P*R/(P+R) if (P+R) else 0.0
            return dict(Precision=P, Recall=R, F1=F1,
                        TP=TP_iou, FP=FP_iou, FN=FN_iou)
        metrics_event["auto"] = _event_metrics(df_bouts)

    # 6) Save
    outd = out_root / f"{tag}_{datetime.now():%m%d_%H%M%S}"
    outd.mkdir(parents=True, exist_ok=True)

    # (a) window predictions
    pd.DataFrame({
        "window_index": np.arange(len(win_probs)),
        "prob_class1":  win_probs
    }).to_csv(outd / f"{tag}_window_predictions.csv", index=False)

    # (b) frame scores (also save thresholds used)
    pd.DataFrame({
        "frame_index":  np.arange(nF),
        "prob_class1":  frame_prob,
        "pred_label_cfg":   frame_pred_cfg,
        "pred_label_auto":  frame_pred_auto,
        **({"pred_label_bestF1": frame_pred_best} if frame_pred_best is not None else {})
    }).to_csv(outd / f"{tag}_frame_scores.csv", index=False)

    # (c) bouts (auto)
    df_bouts.to_csv(outd / f"{tag}_bouts.csv", index=False)
    df_bouts.to_pickle(outd / f"{tag}_bouts.pkl")

    # (d) metrics + confusion matrix
    with open(outd / f"{tag}_metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"[{tag}] frames={nF}, windows={len(win_probs)}\n")
        f.write(f"threshold_config={th_cfg:.6f}\n")
        f.write(f"threshold_auto(no-label)={th_auto:.6f}\n")
        if th_best is not None:
            f.write(f"threshold_bestF1(with-GT)={th_best:.6f}  (valF1={bestF1:.6f}, P={bestP:.6f}, R={bestR:.6f})\n")
        f.write("\n")
        if metrics_frame is not None:
            f.write("# Frame-based metrics\n")
            for k,v in metrics_frame.items():
                f.write(f"[{k}]\n")
                for kk,vv in v.items():
                    f.write(f"{kk}={vv:.6f}" if isinstance(vv,float) else f"{kk}={vv}")
                    f.write("\n")
                f.write("\n")
        if metrics_event:
            f.write("# Event-based (IoU>={}) metrics (auto)\n".format(event_iou_thresh))
            for kk,vv in metrics_event["auto"].items():
                f.write(f"{kk}={vv:.6f}" if isinstance(vv,float) else f"{kk}={vv}")
                f.write("\n")

    # Confusion matrix images/files only if GT exists
    if metrics_frame is not None:
        # save cm for config/auto/bestF1 if available
        def _save_cm(cm, name):
            np.savetxt(outd / f"{tag}_confusion_matrix_{name}.csv",
                       cm, delimiter=",", fmt="%d", header="Pred0,Pred1", comments="")
            fig, ax = plt.subplots()
            im = ax.imshow(cm)
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, f"{v}", va='center', ha='center', fontsize=12)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            ax.set_title(f"{tag} Confusion Matrix ({name})")
            fig.tight_layout()
            fig.savefig(outd / f"{tag}_confusion_matrix_{name}.png", dpi=300)
            plt.close(fig)
        if cm_cfg is not None:  _save_cm(cm_cfg,  "config")
        if cm_auto is not None: _save_cm(cm_auto, "auto")
        if cm_best is not None: _save_cm(cm_best, "bestF1")

    # Return for summary
    return dict(
        video=tag,
        frames=nF, windows=len(win_probs),
        threshold_config=th_cfg,
        threshold_auto=th_auto,
        threshold_bestF1=(th_best if th_best is not None else np.nan),
        Frame_F1_config=(metrics_frame["config"]["F1"] if metrics_frame else np.nan),
        Frame_F1_auto=(metrics_frame["auto"]["F1"] if metrics_frame else np.nan),
        Frame_F1_bestF1=(metrics_frame["bestF1"]["F1"] if (metrics_frame and "bestF1" in metrics_frame) else np.nan),
        Event_F1_IoU_auto=(metrics_event["auto"]["F1"] if metrics_event else np.nan)
    )

# ---- MAIN ----------------------------------------------------------
def main():
    # 1) Select gray folders
    gray_dirs = choose_gray_dirs()
    print(f"\nSelected {len(gray_dirs)} folder(s).")

    # 2) Then choose output root
    out_root  = choose_out_root()
    print(f"Output root: {out_root}")

    # 3) Prepare reference (ask -> fallback to first folder median)
    global REF_GRAY, TARGET_AREA
    try:
        ref_path = _ask_ref_image()
        if ref_path:
            REF_GRAY = _load_ref_gray_from_image(ref_path)
            print("Reference image loaded.")
        else:
            REF_GRAY = _build_ref_from_folder(gray_dirs[0])
            print("Reference image auto-built from first folder (median of first frames).")
        TARGET_AREA = _estimate_mouse_area(REF_GRAY)
        if TARGET_AREA <= 1.0:
            TARGET_AREA = 8000.0
        # save ref info
        ref_dir = out_root / f"ref_{datetime.now():%m%d_%H%M%S}"
        ref_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ref_dir/"reference_gray.png"), REF_GRAY)
        with open(ref_dir/"reference_info.json", "w", encoding="utf-8") as f:
            json.dump(dict(target_area=TARGET_AREA), f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"⚠️ Reference preparation failed ({e}). Proceeding without reference.")
        REF_GRAY, TARGET_AREA = None, None

    # 4) Evaluate folders
    all_metrics = []
    for d in gray_dirs:
        try:
            m = evaluate_folder(d, out_root)
            all_metrics.append(m)
        except Exception as e:
            print(f"❌ Error on {d}: {e}")

    # 5) Save summary
    if len(all_metrics) > 0:
        df = pd.DataFrame(all_metrics)
        df.to_csv(out_root / "summary_metrics.csv", index=False)
        df.to_pickle(out_root / "summary_metrics.pkl")
        print("📄 Saved summary_metrics.*")

    print("\n✅ All evaluations done!")

if __name__ == "__main__":
    main()
