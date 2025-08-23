# prediction_new_videos_gui_cli.py
# -*- coding: utf-8 -*-
"""
Predict CRNN on external gray-frame folders (no GT).
Unified look & feel with evaluate_from_gray_folders_multi.py.

- no-discard (border padding) → windows == total frames (N)
- frame scores = window probs "vote-averaged" to frames
- Outputs per folder:
  • *_window_predictions.csv
  • *_frame_scores.csv
  • *_bouts.csv
  • *_summary.txt
- Tk dialog order: Select gray folders first → then choose save root (EN)
- Matplotlib not used here (no GT plots)
- Optional CLI: --frame_dirs ... --out_root ...
"""

import os, re, sys, argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---- Device --------------------------------------------------------
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2, crnn

# ---- Config (unified with evaluate_*.py) ---------------------------
window_size     = 45
sliding_size    = 1          # for no-discard we still shift center by 1
frame_interval  = 1
frame_threshold = 0.3
fps             = 30.0

model_dir = r"C:\Users\user\Scratch-AID\results\07-24_17-28_Window45_no_discard_train1-32"
ckpt_path = os.path.join(model_dir, "checkpoint_best.pkl")

cnn_encoder_params = dict(cnn_out_dim=256, drop_prob=0.20, bn_momentum=0.01)
rnn_decoder_params = dict(use_gru=True, cnn_out_dim=256, rnn_hidden_layers=2,
                          rnn_hidden_nodes=512, num_classes=2, drop_prob=0.20,
                          bidirectional=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🖥️ device:", device)

# ---- Tk GUI helpers (same names) -----------------------------------
def choose_gray_dirs():
    """Select one or more V#_gray_resize folders (or parents that contain them)."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        sys.exit("❌ tkinter is required. (conda install tk)")

    tk.Tk().withdraw()
    selected = []
    while True:
        d = filedialog.askdirectory(title="Select a V#_gray_resize folder OR a parent folder (Cancel = Done)")
        if not d:
            if not selected:
                sys.exit("❌ No folder selected.")
            break
        selected.append(Path(d))
        if not messagebox.askyesno("Add more?", "Do you want to select another folder or root?"):
            break

    # =========================
    # ONLY CHANGE (패턴 완화)
    # 기존: r'V\d+_gray_resize$'
    pat = re.compile(r'[A-Za-z0-9]+_gray_resize$', re.IGNORECASE)
    # =========================

    gray_folders = []
    for p in selected:
        if pat.match(p.name):
            gray_folders.append(p)
        else:
            gray_folders += [q for q in p.iterdir()
                             if q.is_dir() and pat.match(q.name)]
    if not gray_folders:
        sys.exit("❌ Could not find any V#_gray_resize folders.")
    return gray_folders

def choose_out_root():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        sys.exit("❌ tkinter is required. (conda install tk)")
    tk.Tk().withdraw()
    d = filedialog.askdirectory(title="Choose output root for results")
    if not d:
        sys.exit("❌ Output folder not specified.")
    return Path(d)

# ---- Model (same style) --------------------------------------------
def load_model(ckpt_path, device):
    net = nn.Sequential(
        crnn.CNNEncoder(**cnn_encoder_params),
        crnn.RNNDecoder(**rnn_decoder_params)
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        net.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict):
        net.load_state_dict(ckpt)
    elif isinstance(ckpt, nn.Module):
        net = ckpt
    else:
        raise RuntimeError("Unsupported checkpoint format.")
    return net.to(device).eval()

net = load_model(ckpt_path, device)

# ---- Dataset (no-discard; same naming/logic) -----------------------
def clamp_index(i, n):
    return 0 if i < 0 else (n-1 if i >= n else i)

class GrayDataset(Dataset):
    """
    no-discard: every frame is treated as the window 'center' → windows == total frames.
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
        frames = [cv2.imread(self.paths[k], cv2.IMREAD_GRAYSCALE) for k in idxs]
        # (선택) 학습 전처리와 동일하게 중앙정사각+리사이즈를 쓰고 있다면 여기에 추가 가능.
        arr = np.stack(frames)[:, None, :, :]  # (T,1,H,W)
        return torch.from_numpy(arr).float() / 255.

# ---- Per-folder prediction (평가 대신 예측) ------------------------
def predict_folder(folder: Path, out_root: Path):
    tag = folder.name.split('_')[0]  # 'V1', etc.
    print(f"\n▶ {tag}")

    ds = GrayDataset(folder)
    dl = DataLoader(ds, batch_size=8, shuffle=False,
                    num_workers=0, pin_memory=(device.type == "cuda"))

    # 1) Window predictions (windows == N)
    win_probs, win_preds = [], []
    with torch.no_grad():
        for x in tqdm(dl, ncols=100, desc=f"{tag} predict"):
            logits = net(x.to(device, non_blocking=True))
            if logits.dim() == 3 and logits.size(-1) == 2:
                logits = logits.mean(1)
            probs = torch.softmax(logits, 1)[:, 1].cpu().numpy()  # class1 prob
            preds = (probs >= 0.5).astype(int)
            win_probs.extend(probs.tolist())
            win_preds.extend(preds.tolist())

    nF = ds.total
    assert len(win_probs) == nF, f"windows({len(win_probs)}) != frames({nF})"

    # 2) Frame score reconstruction (vote average)
    frame_prob = np.zeros(nF, dtype=np.float32)
    frame_cnt  = np.zeros(nF, dtype=np.float32)
    for wi, idxs in enumerate(ds.window_indices):
        p = win_probs[wi]
        for fi in idxs:
            frame_prob[fi] += p
            frame_cnt[fi]  += 1
    frame_prob /= np.maximum(frame_cnt, 1e-6)
    frame_pred = (frame_prob >= frame_threshold).astype(int)

    # 3) Bout extraction (from frame_pred)
    bouts = []
    in_run = False
    start_i = 0
    for i, v in enumerate(frame_pred):
        if v == 1 and not in_run:
            in_run = True; start_i = i
        elif v == 0 and in_run:
            in_run = False
            s, e = start_i, i-1
            bouts.append(dict(
                start_frame=s+1, end_frame=e+1,
                duration_frames=e - s + 1,
                start_sec=round(s / fps, 6),
                end_sec=round(e / fps, 6),
                duration_sec=round((e - s + 1) / fps, 6),
            ))
    if in_run:
        s, e = start_i, nF-1
        bouts.append(dict(
            start_frame=s+1, end_frame=e+1,
            duration_frames=e - s + 1,
            start_sec=round(s / fps, 6),
            end_sec=round(e / fps, 6),
            duration_sec=round((e - s + 1) / fps, 6),
        ))
    df_bouts = pd.DataFrame(bouts)

    # 4) Save (파일 레이아웃/이름 evaluate와 통일)
    outd = out_root / f"{tag}_{datetime.now():%m%d_%H%M%S}"
    outd.mkdir(parents=True, exist_ok=True)

    # (a) window predictions
    pd.DataFrame({
        "window_index": np.arange(nF),
        "prob_class1":  win_probs,
        "pred_label":   win_preds
    }).to_csv(outd / f"{tag}_window_predictions.csv", index=False)

    # (b) frame scores
    pd.DataFrame({
        "frame_index":  np.arange(nF),
        "prob_class1":  frame_prob,
        "pred_label":   frame_pred
    }).to_csv(outd / f"{tag}_frame_scores.csv", index=False)

    # (c) bouts
    df_bouts.to_csv(outd / f"{tag}_bouts.csv", index=False)
    df_bouts.to_pickle(outd / f"{tag}_bouts.pkl")

    # (d) lightweight summary (GT 없으므로 요약만)
    pos_frames = int(frame_pred.sum())
    with open(outd / f"{tag}_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"[{tag}] frames={nF}, windows={nF}\n")
        f.write(f"frame_threshold={frame_threshold}\n")
        f.write(f"positive_frames={pos_frames} ({100.0*pos_frames/nF:.2f}%)\n")
        f.write(f"n_bouts={len(df_bouts)}\n")
        f.write(f"frame_dir={folder}\n")
        f.write(f"ckpt_path={ckpt_path}\n")

    return dict(
        video=tag,
        frames=nF, windows=nF,
        frame_threshold=frame_threshold,
        n_bouts=len(df_bouts),
        positive_frames=pos_frames,
        positive_rate=round(100.0*pos_frames/nF, 4)
    )

# ---- MAIN (GUI default; optional CLI) ------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Predict CRNN on gray folders (unified style)")
    ap.add_argument("--frame_dirs", type=str, nargs="*", help="paths to V#_gray_resize folders")
    ap.add_argument("--out_root",   type=str, help="output root folder")
    return ap.parse_args()

def main():
    args = parse_args()

    # GUI (evaluate_*와 동일한 UX) -------------------------------
    if not args.frame_dirs or not args.out_root:
        gray_dirs = choose_gray_dirs()
        print(f"\nSelected {len(gray_dirs)} folder(s).")
        out_root  = choose_out_root()
        print(f"Output root: {out_root}")
    else:
        gray_dirs = [Path(p) for p in args.frame_dirs]
        out_root  = Path(args.out_root)
        out_root.mkdir(parents=True, exist_ok=True)
        print(f"\nCLI mode: {len(gray_dirs)} folder(s) → {out_root}")

    all_summ = []
    for d in gray_dirs:
        try:
            m = predict_folder(d, out_root)
            all_summ.append(m)
        except Exception as e:
            print(f"❌ Error on {d}: {e}")

    if all_summ:
        df = pd.DataFrame(all_summ)
        df.to_csv(out_root / "summary_predictions.csv", index=False)
        df.to_pickle(out_root / "summary_predictions.pkl")
        print("📄 Saved summary_predictions.*")

    print("\n✅ All predictions done!")

if __name__ == "__main__":
    main()
