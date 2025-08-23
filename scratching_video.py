# annotate_by_frame_gui.py
# ─────────────────────────────────────────────────────────────
# • GUI(파일 선택창)로 영상·CSV·출력 파일 지정
# • CSV의 pred_label == 1 인 프레임에 "SCRATCHING!!" 텍스트 오버레이
#   - CSV 컬럼: frame_idx, frame_prob, pred_label(0/1) 등
# ─────────────────────────────────────────────────────────────
import cv2, os, sys
import pandas as pd
import numpy as np
from pathlib import Path

# ─── GUI (tkinter) ──────────────────────────────────────────
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    sys.exit("❌ tkinter 를 찾을 수 없습니다.  (conda:  conda install tk)")

def choose_file(title, ftypes):
    tk.Tk().withdraw()                # 메인 윈도우 숨김
    return filedialog.askopenfilename(title=title, filetypes=ftypes)

def choose_save_file(title, default_name):
    tk.Tk().withdraw()
    return filedialog.asksaveasfilename(
        title=title, initialfile=default_name,
        defaultextension=".mp4",
        filetypes=[("MP4 video", "*.mp4")]
    )

# ─── STEP 1: 영상 선택 ──────────────────────────────────────
video_path = choose_file("원본 영상 선택", [("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
if not video_path:
    sys.exit("취소됨: 영상 파일이 선택되지 않았습니다.")

# ─── STEP 2: CSV 선택 ───────────────────────────────────────
csv_path = choose_file("frame_scores CSV 선택", [("CSV files", "*.csv")])
if not csv_path:
    sys.exit("취소됨: CSV가 선택되지 않았습니다.")

# ─── STEP 3: 저장 경로 선택 ─────────────────────────────────
default_out = f"{Path(video_path).stem}_annotated.mp4"
out_path = choose_save_file("저장할 MP4 지정", default_out)
if not out_path:
    sys.exit("취소됨: 저장 경로가 지정되지 않았습니다.")

print(f"[INFO] video : {video_path}")
print(f"[INFO] csv   : {csv_path}")
print(f"[INFO] output: {out_path}")

# ─── CSV → 예측 레이블 배열 ---------------------------------
try:
    df = pd.read_csv(csv_path)
except Exception as e:
    sys.exit(f"❌ CSV 읽기 실패: {e}")

if "pred_label" not in df.columns:
    sys.exit("❌ CSV 에 'pred_label' 컬럼이 없습니다.")

preds = df["pred_label"].astype(int).values
n_frames_csv = len(preds)
print(f"[INFO] CSV frames: {n_frames_csv}")

# ─── 비디오 열기 -------------------------------------------
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    sys.exit(f"❌ 영상 열기 실패: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"[INFO] Video frames: {n_frames_vid} | FPS: {fps:.2f}")

if n_frames_vid < n_frames_csv:
    messagebox.showwarning("프레임 수 경고", "CSV 프레임 수가 영상보다 깁니다.\n초과 분은 무시합니다.")
elif n_frames_vid > n_frames_csv:
    # preds 배열을 영상 길이에 맞춰 0 패딩
    preds = np.append(preds, np.zeros(n_frames_vid - n_frames_csv, dtype=int))

# ─── VideoWriter 설정 ---------------------------------------
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

# ─── 글꼴 / 색상 / 위치 -------------------------------------
FONT        = cv2.FONT_HERSHEY_SIMPLEX
TEXT        = "SCRATCHING!!"
COLOR       = (0, 0, 255)      # BGR → 빨강
FONT_SCALE  = 1.5
THICKNESS   = 3
TEXT_POS    = (50, 60)         # 좌측 상단

# ─── 메인 루프 ---------------------------------------------
idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    if idx < len(preds) and preds[idx] == 1:
        cv2.putText(frame, TEXT, TEXT_POS, FONT,
                    FONT_SCALE, COLOR, THICKNESS, cv2.LINE_AA)
    writer.write(frame)
    idx += 1

cap.release()
writer.release()
print(f"✅ 완료: {out_path}")
