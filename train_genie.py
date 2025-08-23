# -*- coding: utf-8 -*-
"""
train_genie.py
AID-Scratch 구조 기반 학습 스크립트 (GPU 기반)
- AMP(autocast) 토글
- 재현성(seed) 고정
- ReduceLROnPlateau 스케줄러(토글)
- 조기 종료(토글)
- 체크포인트 확장 (best.pkl + checkpoint_best.pth/last.pth)
- 학습 종료 후: PR/ROC 곡선 저장 + best-F1 기준 threshold 추천(JSON 리포트)
"""

import os
import json
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from tqdm import tqdm

from mouse_data import mouse_Dataset
from crnn import CRNN
from common_tools import (
    ModelTrainer, show_confMat, plot_line,
    infer_probs_labels, find_best_threshold,
    plot_pr_curve, plot_roc_curve, save_threshold_report
)

# ─────────────────────────── Utils ───────────────────────────
def set_seed(seed=42):
    import numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def f1_from_confmat(conf):
    # conf: [[tn, fp],[fn, tp]]
    tp = conf[1, 1]
    fp = conf[0, 1]
    fn = conf[1, 0]
    return (2 * tp) / (2 * tp + fp + fn + 1e-7)


def save_checkpoint(path, epoch, model, optimizer, best_f1, params):
    ckpt = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_f1": best_f1,
        "params": params,
    }
    torch.save(ckpt, path)


def load_checkpoint(path, model, optimizer=None, map_location="cuda"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


# ─────────────────────────── Main ───────────────────────────
def main():
    # ====== 기본 설정 ======
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    if not torch.cuda.is_available():
        raise EnvironmentError("❌ CUDA(GPU)를 사용할 수 없습니다. GPU 환경에서 실행해주세요.")
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    gpu_idx = torch.cuda.current_device()
    print(f"🖥️ GPU 사용 중: {torch.cuda.get_device_name(gpu_idx)}")

    set_seed(42)

    # ====== 하이퍼파라미터/옵션 ======
    window_size = 45
    sliding_size = 8          # 프레임 정밀↑이면 1 권장
    positive_frame_thres = 23
    remove_bound = False
    frame_interval = 1

    batch_size = 4
    learning_rate = 1e-4
    MAX_EPOCH = 20

    USE_AMP = True
    USE_SCHEDULER = True
    USE_EARLY_STOP = False
    EARLY_PATIENCE = 5

    # 재시작 체크포인트 (없으면 None)
    RESUME_CKPT = None

    train_video = list(range(1, 33))
    valid_video = list(range(33, 41))

    # ====== 경로 ======
    # data_dir는 "프로젝트 루트"로 잡고, frames_subdir로 프레임 폴더 지정 권장
    project_root = os.path.join(BASE_DIR, "..")
    img_dir = project_root  # mouse_Dataset 내부에서 frames_subdir와 결합/탐색
    label_path = os.path.join(project_root, "annotation", "Video_annotation_V1-V40.tsv")

    run_tag = datetime.now().strftime("%m-%d_%H-%M") + f"_Window{window_size}_stride{sliding_size}"
    SAVE_DIR = os.path.join(project_root, "results", run_tag)
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ====== 파라미터 기록 ======
    params = {
        "window_size": window_size,
        "sliding_size": sliding_size,
        "positive_frame_thres": positive_frame_thres,
        "remove_bound": remove_bound,
        "frame_interval": frame_interval,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_epoch": MAX_EPOCH,
        "train_videos": train_video,
        "valid_videos": valid_video,
        "model": "CRNN",
        "label_path": label_path,
        "use_amp": USE_AMP,
        "use_scheduler": USE_SCHEDULER,
        "use_early_stop": USE_EARLY_STOP,
        "early_patience": EARLY_PATIENCE,
        "resume_ckpt": RESUME_CKPT,
        "frames_subdir": "scratch_frames_gray",
    }
    with open(os.path.join(SAVE_DIR, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=4, ensure_ascii=False)

    # ====== 데이터셋 ======
    train_dataset = mouse_Dataset(
        data_dir=img_dir,
        frames_subdir="scratch_frames_gray",
        label_path=label_path,
        window_size=window_size,
        sliding_size=sliding_size,
        positive_frame_thres=positive_frame_thres,
        frame_interval=frame_interval,
        remove_bound=remove_bound,
        validation=False,
        train_video=train_video,
    )
    print("📦 Train dataset samples:", len(train_dataset))

    valid_dataset = mouse_Dataset(
        data_dir=img_dir,
        frames_subdir="scratch_frames_gray",
        label_path=label_path,
        window_size=window_size,
        sliding_size=sliding_size,
        positive_frame_thres=positive_frame_thres,
        frame_interval=frame_interval,
        remove_bound=remove_bound,
        validation=True,
        predict_video=valid_video,  # 내부에서 표준화되어 처리
    )

    num_workers = 0  # Windows 안정성; 여유 되면 2~4 + persistent_workers=True
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0)
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0)
    )

    # ====== 모델/옵티마/스케줄러 ======
    model = CRNN(num_classes=2).to(device)
    loss_f = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    ) if USE_SCHEDULER else None

    start_epoch = 0
    best_f1 = 0.0
    if RESUME_CKPT is not None and os.path.isfile(RESUME_CKPT):
        ckpt = load_checkpoint(RESUME_CKPT, model, optimizer, map_location=device)
        start_epoch = ckpt.get("epoch", 0)
        best_f1 = ckpt.get("best_f1", 0.0)
        print(f"🔁 Resumed from {RESUME_CKPT} @ epoch {start_epoch}, best_f1={best_f1:.4f}")

    # ====== 로그 파일 ======
    log_path = os.path.join(SAVE_DIR, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,train_acc,valid_loss,valid_acc,f1_score,lr\n")

    # ====== 학습 루프 ======
    train_loss_all, train_acc_all, valid_loss_all, valid_acc_all = [], [], [], []
    wait = 0  # early-stop 대기 카운터

    for epoch in range(start_epoch, MAX_EPOCH):
        print(f"\n📌 Epoch {epoch+1}/{MAX_EPOCH}")

        tr_loss, tr_acc, tr_conf = ModelTrainer.train(
            train_loader, model, loss_f, optimizer,
            epoch, device, MAX_EPOCH, num_labels=2, use_amp=USE_AMP
        )
        va_loss, va_acc, va_conf = ModelTrainer.valid(
            valid_loader, model, loss_f, device, num_labels=2, use_amp=USE_AMP
        )

        train_loss_all.append(tr_loss)
        train_acc_all.append(tr_acc)
        valid_loss_all.append(va_loss)
        valid_acc_all.append(va_acc)

        # 시각화용 혼동행렬 PNG 저장
        show_confMat(tr_conf, ["non-scratch", "scratch"], "train", SAVE_DIR)
        show_confMat(va_conf, ["non-scratch", "scratch"], "valid", SAVE_DIR)

        # frame-level F1
        f1 = f1_from_confmat(va_conf)

        # 스케줄러
        if scheduler is not None:
            scheduler.step(f1)
        curr_lr = optimizer.param_groups[0]["lr"]

        # 체크포인트 (last)
        save_checkpoint(os.path.join(SAVE_DIR, "checkpoint_last.pth"),
                        epoch+1, model, optimizer, best_f1, params)

        # 베스트 모델 갱신 시 저장
        if f1 > best_f1:
            best_f1 = f1
            # torch 전통 형태(best.pkl)
            torch.save({
                "epoch": epoch+1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_f1": best_f1,
                "params": params,
            }, os.path.join(SAVE_DIR, "best.pkl"))

            # 단순 state_dict 백업
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"best_model_epoch{epoch+1}.pth"))
            save_checkpoint(os.path.join(SAVE_DIR, "checkpoint_best.pth"),
                            epoch+1, model, optimizer, best_f1, params)

            print(f"✅ Best @ epoch {epoch+1} | F1={f1:.4f}")
            wait = 0
        else:
            wait += 1
            print(f"⏳ No improvement ({wait}/{EARLY_PATIENCE}) | Best F1={best_f1:.4f}")

        # 로그 기록
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch+1},{tr_loss:.4f},{tr_acc:.4f},{va_loss:.4f},{va_acc:.4f},{f1:.4f},{curr_lr:.6g}\n")

        # 조기 종료
        if USE_EARLY_STOP and wait >= EARLY_PATIENCE:
            print("⏹️ Early stopping triggered.")
            break

    # ====== 학습 곡선 저장 ======
    epochs_range = list(range(1, start_epoch + len(train_loss_all) + 1))
    plot_line(epochs_range, train_loss_all, epochs_range, valid_loss_all, 'loss', SAVE_DIR)
    plot_line(epochs_range, train_acc_all, epochs_range, valid_acc_all, 'acc', SAVE_DIR)

    # ====== 학습 종료 후: 베스트 모델로 PR/ROC & Threshold 추천 ======
    # best.pkl이 있으면 그걸 로드해서 평가
    best_pkl = os.path.join(SAVE_DIR, "best.pkl")
    if os.path.isfile(best_pkl):
        print("\n🔎 Loading best.pkl for final PR/ROC & threshold...")
        state = torch.load(best_pkl, map_location=device)
        model.load_state_dict(state["model_state_dict"])
    else:
        print("\n⚠️ best.pkl이 없어 현재 모델 상태로 진행합니다.")

    # 검증 세트에서 확률/라벨 수집
    probs, y = infer_probs_labels(valid_loader, model, device, use_amp=USE_AMP)

    # best threshold (F1 최대 기준)
    best_t, stats = find_best_threshold(probs, y, mode="max_f1", step=0.01)

    # PR/ROC 커브 저장
    ap = plot_pr_curve(probs, y, os.path.join(SAVE_DIR, "pr_curve.png"))
    roc_auc = plot_roc_curve(probs, y, os.path.join(SAVE_DIR, "roc_curve.png"))

    # JSON 리포트 저장 (+ 메타)
    save_threshold_report(
        os.path.join(SAVE_DIR, "threshold_report.json"),
        threshold=best_t,
        stats_dict=stats,
        ap=ap, roc_auc=roc_auc,
        extra={"picked_model": "best.pkl", "notes": "F1-max threshold on validation set"}
    )

    print(f"\n📊 Recommended threshold: {best_t:.3f} | "
          f"F1={stats.get('f1'):.3f}, P={stats.get('precision'):.3f}, R={stats.get('recall'):.3f}, "
          f"AP={ap:.3f}, ROC-AUC={roc_auc:.3f}")

    print("\n🎯 학습 완료. 모든 결과가 저장되었습니다.")
    print(f"📁 SAVE_DIR: {SAVE_DIR}\n")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
