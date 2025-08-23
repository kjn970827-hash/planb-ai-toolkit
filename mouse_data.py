# -*- coding: utf-8 -*-
import os
import re
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


def label_lis(dat_frame: pd.DataFrame):
    """
    TSV에서 한 비디오에 대해 [Start_frame, End_frame] 구간들의
    프레임 인덱스를 모두 펼쳐서 정렬한 리스트를 반환.
    """
    dat_frame = dat_frame.reset_index(drop=True)
    out = []
    for i in range(len(dat_frame)):
        s = int(dat_frame["Start_frame"][i])
        e = int(dat_frame["End_frame"][i])
        if e < s:
            s, e = e, s
        out += list(range(s, e + 1))
    out.sort()
    return out


class mouse_Dataset(Dataset):
    """
    통합 Dataset
    - 학습/검증/평가(annotated): TSV를 읽어 (tensor, label) 반환
    - 신규 예측(predict_new=True): TSV 없이 (tensor)만 반환

    프레임 폴더 예:
      {root}/scratch_frames_gray/A5_gray_resize/img0.jpg, img1.jpg, ...
      {root}/scratch_frames_gray/V33_gray_resize/img0.jpg, ...

    내부 ID 포맷:
      "{video_id}_gray_resize_img{idx}"
    """
    def __init__(
        self,
        data_dir="C:/Users/user/Scratch-AID",
        window_size=45,
        sliding_size=8,
        positive_frame_thres=23,
        frame_interval=3,
        validation=False,
        predict_new=False,
        remove_bound=True,
        predict_video=None,                     # "A5" / "V33" / 33 / ["A5","V33"] 등 모두 허용
        train_video=list(range(1, 33)),
        test_video=[33, 34, 35, 36, 37, 38, 39, 40],
        label_path=None,                        # (학습/검증에서만 사용)
        frames_subdir="scratch_frames_gray",
        center_crop_size=288,
        resize_to=256,
    ):
        # ── 기본 설정 ─────────────────────────────────────────────
        self.data_dir = data_dir
        self.window_size = int(window_size)
        self.sliding_size = int(sliding_size)
        self.positive_frame_thres = int(positive_frame_thres)
        self.frame_interval = int(frame_interval)
        self.validation = bool(validation)
        self.predict_new = bool(predict_new)
        self.remove_bound = bool(remove_bound)
        self.train_video = train_video
        self.test_video = test_video

        # alias - predict_video → video_list
        self.video_list = predict_video

        # 전처리 설정
        self.center_crop_size = int(center_crop_size)
        self.resize_to = int(resize_to)

        # ── 프레임 루트 결정 ─────────────────────────────────────
        self.frames_subdir = frames_subdir if frames_subdir not in (None, "", ".") else None
        cand1 = os.path.join(self.data_dir, self.frames_subdir) if self.frames_subdir else self.data_dir
        cand2 = self.data_dir
        if os.path.isdir(cand1) and self.frames_subdir:
            self.frame_root = cand1
        elif os.path.isdir(cand2):
            self.frame_root = cand2
        else:
            raise FileNotFoundError(f"❌ 프레임 루트를 찾을 수 없습니다. 확인하세요:\n - {cand1}\n - {cand2}")

        # ── 라벨 TSV 경로 (predict_new=True면 완전히 무시) ───────
        if not self.predict_new:
            if label_path is not None and os.path.isfile(label_path):
                self.label_path = label_path
            else:
                candidates = [
                    os.path.join(self.data_dir, "annotation", "Video_annotation_V1-V40.tsv"),
                    os.path.join(os.path.dirname(self.data_dir), "annotation", "Video_annotation_V1-V40.tsv"),
                    os.path.join(os.path.dirname(self.frame_root), "annotation", "Video_annotation_V1-V40.tsv"),
                ]
                self.label_path = next((p for p in candidates if os.path.isfile(p)), None)
                if self.label_path is None:
                    raise FileNotFoundError("❌ 라벨 TSV를 찾을 수 없습니다. label_path를 명시하거나 annotation 경로를 확인하세요.")
        else:
            self.label_path = None

        # 내부 버퍼
        self.window_list = []   # List[List[str]] : 각 윈도우의 ID 문자열 리스트
        self.label_list = []    # List[int]      : 0/1 라벨 (predict_new=True일 때는 0 placeholder)

        # 인덱스 구성
        self._build_index()

    # =========================
    # Dataset 필수 메서드
    # =========================
    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        assert 0 <= index < self.nSamples, "index range error"

        window = self.window_list[index]  # ["A5_gray_resize_img100", ...]
        imgs = []

        # ID → 실제 파일 경로 -> 읽기
        for ID in window:
            # 자유 형식 영상명 허용
            m_vid = re.search(r'(.+?)_gray_resize', ID)
            m_idx = re.search(r'img(\d+)$', ID)
            if m_vid is None or m_idx is None:
                raise RuntimeError(f"Bad ID format: {ID}")
            video_id = m_vid.group(1)
            img_num = m_idx.group(1)
            frame_file = f"img{img_num}.jpg"
            frame_dir = f"{video_id}_gray_resize"
            path = os.path.join(self.frame_root, frame_dir, frame_file)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Frame not found: {path}")
            img = Image.open(path).convert("L")  # grayscale
            imgs.append(img)

        # 전처리/증강
        if not self.validation and not self.predict_new:
            base_img = imgs[0]
            H0, W0 = base_img.size[1], base_img.size[0]  # PIL: (W,H)
            if random.random() < 0.2:
                random_crop_size = self.resize_to
            else:
                random_crop_size = int(np.random.randint(self.resize_to, self.resize_to + 45))

            if H0 < random_crop_size or W0 < random_crop_size:
                preprocess = transforms.Compose([
                    transforms.Resize(max(self.resize_to, min(H0, W0))),
                    transforms.CenterCrop(min(max(self.center_crop_size, self.resize_to), min(H0, W0))),
                    transforms.Resize(self.resize_to),
                ])
                frames = [TF.to_tensor(preprocess(img)) for img in imgs]
            else:
                i, j, h, w = transforms.RandomCrop.get_params(base_img, output_size=(random_crop_size, random_crop_size))
                vertical = random.random() > 0.5
                horizon = random.random() > 0.5
                frames = []
                for img in imgs:
                    img = TF.crop(img, i, j, h, w)
                    img = transforms.Resize(self.resize_to)(img)
                    if horizon:
                        img = TF.hflip(img)
                    if vertical:
                        img = TF.vflip(img)
                    frames.append(TF.to_tensor(img))
        else:
            preprocess = transforms.Compose([
                transforms.CenterCrop(self.center_crop_size),
                transforms.Resize(self.resize_to),
                transforms.ToTensor()
            ])
            frames = [preprocess(img) for img in imgs]

        result = torch.stack(frames, dim=0)            # [T,1,H,W]

        if self.predict_new:
            return result
        else:
            label = self.label_list[index]
            return result, label

    # =========================
    # 내부 helper
    # =========================
    def _normalize_video_list(self, v):
        """
        단일/리스트/문자열 모두 허용.
        예) 33 -> "V33", "V33" -> "V33", "A5" -> "A5"
        """
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            out = []
            for x in v:
                if isinstance(x, str):
                    out.append(x)             # 문자열은 그대로 사용
                else:
                    out.append(f"V{int(x)}")  # 숫자는 "V{숫자}"
            return out
        else:
            if isinstance(v, str):
                return [v]
            return [f"V{int(v)}"]

    def _list_sorted_frame_ids(self, video_id: str):
        """
        실제 프레임 폴더에서 파일 목록을 읽어 정렬된 ID 리스트를 반환.
        ex) "A5" -> ["A5_gray_resize_img0", "A5_gray_resize_img1", ...]
        """
        frame_dir = os.path.join(self.frame_root, f"{video_id}_gray_resize")
        if not os.path.isdir(frame_dir):
            raise FileNotFoundError(f"Frame folder not found: {frame_dir}")

        files = [f for f in os.listdir(frame_dir) if f.startswith("img") and f.endswith(".jpg")]

        def _idx_from_name(name: str) -> int:
            m = re.search(r"img(\d+)\.jpg", name)
            if not m:
                raise ValueError(f"Bad frame name: {name}")
            return int(m.group(1))

        files_sorted = sorted(files, key=_idx_from_name)

        id_list = []
        for fn in files_sorted:
            idx = _idx_from_name(fn)
            id_list.append(f"{video_id}_gray_resize_img{idx}")
        return id_list

    # ── 부족 길이 패딩 ───────────────────────────────────────────
    def _pad_id_list_for_span(self, id_list, span):
        """
        span(=window_size*frame_interval)보다 프레임이 적으면
        마지막 프레임 ID를 복제해 길이를 맞춘다.
        """
        n = len(id_list)
        if n == 0:
            return id_list
        if n >= span:
            return id_list
        need = span - n
        return id_list + [id_list[-1]] * need

    # ── 윈도우 생성 (길이 무관/마지막 포함) ─────────────────────
    def _make_windows(self, id_list, dedup=True):
        """
        주어진 프레임 ID 리스트로부터 슬라이딩 윈도우를 생성.
        - 항상 마지막 구간 포함
        - 길이가 모자라면 tail 프레임 복제로 패딩
        - dedup=True: 동일 tail 윈도우 제거(학습/검증 권장)
          dedup=False: tail 중복 허용(추론 재현)
        """
        win_list = []
        step = self.sliding_size
        span = self.window_size * self.frame_interval

        if len(id_list) == 0:
            return win_list

        ids = self._pad_id_list_for_span(id_list, span)
        n = len(ids)

        starts = list(range(0, max(1, n - span + 1), step))
        last_start = max(0, n - span)
        if starts[-1] != last_start:
            starts.append(last_start)

        last_ids = None
        for s in starts:
            IDs = ids[s:s + span:self.frame_interval]

            if len(IDs) > self.window_size:
                IDs = IDs[:self.window_size]
            elif len(IDs) < self.window_size:
                IDs = IDs + [IDs[-1]] * (self.window_size - len(IDs))

            if dedup and last_ids is not None and IDs == last_ids:
                continue

            win_list.append(IDs)
            last_ids = IDs

        return win_list

    def _load_labels_from_tsv(self, video_ids):
        """
        TSV를 읽어 각 video_id("A5","V33" 등)에 대한 양성 프레임(set)을 만든다.
        TSV의 Video_number가 숫자일 수도/문자열일 수도 있다고 가정.
        """
        if self.label_path is None or not os.path.isfile(self.label_path):
            raise FileNotFoundError("Label TSV not found or not set.")

        ann = pd.read_table(
            self.label_path,
            names=["Start_frame", "End_frame", "Video_number"],
            header=None,
        )

        def key_of(x):
            # 숫자면 "V{int}", 문자열이면 그대로
            try:
                return f"V{int(x)}"
            except Exception:
                return str(x)

        grouped = ann.groupby("Video_number")
        label_dic = {key_of(name): set(label_lis(group)) for name, group in grouped}

        out = {}
        for vid in video_ids:
            out[vid] = label_dic.get(vid, set())
        return out

    def _build_index(self):
        """
        모드에 따라 window_list, label_list 생성.
        - predict_new=True: TSV 없이 프레임만으로 윈도우 생성, 라벨은 0 placeholder(반환은 텐서만)
        - validation+predict_new=False: 검증/평가(annotated) → TSV 라벨 사용
        - 학습: TSV 라벨 사용
        """
        # ─ 신규 예측 모드 ─────────────────────────────────────────
        if self.predict_new:
            video_ids = self._normalize_video_list(self.video_list)
            if video_ids is None:
                # 지정 안 하면 테스트 비디오 숫자 → "V{숫자}" 로
                video_ids = [f"V{v}" for v in self.test_video]

            window_list = []
            for vid in video_ids:
                id_list = self._list_sorted_frame_ids(vid)
                # 추론에서는 tail 중복 허용 (dedup=False)
                win = self._make_windows(id_list, dedup=False)
                window_list.extend(win)

            self.window_list = window_list
            self.label_list = [0] * len(window_list)
            self.nSamples = len(self.window_list)
            return

        # ─ TSV 기반 모드(학습/검증/평가) ─────────────────────────
        if self.validation:
            valid_ids = self._normalize_video_list(self.video_list)
            if valid_ids is None:
                valid_ids = [f"V{v}" for v in self.test_video]
            target_videos = valid_ids
        else:
            target_videos = [f"V{v}" for v in self.train_video]

        # 라벨 세트 로드
        pos_sets = self._load_labels_from_tsv(target_videos)

        # 프레임 풀
        all_id_dict = {vid: self._list_sorted_frame_ids(vid) for vid in target_videos}

        window_list, label_list = [], []
        span = self.window_size * self.frame_interval

        for vid in target_videos:
            id_list = all_id_dict[vid]

            ids = self._pad_id_list_for_span(id_list, span)
            n2 = len(ids)
            step = self.sliding_size

            starts = list(range(0, max(1, n2 - span + 1), step))
            last_start = max(0, n2 - span)
            if starts[-1] != last_start:
                starts.append(last_start)

            last_ids = None
            for s in starts:
                IDs = ids[s:s + span:self.frame_interval]
                if len(IDs) > self.window_size:
                    IDs = IDs[:self.window_size]
                elif len(IDs) < self.window_size:
                    IDs = IDs + [IDs[-1]] * (self.window_size - len(IDs))

                if IDs == last_ids:
                    continue
                last_ids = IDs

                # 라벨 계산
                labels = []
                for ID in IDs:
                    m = re.search(r'img(\d+)$', ID)
                    fi = int(m.group(1))
                    labels.append(1 if fi in pos_sets.get(vid, set()) else 0)

                ssum = int(sum(labels))
                if ssum == 0:
                    label_list.append(0); window_list.append(IDs)
                elif ssum < self.positive_frame_thres:
                    if not self.remove_bound:
                        label_list.append(0); window_list.append(IDs)
                    else:
                        continue
                else:
                    label_list.append(1); window_list.append(IDs)

        self.window_list = window_list
        self.label_list = label_list
        self.nSamples = len(self.window_list)
