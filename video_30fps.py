import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Tuple
from tqdm import tqdm


def _hhmmss_to_seconds(s: str) -> float:
    """'HH:MM:SS(.ms)' → seconds(float)"""
    s = s.strip()
    if s.count(":") == 0:  # "SS" 형태
        return float(s)
    parts = s.split(":")
    parts = [float(p) for p in parts]
    if len(parts) == 2:  # MM:SS
        mm, ss = parts
        return mm * 60 + ss
    elif len(parts) == 3:  # HH:MM:SS
        hh, mm, ss = parts
        return hh * 3600 + mm * 60 + ss
    else:
        raise ValueError(f"시간 형식 오류: {s}")


def _probe_duration_seconds(path: str) -> float:
    """ffprobe로 전체 길이(초)를 얻음"""
    cmd = f'ffprobe -v error -show_entries format=duration -of default=nk=1:nw=1 "{path}"'
    out = subprocess.check_output(cmd, shell=True, text=True).strip()
    return float(out)


def _parse_timerange(timerange: str) -> Tuple[str, str, float]:
    """'HH:MM:SS-HH:MM:SS' → (start, end, duration_sec)"""
    timerange = timerange.strip()
    if "-" not in timerange:
        raise ValueError("timerange는 'HH:MM:SS-HH:MM:SS' 형식이어야 합니다.")
    start, end = [x.strip() for x in timerange.split("-", 1)]
    dur = _hhmmss_to_seconds(end) - _hhmmss_to_seconds(start)
    if dur <= 0:
        raise ValueError("timerange의 종료 시각이 시작 시각보다 커야 합니다.")
    return start, end, dur


def _run_ffmpeg_with_progress(cmd: str, total_seconds: float):
    """
    ffmpeg stderr에서 'time=HH:MM:SS.xx'를 파싱해 tqdm 진행률로 보여줌.
    """
    # stderr를 라인단위로 읽기 위해 Popen 사용
    proc = subprocess.Popen(
        shlex.split(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )

    time_re = re.compile(r"time=(\d+):(\d+):(\d+\.\d+)")
    pbar = tqdm(total=total_seconds, unit="s", desc="ffmpeg", dynamic_ncols=True)

    try:
        for line in proc.stdout:
            m = time_re.search(line)
            if m:
                hh = int(m.group(1)); mm = int(m.group(2)); ss = float(m.group(3))
                cur = hh * 3600 + mm * 60 + ss
                # tqdm는 누적 업데이트 방식 → 현재 값을 반영하도록 재설정
                pbar.n = min(cur, total_seconds)
                pbar.refresh()
        proc.wait()
    finally:
        pbar.n = pbar.total
        pbar.refresh()
        pbar.close()

    if proc.returncode != 0:
        raise RuntimeError("ffmpeg 변환 실패. 콘솔 로그를 확인하세요.")


def change_fps_to_30(
    input_path: str,
    output_path: str,
    *,
    mode: str = "visual_lossless",   # "lossless" | "visual_lossless"
    preset: str = "slow",            # "veryslow" | "slow" | "medium" ...
    trim: bool = True,              # True면 timerange만 자르고 변환
    timerange: str = "00:03:40-00:04:40"
):
    """
    30fps로 변환 + (옵션) 구간 자르기.
    - mode="lossless"        : H.264 무손실(파일 큼, mkv 권장)
    - mode="visual_lossless" : 시각적 무손실(CRF 18, mp4 권장)
    주의) FPS 변경은 구조적으로 재인코딩이 필요합니다. (설정으로 화질 손실을 사실상 없앨 수 있음)
    """
    input_path = str(Path(input_path))
    output_path = str(Path(output_path))

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"입력 영상 없음: {input_path}")

    # 모드별 비디오 옵션
    if mode == "lossless":
        vopts = f"-c:v libx264 -crf 0 -preset {preset}"
    elif mode == "visual_lossless":
        vopts = f"-c:v libx264 -crf 18 -preset {preset} -pix_fmt yuv420p"
    else:
        raise ValueError("mode는 'lossless' 또는 'visual_lossless' 중 하나여야 합니다.")

    # 진행률 총 길이 계산
    if trim:
        start, end, dur_sec = _parse_timerange(timerange)
        total_seconds = dur_sec
        trim_part = f"-ss {start} -to {end} "
    else:
        total_seconds = _probe_duration_seconds(input_path)
        trim_part = ""

    # 정확한 컷을 위해 -ss/-to를 -i 뒤에 배치 (우리는 어차피 재인코딩을 수행함)
    cmd = (
        f'ffmpeg -y -i "{input_path}" {trim_part}'
        f'-vf fps=30 {vopts} -c:a copy "{output_path}"'
    )
    print("[cmd]", cmd)
    _run_ffmpeg_with_progress(cmd, total_seconds)
    print(f"\n✅ 완료: {output_path}")


if __name__ == "__main__":
    # === 사용 예시 1) 전구간 30fps 변환(시각적 무손실, mp4) ===
    change_fps_to_30(
        input_path=r"C:\Users\user\Scratch-AID\videos\training_test_videos\V1.mp4",
        output_path=r"C:\Users\user\Scratch-AID\videos\test_HG_condition\V1.mp4",
        mode="visual_lossless",
        preset="slow",
        trim=True,  # ← OFF: 전 구간
    )

    # === 사용 예시 2) 구간 자르면서 30fps 변환(무손실 모드) ===
    # change_fps_to_30(
    #     input_path=r"C:\Users\user\Scratch-AID\videos\test_HG_condition\A2_ALL.mp4",
    #     output_path=r"C:\Users\user\Scratch-AID\videos\test_HG_condition\A2_ALL_30fps_cut.mkv",
    #     mode="lossless",        # 완전 무손실(용량 큼, mkv 권장)
    #     preset="veryslow",
    #     trim=True,              # ← ON
    #     timerange="00:00:00-00:20:00",
    # )
