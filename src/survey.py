"""Khảo sát 11 camera (Mục 2.2 - Sản phẩm Tuần 1): ffprobe thông số và ghép lưới ảnh 24 giờ."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def find_ffmpeg_tool(tool_name: str) -> str:
    """Tìm ffmpeg/ffprobe trong PATH hoặc thư mục WinGet Gyan.FFmpeg."""
    found = shutil.which(tool_name)
    if found:
        return found

    winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        matches = sorted(winget_root.rglob(f"{tool_name}.exe"))
        if matches:
            return str(matches[-1])

    raise FileNotFoundError(f"Không tìm thấy '{tool_name}'. Hãy cài ffmpeg trước.")


def probe_video(ffprobe_bin: str, video_path: Path) -> dict[str, Any]:
    """Đọc độ phân giải, codec, fps và thời lượng của 1 file video bằng ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate:format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffprobe failed")

    payload = json.loads(proc.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("Không có video stream")

    st = streams[0]
    fps_raw = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1"
    try:
        fps = round(float(Fraction(fps_raw)), 2) if fps_raw != "0/0" else 0.0
    except ZeroDivisionError:
        fps = 0.0

    duration = float((payload.get("format") or {}).get("duration") or 0.0)
    return {
        "codec": st.get("codec_name", "unknown"),
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "fps": fps,
        "duration_s": round(duration, 1),
    }


def extract_frame_at(ffmpeg_bin: str, video_path: Path, sec: float = 120.0) -> np.ndarray | None:
    """Trích 1 khung hình tại giây `sec` bằng ffmpeg; trả None nếu file hỏng."""
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        str(sec),
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=25)
    if proc.returncode != 0 or not proc.stdout:
        return None
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def is_grayscale_frame(frame_bgr: np.ndarray, sat_thresh: float = 12.0) -> tuple[bool, float]:
    """Kiểm tra khung hình hồng ngoại đen trắng ban đêm theo độ bão hòa trung bình."""
    hsv = cv2.cvtColor(cv2.resize(frame_bgr, (160, 120)), cv2.COLOR_BGR2HSV)
    mean_sat = float(hsv[..., 1].mean())
    return mean_sat < sat_thresh, round(mean_sat, 2)


def _utc_hour_to_vn(hour_utc: int) -> int:
    return (hour_utc + 7) % 24


def build_camera_grid(
    tiles: list[tuple[str, np.ndarray | None]],
    out_path: Path,
    tile_w: int = 320,
    tile_h: int = 240,
    cols: int = 6,
) -> None:
    """Ghép tối đa 24 khung hình theo giờ thành 1 ảnh lưới để khảo sát nhanh bằng mắt."""
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 30, dtype=np.uint8)

    for idx, (label, img) in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile_h, c * tile_w
        if img is None:
            tile = np.full((tile_h, tile_w, 3), 45, dtype=np.uint8)
            cv2.putText(tile, "CORRUPT", (tile_w // 4, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            tile = cv2.resize(img, (tile_w, tile_h))

        cv2.rectangle(tile, (0, 0), (tile_w, 26), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def run_survey(
    videos_root: Path,
    out_dir: Path,
    sat_thresh: float = 12.0,
    sample_sec: float = 120.0,
) -> tuple[Path, Path]:
    """Quét toàn bộ video trong videos_root, xuất CSV thống kê & ảnh lưới 24h mỗi camera."""
    ffprobe_bin = find_ffmpeg_tool("ffprobe")
    ffmpeg_bin = find_ffmpeg_tool("ffmpeg")

    out_dir.mkdir(parents=True, exist_ok=True)
    grids_dir = out_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    detail_rows: list[dict[str, Any]] = []
    cam_summary_rows: list[dict[str, Any]] = []

    cam_dirs = sorted(p for p in videos_root.iterdir() if p.is_dir())
    for cam_dir in cam_dirs:
        cam = cam_dir.name
        videos = sorted(p for p in cam_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        tiles: list[tuple[str, np.ndarray | None]] = []

        codecs: set[str] = set()
        resolutions: set[str] = set()
        fps_values: set[float] = set()
        bw_hours_vn: list[str] = []
        color_hours_vn: list[str] = []
        corrupt_count = 0

        for vp in videos:
            hour_utc = int(vp.stem[:2]) if vp.stem[:2].isdigit() else -1
            hour_vn = _utc_hour_to_vn(hour_utc) if hour_utc >= 0 else -1
            vn_label = f"{hour_vn:02d}hVN" if hour_vn >= 0 else vp.stem

            try:
                info = probe_video(ffprobe_bin, vp)
                frame = extract_frame_at(ffmpeg_bin, vp, sec=sample_sec)
                if frame is None:
                    raise RuntimeError("Không giải mã được khung hình")
            except Exception as exc:
                corrupt_count += 1
                detail_rows.append(
                    {
                        "camera": cam,
                        "file": vp.name,
                        "hour_utc": hour_utc,
                        "hour_vn": hour_vn,
                        "status": f"ERROR: {exc}",
                        "codec": "",
                        "resolution": "",
                        "fps": 0.0,
                        "duration_s": 0.0,
                        "is_bw": None,
                        "mean_sat": None,
                    }
                )
                tiles.append((f"{vn_label} ERR", None))
                continue

            is_bw, mean_sat = is_grayscale_frame(frame, sat_thresh=sat_thresh)
            res_str = f"{info['width']}x{info['height']}"
            codecs.add(info["codec"])
            resolutions.add(res_str)
            fps_values.add(info["fps"])
            (bw_hours_vn if is_bw else color_hours_vn).append(f"{hour_vn:02d}")

            mode_tag = "BW" if is_bw else "CLR"
            tiles.append((f"{vn_label} (UTC{hour_utc:02d}) [{mode_tag}]", frame))
            detail_rows.append(
                {
                    "camera": cam,
                    "file": vp.name,
                    "hour_utc": hour_utc,
                    "hour_vn": hour_vn,
                    "status": "OK",
                    "codec": info["codec"],
                    "resolution": res_str,
                    "fps": info["fps"],
                    "duration_s": info["duration_s"],
                    "is_bw": is_bw,
                    "mean_sat": mean_sat,
                }
            )

        build_camera_grid(tiles, grids_dir / f"{cam}_24h.jpg")
        cam_summary_rows.append(
            {
                "camera": cam,
                "videos_checked": len(videos),
                "corrupt_videos": corrupt_count,
                "resolutions": ", ".join(sorted(resolutions)),
                "codecs": ", ".join(sorted(codecs)),
                "fps_list": ", ".join(str(x) for x in sorted(fps_values)),
                "color_hours_vn": ",".join(sorted(set(color_hours_vn))),
                "bw_hours_vn": ",".join(sorted(set(bw_hours_vn))),
            }
        )

    summary_csv = out_dir / "camera_specs.csv"
    details_csv = out_dir / "video_details.csv"
    pd.DataFrame(cam_summary_rows).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(detail_rows).to_csv(details_csv, index=False, encoding="utf-8-sig")
    return summary_csv, details_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Khảo sát video 11 camera (Mục 2.2)")
    parser.add_argument("--videos-root", type=Path, default=Path("data/videos/20261116"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/survey"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    args = parser.parse_args()

    sat_thresh = 12.0
    if args.config.exists():
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        sat_thresh = float((cfg.get("crop") or {}).get("bw_saturation_thresh", 12.0))

    summary_csv, details_csv = run_survey(args.videos_root, args.out_dir, sat_thresh=sat_thresh)
    print(f"[OK] Đã xuất bảng khảo sát 11 camera: {summary_csv}")
    print(f"[OK] Chi tiết từng file: {details_csv}")
    print(f"[OK] Ảnh lưới 24h tại: {args.out_dir / 'grids'}")


if __name__ == "__main__":
    main()
