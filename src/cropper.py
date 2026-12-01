"""Cắt ảnh crop người từ video (Mục 3): ffmpeg keyframe -> lọc đen trắng -> YOLO -> chọn rải đều."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

# Giới hạn luồng CPU trước khi import torch/cv2 để tránh quá tải máy cá nhân (Mục 12).
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crop_utils import crop_person
from src.survey import find_ffmpeg_tool, is_grayscale_frame, probe_video

torch.set_num_threads(2)
cv2.setNumThreads(2)

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def load_config(config_path: Path = Path("config/project_config.yaml")) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_keyframe_timestamps(ffprobe_bin: str, video_path: Path) -> list[float]:
    """Lấy danh sách thời điểm (giây) của từng keyframe bằng ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-skip_frame",
        "nokey",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=pts_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "ffprobe keyframe failed")

    timestamps: list[float] = []
    for line in proc.stdout.splitlines():
        val = line.strip().rstrip(",")
        if val:
            try:
                timestamps.append(float(val))
            except ValueError:
                continue
    return timestamps


def iter_sampled_keyframes(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    video_path: Path,
    min_interval_sec: float = 6.0,
) -> tuple[int, int, list[tuple[float, np.ndarray]]]:
    """Giải mã chỉ keyframe bằng ffmpeg và giữ 1 khung mỗi min_interval_sec giây."""
    info = probe_video(ffprobe_bin, video_path)
    width, height = info["width"], info["height"]
    if width <= 0 or height <= 0:
        raise RuntimeError("Kích thước video không hợp lệ")

    pts_list = get_keyframe_timestamps(ffprobe_bin, video_path)
    if not pts_list:
        raise RuntimeError("Không tìm thấy keyframe nào")

    frame_bytes = width * height * 3
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-threads",
        "2",
        "-skip_frame",
        "nokey",
        "-i",
        str(video_path),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sampled: list[tuple[float, np.ndarray]] = []
    last_kept_t = -1e9
    idx = 0
    err_msg = ""

    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            t_sec = pts_list[idx] if idx < len(pts_list) else float(idx * 2.0)
            idx += 1
            if t_sec - last_kept_t < min_interval_sec:
                continue
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            sampled.append((t_sec, frame))
            last_kept_t = t_sec
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            err_msg = proc.stderr.read().decode(errors="ignore").strip()
            proc.stderr.close()
        rc = proc.wait(timeout=15)

    if idx == 0 and rc != 0:
        raise RuntimeError(err_msg or f"ffmpeg exit code {rc}")

    return width, height, sampled


def _load_done_videos(frames_log_path: Path) -> set[str]:
    """Đọc các video đã xử lý xong từ log JSONL để chạy tiếp nếu bị ngắt."""
    done: set[str] = set()
    if not frames_log_path.exists():
        return done
    with open(frames_log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("event") == "video_done":
                    done.add(f"{rec['camera']}/{rec['file']}")
            except json.JSONDecodeError:
                continue
    return done


def run_extract(
    videos_root: Path,
    crops_out_root: Path,
    config: dict[str, Any],
    interval_sec: float = 6.0,
    batch_size: int = 16,
    device: str | int = 0,
) -> Path:
    """Chạy cắt ảnh crop từ toàn bộ video trong videos_root, lưu ảnh và log JSONL/CSV."""
    crop_cfg = config["crop"]
    weights_path = Path(crop_cfg["detector_weights"])
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    # Nếu chưa có file trong weights/yolo/ thì để Ultralytics tải vào weights/yolo/.
    model_source = str(weights_path) if weights_path.exists() else weights_path.name
    model = YOLO(model_source)
    if not weights_path.exists() and Path(weights_path.name).exists():
        shutil.move(weights_path.name, weights_path)

    ffmpeg_bin = find_ffmpeg_tool("ffmpeg")
    ffprobe_bin = find_ffmpeg_tool("ffprobe")

    all_crops_dir = crops_out_root / "all"
    all_crops_dir.mkdir(parents=True, exist_ok=True)
    frames_log_path = crops_out_root / "frames_log.jsonl"
    crops_log_path = crops_out_root / "crops_rows.jsonl"
    manifest_csv_path = crops_out_root / "crops_manifest.csv"

    done_videos = _load_done_videos(frames_log_path)
    video_items: list[tuple[str, Path]] = []
    for cam_dir in sorted(p for p in videos_root.iterdir() if p.is_dir()):
        for vp in sorted(p for p in cam_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS):
            key = f"{cam_dir.name}/{vp.name}"
            if key not in done_videos:
                video_items.append((cam_dir.name, vp))

    if not video_items:
        print("Tất cả video đã được xử lý trước đó.")
        if crops_log_path.exists() and not manifest_csv_path.exists():
            rows = [json.loads(ln) for ln in crops_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            pd.DataFrame(rows).to_csv(manifest_csv_path, index=False, encoding="utf-8-sig")
        return manifest_csv_path

    min_h = float(crop_cfg["min_person_height_px"])
    exp_x = float(crop_cfg["expand_x_ratio"])
    exp_y = float(crop_cfg["expand_y_ratio"])
    sat_thresh = float(crop_cfg["bw_saturation_thresh"])
    yolo_conf = float(crop_cfg["yolo_conf"])
    yolo_imgsz = int(crop_cfg["yolo_imgsz"])
    person_cls = int(crop_cfg["person_class_id"])

    new_crops = 0
    corrupt_videos = 0

    with (
        open(frames_log_path, "a", encoding="utf-8") as log_f,
        open(crops_log_path, "a", encoding="utf-8") as crops_f,
    ):
        for cam, vp in tqdm(video_items, desc="Cắt crop từ video", unit="video"):
            try:
                _, _, keyframes = iter_sampled_keyframes(
                    ffmpeg_bin, ffprobe_bin, vp, min_interval_sec=interval_sec
                )
            except Exception as exc:
                corrupt_videos += 1
                log_f.write(
                    json.dumps(
                        {"event": "video_error", "camera": cam, "file": vp.name, "error": str(exc)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                log_f.flush()
                continue

            color_frames: list[tuple[float, np.ndarray]] = []
            for t_sec, frame in keyframes:
                is_bw, _ = is_grayscale_frame(frame, sat_thresh=sat_thresh)
                if not is_bw:
                    color_frames.append((t_sec, frame))

            cam_crop_dir = all_crops_dir / cam
            cam_crop_dir.mkdir(parents=True, exist_ok=True)
            video_crop_rows: list[dict[str, Any]] = []

            for start in range(0, len(color_frames), batch_size):
                chunk = color_frames[start : start + batch_size]
                imgs = [f for _, f in chunk]
                results = model.predict(
                    imgs,
                    classes=[person_cls],
                    conf=yolo_conf,
                    imgsz=yolo_imgsz,
                    device=device,
                    verbose=False,
                )

                for (t_sec, frame), res in zip(chunk, results):
                    boxes_data = res.boxes.data.tolist() if res.boxes is not None else []
                    kept_boxes: list[dict[str, Any]] = []
                    crop_idx = 0

                    for x1, y1, x2, y2, conf, _ in boxes_data:
                        if (y2 - y1) < min_h:
                            continue

                        crop_img, exp_box = crop_person(
                            frame,
                            (x1, y1, x2, y2),
                            expand_x=exp_x,
                            expand_y=exp_y,
                        )
                        if crop_img.size == 0:
                            continue

                        crop_name = f"{vp.stem}_{t_sec:06.1f}_{crop_idx}.jpg"
                        crop_path = cam_crop_dir / crop_name
                        cv2.imwrite(str(crop_path), crop_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        rel_path = f"all/{cam}/{crop_name}"

                        video_crop_rows.append(
                            {
                                "rel_path": rel_path,
                                "camera": cam,
                                "file": vp.name,
                                "sec": round(t_sec, 2),
                                "crop_idx": crop_idx,
                                "conf": round(float(conf), 4),
                                "orig_w": round(x2 - x1, 1),
                                "orig_h": round(y2 - y1, 1),
                                "exp_x1": exp_box[0],
                                "exp_y1": exp_box[1],
                                "exp_x2": exp_box[2],
                                "exp_y2": exp_box[3],
                            }
                        )
                        kept_boxes.append(
                            {
                                "crop_idx": crop_idx,
                                "conf": round(float(conf), 4),
                                "raw_box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                "exp_box": list(exp_box),
                            }
                        )
                        crop_idx += 1
                        new_crops += 1

                    log_f.write(
                        json.dumps(
                            {
                                "event": "frame",
                                "camera": cam,
                                "file": vp.name,
                                "sec": round(t_sec, 2),
                                "boxes": kept_boxes,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            for row in video_crop_rows:
                crops_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            crops_f.flush()
            log_f.write(
                json.dumps(
                    {"event": "video_done", "camera": cam, "file": vp.name},
                    ensure_ascii=False,
                )
                + "\n"
            )
            log_f.flush()

    all_rows = [
        json.loads(ln)
        for ln in crops_log_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tmp_csv = manifest_csv_path.with_suffix(".csv.part")
    pd.DataFrame(all_rows).to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    tmp_csv.replace(manifest_csv_path)

    print(
        f"[XONG CẮT CROP] Tạo mới {new_crops} ảnh crop (tổng {len(all_rows)} ảnh) | "
        f"Video lỗi bỏ qua: {corrupt_videos}"
    )
    print(f"Manifest: {manifest_csv_path}")
    return manifest_csv_path


def run_sample(
    crops_root: Path,
    per_camera: int = 130,
    seed_dir_name: str = "round1_selected",
) -> Path:
    """Chọn rải đều theo thời gian khoảng 100-150 ảnh/camera (Mục 3.4) để gắn nhãn lượt đầu."""
    manifest_path = crops_root / "crops_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Chưa có file {manifest_path}. Hãy chạy lệnh 'extract' trước.")

    df = pd.read_csv(manifest_path)
    if df.empty:
        raise ValueError("Manifest trống, không có ảnh crop nào để chọn.")

    selected_dir = crops_root / seed_dir_name
    if selected_dir.exists():
        shutil.rmtree(selected_dir)
    selected_dir.mkdir(parents=True, exist_ok=True)

    selected_rows: list[dict[str, Any]] = []
    print(f"\n=== CHỌN RẢI ĐỀU TỐI ĐA {per_camera} ẢNH/CAMERA -> {selected_dir} ===")
    for cam, group in df.groupby("camera", sort=True):
        group_sorted = group.sort_values(["file", "sec", "crop_idx"]).reset_index(drop=True)
        total = len(group_sorted)
        if total <= per_camera:
            picked = group_sorted
        else:
            indices = np.linspace(0, total - 1, num=per_camera, dtype=int)
            # Đảm bảo không trùng chỉ số nếu làm tròn
            indices = np.unique(indices)
            picked = group_sorted.iloc[indices]

        cam_dest = selected_dir / str(cam)
        cam_dest.mkdir(parents=True, exist_ok=True)
        for row in picked.to_dict("records"):
            src_img = crops_root / row["rel_path"]
            dst_img = cam_dest / Path(row["rel_path"]).name
            if src_img.exists():
                shutil.copy2(src_img, dst_img)
                row["selected_rel_path"] = f"{seed_dir_name}/{cam}/{dst_img.name}"
                selected_rows.append(row)

        print(f"  - {cam:<16}: có {total:>4} crop -> chọn {len(picked):>3} ảnh")

    out_csv = crops_root / f"{seed_dir_name}.csv"
    pd.DataFrame(selected_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Tổng số ảnh chọn cho lượt gán nhãn đầu: {len(selected_rows)} ảnh ({out_csv})")
    return out_csv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cắt ảnh crop người (Mục 3)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Cắt ảnh crop người từ video ngày 20261116")
    p_ext.add_argument("--videos-root", type=Path, default=Path("data/videos/20261116"))
    p_ext.add_argument("--crops-root", type=Path, default=Path("data/crops"))
    p_ext.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    p_ext.add_argument("--interval", type=float, default=6.0, help="Khoảng cách tối thiểu giữa 2 khung (giây)")
    p_ext.add_argument("--batch-size", type=int, default=16)

    p_smp = sub.add_parser("sample", help="Chọn rải đều 100-150 ảnh/camera để gắn nhãn")
    p_smp.add_argument("--crops-root", type=Path, default=Path("data/crops"))
    p_smp.add_argument("--per-cam", type=int, default=130)
    p_smp.add_argument("--out-name", type=str, default="round1_selected")

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "extract":
        cfg = load_config(args.config)
        device: str | int = 0 if torch.cuda.is_available() else "cpu"
        run_extract(
            videos_root=args.videos_root,
            crops_out_root=args.crops_root,
            config=cfg,
            interval_sec=args.interval,
            batch_size=args.batch_size,
            device=device,
        )
    elif args.command == "sample":
        run_sample(
            crops_root=args.crops_root,
            per_camera=args.per_cam,
            seed_dir_name=args.out_name,
        )


if __name__ == "__main__":
    main()
