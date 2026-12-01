"""Pipeline offline hoàn chỉnh (Mục 10): Video -> YOLO + ByteTrack -> Crop & ONNX -> Luật 3 giây -> Video/CSV/Snapshot."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crop_utils import crop_person
from src.dataset import ITEMS, preprocess_crop_tensor
from src.survey import find_ffmpeg_tool, is_grayscale_frame, probe_video
from src.violation_rules import TrackObservation, ViolationEvent, evaluate_track_streaks

torch.set_num_threads(2)
cv2.setNumThreads(2)

ITEM_SHORT_NAMES = {
    "cap": "mu",
    "shirt": "ao",
    "pants": "quan",
    "gloves": "gang",
}

CSV_FIELDS = [
    "camera",
    "file",
    "track_id",
    "item",
    "value",
    "start_time",
    "end_time",
    "duration_s",
    "snapshot",
]


def load_config(path: Path = Path("config/project_config.yaml")) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def format_vn_timestamp(file_name: str, sec: float) -> str:
    """Đổi tên file HHMMSS (UTC) + số giây sang giờ Việt Nam (UTC+7) theo Mục 10 & 12."""
    stem = Path(file_name).stem
    if len(stem) == 6 and stem.isdigit():
        try:
            utc_dt = datetime.strptime(stem, "%H%M%S")
            vn_dt = utc_dt + timedelta(hours=7, seconds=sec)
            return f"{vn_dt.strftime('%H:%M:%S')}.{int((sec % 1) * 10)} (+{sec:.1f}s)"
        except ValueError:
            pass
    return f"+{sec:.1f}s"


def create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    providers = ort.get_available_providers()
    preferred = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
    return ort.InferenceSession(str(onnx_path), providers=preferred or ["CPUExecutionProvider"])


def predict_crops_onnx(
    session: ort.InferenceSession,
    crops_bgr: list[np.ndarray],
    classes_cfg: dict[str, list[str]],
    target_h: int,
    target_w: int,
    pad_value: int,
) -> list[dict[str, str]]:
    """Chạy batch ảnh crop qua uniform.onnx (RGB 0..255 NCHW) và giải mã sang tên lớp."""
    if not crops_bgr:
        return []
    batch = np.stack(
        [preprocess_crop_tensor(c, target_h=target_h, target_w=target_w, pad_value=pad_value) for c in crops_bgr],
        axis=0,
    )
    outs = session.run(list(ITEMS), {"input": batch})
    results: list[dict[str, str]] = []
    for i in range(len(crops_bgr)):
        pred: dict[str, str] = {}
        for head_idx, item in enumerate(ITEMS):
            cls_idx = int(np.argmax(outs[head_idx][i]))
            pred[item] = classes_cfg[item][cls_idx]
        results.append(pred)
    return results


def _render_annotated_video(
    video_path: Path,
    out_video_path: Path,
    fps: float,
    width: int,
    height: int,
    stride: int,
    frame_boxes: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    active_violations: dict[tuple[int, int], set[str]],
    ffmpeg_bin: str | None = None,
    max_sec: float = 0.0,
) -> None:
    """Xuất video H.264 (yuv420p, không âm thanh) đánh dấu khung xanh/đỏ xem được cả trong IDE & trình duyệt."""
    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_video_path.with_suffix(".raw.mp4")
    h264_tmp = out_video_path.with_suffix(".part.mp4")
    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    max_frames = int(round(max_sec * fps)) if max_sec > 0 else 0
    try:
        frame_idx = 0
        while max_frames <= 0 or frame_idx <= max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            sampled_idx = (frame_idx // stride) * stride
            for tid, (x1, y1, x2, y2) in frame_boxes.get(sampled_idx, []):
                bad_items = sorted(active_violations.get((tid, sampled_idx), set()))
                if bad_items:
                    color = (0, 0, 235)
                    names = ", ".join(ITEM_SHORT_NAMES.get(it, it) for it in bad_items)
                    label = f"#{tid} thieu: {names}"
                else:
                    color = (0, 195, 0)
                    label = f"#{tid} dat"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                y_txt = max(18, y1 - 6)
                cv2.putText(frame, label, (x1, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_tmp),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(h264_tmp),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and h264_tmp.exists():
            raw_tmp.unlink(missing_ok=True)
            os.replace(h264_tmp, out_video_path)
            return
        h264_tmp.unlink(missing_ok=True)

    os.replace(raw_tmp, out_video_path)


def process_video(
    video_path: Path,
    camera_id: str,
    yolo_model: YOLO,
    ort_session: ort.InferenceSession,
    cfg: dict[str, Any],
    out_dir: Path,
    ffprobe_bin: str,
    ffmpeg_bin: str | None = None,
    save_video: bool = True,
    max_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Xử lý 1 video và trả về danh sách dòng CSV sự kiện vi phạm."""
    meta = probe_video(ffprobe_bin, video_path)
    fps = float(meta.get("fps") or 0.0)
    width = int(meta.get("width") or 0)
    height = int(meta.get("height") or 0)
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Video hỏng hoặc không đọc được metadata: {video_path}")

    crop_cfg = cfg["crop"]
    cls_cfg = cfg["classifier"]
    rule_cfg = cfg["violation_rule"]
    classes_cfg = {item: cfg["labels"][item]["classes"] for item in ITEMS}
    violations_cfg = {item: set(cfg["labels"][item]["violations"]) for item in ITEMS}

    stride = max(1, int(rule_cfg.get("track_stride_frames", 3)))
    min_h = float(crop_cfg.get("min_person_height_px", 80))
    ex = float(crop_cfg.get("expand_x_ratio", 0.08))
    ey = float(crop_cfg.get("expand_y_ratio", 0.05))
    bw_thresh = float(crop_cfg.get("bw_saturation_thresh", 5.0))
    target_h = int(cls_cfg["input_height"])
    target_w = int(cls_cfg["input_width"])
    pad_val = int(cls_cfg["pad_value"])
    min_dur = float(rule_cfg.get("min_duration_sec", 3.0))
    ignore_na = bool(rule_cfg.get("ignore_na_in_streak", True))

    tracks: dict[int, list[TrackObservation]] = {}
    frame_boxes: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}

    stream = yolo_model.track(
        source=str(video_path),
        classes=[int(crop_cfg.get("person_class_id", 0))],
        conf=float(crop_cfg.get("yolo_conf", 0.35)),
        imgsz=int(crop_cfg.get("yolo_imgsz", 640)),
        tracker="bytetrack.yaml",
        persist=True,
        stream=True,
        vid_stride=stride,
        verbose=False,
    )

    for step_idx, res in enumerate(stream):
        frame_idx = step_idx * stride
        sec = frame_idx / fps
        if max_sec > 0 and sec > max_sec:
            break

        frame_bgr = res.orig_img
        if res.boxes is None or len(res.boxes) == 0 or res.boxes.id is None:
            continue

        is_bw, _ = is_grayscale_frame(frame_bgr, sat_thresh=bw_thresh)
        xyxy_list = res.boxes.xyxy.cpu().tolist()
        ids_list = res.boxes.id.int().cpu().tolist()

        valid_entries: list[tuple[int, tuple[int, int, int, int], np.ndarray]] = []
        for box, tid in zip(xyxy_list, ids_list):
            x1, y1, x2, y2 = box
            if (y2 - y1) < min_h:
                continue
            crop_bgr, clipped_box = crop_person(frame_bgr, box, expand_x=ex, expand_y=ey)
            if crop_bgr.size == 0:
                continue
            frame_boxes.setdefault(frame_idx, []).append((tid, clipped_box))
            valid_entries.append((tid, clipped_box, crop_bgr))

        if not valid_entries:
            continue

        if is_bw:
            preds_list = [{item: "na" for item in ITEMS} for _ in valid_entries]
        else:
            preds_list = predict_crops_onnx(
                ort_session,
                [entry[2] for entry in valid_entries],
                classes_cfg=classes_cfg,
                target_h=target_h,
                target_w=target_w,
                pad_value=pad_val,
            )

        for (tid, clipped_box, crop_bgr), pred in zip(valid_entries, preds_list):
            area = float((clipped_box[2] - clipped_box[0]) * (clipped_box[3] - clipped_box[1]))
            tracks.setdefault(tid, []).append(
                TrackObservation(
                    frame_idx=frame_idx,
                    sec=sec,
                    box=clipped_box,
                    area=area,
                    preds=pred,
                    crop_bgr=crop_bgr,
                )
            )

    all_events: list[ViolationEvent] = []
    active_violations: dict[tuple[int, int], set[str]] = {}
    for tid, obs_list in tracks.items():
        events, frame_map = evaluate_track_streaks(
            tid,
            obs_list,
            violations_cfg=violations_cfg,
            min_duration_sec=min_dur,
            ignore_na=ignore_na,
        )
        all_events.extend(events)
        for f_idx, bad_items in frame_map.items():
            active_violations.setdefault((tid, f_idx), set()).update(bad_items)

    snapshots_dir = out_dir / "snapshots" / camera_id
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict[str, Any]] = []
    stem = video_path.stem

    for ev in sorted(all_events, key=lambda e: (e.start_sec, e.track_id, e.item)):
        snap_name = f"{stem}_track{ev.track_id}_{ev.item}_{ev.value}_{ev.start_sec:.1f}s.jpg"
        snap_path = snapshots_dir / snap_name
        cv2.imwrite(str(snap_path), ev.best_obs.crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        csv_rows.append(
            {
                "camera": camera_id,
                "file": video_path.name,
                "track_id": ev.track_id,
                "item": ev.item,
                "value": ev.value,
                "start_time": format_vn_timestamp(video_path.name, ev.start_sec),
                "end_time": format_vn_timestamp(video_path.name, ev.end_sec),
                "duration_s": ev.duration_s,
                "snapshot": str(snap_path.relative_to(out_dir)).replace("\\", "/"),
            }
        )

    tracks.clear()

    if save_video:
        out_video = out_dir / "videos" / camera_id / f"{stem}_annotated.mp4"
        _render_annotated_video(
            video_path,
            out_video,
            fps,
            width,
            height,
            stride,
            frame_boxes,
            active_violations,
            ffmpeg_bin=ffmpeg_bin,
            max_sec=max_sec,
        )

    return csv_rows


def write_csv_atomic(rows: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_suffix(".part.csv")
    with open(tmp_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_csv, out_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline offline kiểm tra đồng phục bếp theo luật 3 giây.")
    parser.add_argument("--video", type=Path, required=True, help="Đường dẫn tới 1 file video .mp4 hoặc 1 thư mục video.")
    parser.add_argument("--camera", type=str, default="", help="Tên camera (mặc định suy từ thư mục cha của video).")
    parser.add_argument("--onnx", type=Path, default=Path("results/train/baseline_267_vlm_dryrun/uniform.onnx"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/pipeline"))
    parser.add_argument("--no-video", action="store_true", help="Không xuất video annotate, chỉ xuất CSV + snapshot.")
    parser.add_argument("--max-sec", type=float, default=0.0, help="Giới hạn số giây đầu (0 = chạy hết video).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ffprobe_bin = find_ffmpeg_tool("ffprobe")
    ffmpeg_bin = find_ffmpeg_tool("ffmpeg")
    yolo_model = YOLO(cfg["crop"]["detector_weights"])
    ort_session = create_ort_session(args.onnx)

    video_targets: list[tuple[str, Path]] = []
    if args.video.is_file():
        cam = args.camera or args.video.parent.name
        video_targets.append((cam, args.video))
    elif args.video.is_dir():
        for vp in sorted(args.video.rglob("*.mp4")):
            cam = args.camera or vp.parent.name
            video_targets.append((cam, vp))
    else:
        raise FileNotFoundError(f"Không tìm thấy video: {args.video}")

    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for cam, vp in video_targets:
        try:
            rows = process_video(
                vp,
                camera_id=cam,
                yolo_model=yolo_model,
                ort_session=ort_session,
                cfg=cfg,
                out_dir=args.out_dir,
                ffprobe_bin=ffprobe_bin,
                ffmpeg_bin=ffmpeg_bin,
                save_video=not args.no_video,
                max_sec=args.max_sec,
            )
            all_rows.extend(rows)
            print(f"[OK] {cam}/{vp.name}: {len(rows)} sự kiện vi phạm >= {cfg['violation_rule']['min_duration_sec']}s")
        except Exception as exc:
            msg = f"{cam}/{vp.name}: {exc}"
            errors.append(msg)
            print(f"[LỖI] {msg}")

    out_csv = args.out_dir / "violations.csv"
    write_csv_atomic(all_rows, out_csv)
    print(f"\nTổng sự kiện: {len(all_rows)} -> {out_csv} | Lỗi video: {len(errors)}")


if __name__ == "__main__":
    main()
