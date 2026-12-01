"""Đánh giá tập test theo từng người (track) và luật 3 giây (Mục 9 & Yêu cầu Mục 7).

- `--mode prepare`: Chạy YOLO+ByteTrack + ONNX trên các đoạn test, ghép ảnh lưới ~1 crop/giây
  cho từng track và xuất bảng `track_labels.csv` để người dùng điền nhãn chuẩn (`dat`/`vipham`/`na`).
- `--mode score`: Tính Precision & Recall theo món và theo camera, kèm phân tích lỗi FP/FN.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crop_utils import crop_person
from src.dataset import ITEMS
from src.pipeline import create_ort_session, load_config, predict_crops_onnx
from src.survey import find_ffmpeg_tool, is_grayscale_frame, probe_video
from src.violation_rules import TrackObservation, evaluate_track_streaks

VIOLATION_ALIASES = {"violation", "vi phạm", "vi pham", "vipham", "1", "co", "có"}
COMPLIANT_ALIASES = {"compliant", "đạt", "dat", "ok", "0", "khong", "không"}
NA_ALIASES = {"na", "không thấy", "khong thay", "skip", "", "nan"}


def normalize_track_gt(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in VIOLATION_ALIASES:
        return "violation"
    if s in COMPLIANT_ALIASES:
        return "compliant"
    return "na"


def build_track_grid(observations: list[TrackObservation], out_path: Path, max_tiles: int = 20) -> None:
    """Ghép ảnh lưới ~1 crop/giây cho 1 track để gắn nhãn nhanh bằng mắt (Mục 9.3)."""
    sampled: list[TrackObservation] = []
    last_sec = -10.0
    for obs in sorted(observations, key=lambda o: o.sec):
        if obs.sec - last_sec >= 1.0:
            sampled.append(obs)
            last_sec = obs.sec
    if not sampled and observations:
        sampled = [observations[0]]
    if len(sampled) > max_tiles:
        idxs = np.linspace(0, len(sampled) - 1, num=max_tiles, dtype=int)
        sampled = [sampled[i] for i in idxs]

    tile_w, tile_h = 112, 224
    cols = min(5, max(1, len(sampled)))
    rows = math.ceil(len(sampled) / cols)
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 30, dtype=np.uint8)

    for idx, obs in enumerate(sampled):
        r, c = divmod(idx, cols)
        crop = obs.crop_bgr
        if crop is None or crop.size == 0:
            continue
        h, w = crop.shape[:2]
        scale = min(tile_w / max(1, w), tile_h / max(1, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        y0 = r * tile_h + (tile_h - nh) // 2
        x0 = c * tile_w + (tile_w - nw) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(
            canvas,
            f"{obs.sec:.1f}s",
            (c * tile_w + 4, r * tile_h + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def prepare_tracks(
    video_targets: list[Path],
    onnx_path: Path,
    config_path: Path,
    out_dir: Path,
    min_track_sec: float = 1.0,
    max_sec: float = 0.0,
) -> None:
    cfg = load_config(config_path)
    ffprobe_bin = find_ffmpeg_tool("ffprobe")
    yolo_model = YOLO(cfg["crop"]["detector_weights"])
    ort_session = create_ort_session(onnx_path)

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
    min_dur = float(rule_cfg.get("min_duration_sec", 3.0))
    ignore_na = bool(rule_cfg.get("ignore_na_in_streak", True))

    rows: list[dict[str, Any]] = []
    short_tracks = 0
    total_tracks = 0

    for vp in video_targets:
        cam = vp.parent.name
        meta = probe_video(ffprobe_bin, vp)
        fps = float(meta.get("fps") or 0.0)
        if fps <= 0:
            print(f"[BỎ QUA] Video lỗi: {vp}")
            continue

        tracks: dict[int, list[TrackObservation]] = {}
        stream = yolo_model.track(
            source=str(vp),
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
            sec = (step_idx * stride) / fps
            if max_sec > 0 and sec > max_sec:
                break
            frame_bgr = res.orig_img
            if res.boxes is None or len(res.boxes) == 0 or res.boxes.id is None:
                continue
            is_bw, _ = is_grayscale_frame(frame_bgr, sat_thresh=bw_thresh)
            valid = []
            for box, tid in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.id.int().cpu().tolist()):
                if (box[3] - box[1]) < min_h:
                    continue
                crop_bgr, clipped = crop_person(frame_bgr, box, expand_x=ex, expand_y=ey)
                if crop_bgr.size > 0:
                    valid.append((tid, clipped, crop_bgr))
            if not valid:
                continue
            preds_list = (
                [{item: "na" for item in ITEMS} for _ in valid]
                if is_bw
                else predict_crops_onnx(
                    ort_session,
                    [v[2] for v in valid],
                    classes_cfg=classes_cfg,
                    target_h=int(cls_cfg["input_height"]),
                    target_w=int(cls_cfg["input_width"]),
                    pad_value=int(cls_cfg["pad_value"]),
                )
            )
            for (tid, clipped, crop_bgr), pred in zip(valid, preds_list):
                area = float((clipped[2] - clipped[0]) * (clipped[3] - clipped[1]))
                tracks.setdefault(tid, []).append(
                    TrackObservation(step_idx * stride, sec, clipped, area, pred, crop_bgr)
                )

        for tid, obs_list in sorted(tracks.items()):
            total_tracks += 1
            dur = obs_list[-1].sec - obs_list[0].sec
            if dur < min_track_sec:
                short_tracks += 1
                continue
            events, _ = evaluate_track_streaks(tid, obs_list, violations_cfg, min_dur, ignore_na)
            viol_items = {e.item for e in events}
            grid_path = out_dir / "grids" / cam / f"{vp.stem}_track{tid}.jpg"
            build_track_grid(obs_list, grid_path)
            rows.append(
                {
                    "camera": cam,
                    "file": vp.name,
                    "track_id": tid,
                    "duration_s": round(dur, 2),
                    "n_obs": len(obs_list),
                    "grid_image": str(grid_path.relative_to(out_dir)).replace("\\", "/"),
                    **{f"pred_{it}": ("violation" if it in viol_items else "compliant") for it in ITEMS},
                    **{f"gt_{it}": "" for it in ITEMS},
                }
            )
        print(f"[TRACKS] {cam}/{vp.name}: {len(tracks)} track")

    out_csv = out_dir / "track_labels.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(
        f"\nĐã xuất {len(rows)} track (bỏ {short_tracks}/{total_tracks} track ngắn < {min_track_sec}s) -> {out_csv}"
    )


def score_tracks(track_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(track_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    report: dict[str, Any] = {"total_tracks": int(len(df)), "items": {}, "cameras": {}}
    err_dir = out_dir / "error_analysis"
    err_dir.mkdir(parents=True, exist_ok=True)

    for it in ITEMS:
        df[f"_gt_{it}"] = df[f"gt_{it}"].apply(normalize_track_gt)

    def calc_pr(sub_df: pd.DataFrame, item: str) -> dict[str, Any]:
        valid = sub_df[sub_df[f"_gt_{item}"] != "na"]
        yt = valid[f"_gt_{item}"] == "violation"
        yp = valid[f"pred_{item}"] == "violation"
        tp = int((yt & yp).sum())
        fp = int((~yt & yp).sum())
        fn = int((yt & ~yp).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return {
            "n_eval": int(len(valid)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
        }

    print("\n=== KẾT QUẢ THEO MÓN (Mục tiêu Precision >= 90%, Recall >= 80%) ===")
    for it in ITEMS:
        res = calc_pr(df, it)
        report["items"][it] = res
        print(
            f"  {it:6s} | n={res['n_eval']:3d} | P={res['precision']*100:5.1f}% | "
            f"R={res['recall']*100:5.1f}% (TP={res['tp']}, FP={res['fp']}, FN={res['fn']})"
        )
        # Lưu mẫu lỗi FP/FN để phân tích (Mục 9.5)
        bad = df[((df[f"_gt_{it}"] == "compliant") & (df[f"pred_{it}"] == "violation")) | ((df[f"_gt_{it}"] == "violation") & (df[f"pred_{it}"] == "compliant"))]
        for _, row in bad.head(5).iterrows():
            src_grid = track_csv.parent / str(row["grid_image"])
            if src_grid.exists():
                tag = "FP" if row[f"pred_{it}"] == "violation" else "FN"
                shutil.copy2(src_grid, err_dir / f"{it}_{tag}_{row['camera']}_t{row['track_id']}.jpg")

    print("\n=== KẾT QUẢ THEO CAMERA ===")
    for cam, cam_df in df.groupby("camera", sort=True):
        cam_res = {it: calc_pr(cam_df, it) for it in ITEMS}
        report["cameras"][cam] = cam_res
        summary = " | ".join(f"{it}:P={cam_res[it]['precision']*100:.0f}%/R={cam_res[it]['recall']*100:.0f}%" for it in ITEMS)
        print(f"  {cam}: {summary}")

    out_json = out_dir / "eval_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBáo cáo chi tiết: {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá theo người (track) & luật 3 giây (Mục 9).")
    parser.add_argument("--mode", choices=("prepare", "score"), required=True)
    parser.add_argument("--videos", type=Path, default=None, help="File .mp4 hoặc thư mục chứa video test.")
    parser.add_argument("--track-csv", type=Path, default=Path("results/eval_tracks/track_labels.csv"))
    parser.add_argument("--onnx", type=Path, default=Path("results/train/baseline_267_vlm_dryrun/uniform.onnx"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/eval_tracks"))
    parser.add_argument("--max-sec", type=float, default=0.0)
    args = parser.parse_args()

    if args.mode == "prepare":
        if args.videos is None:
            raise ValueError("Cần truyền --videos cho --mode prepare")
        targets = [args.videos] if args.videos.is_file() else sorted(args.videos.rglob("*.mp4"))
        prepare_tracks(targets, args.onnx, args.config, args.out_dir, max_sec=args.max_sec)
    else:
        score_tracks(args.track_csv, args.out_dir)


if __name__ == "__main__":
    main()
