"""Active Learning (Mục 8): dùng model hiện tại chấm điểm kho crop chưa gắn nhãn,
ưu tiên chọn ca nghi vi phạm / ca model phân vân nhất / camera còn ít nhãn đưa vào Label Studio.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ITEMS, preprocess_crop_tensor
from src.pipeline import create_ort_session


def load_config(path: Path = Path("config/project_config.yaml")) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def score_unlabeled_crops(
    manifest_csv: Path,
    labels_csv: Path,
    crops_root: Path,
    onnx_path: Path,
    config_path: Path,
    out_dir: Path,
    limit: int = 400,
    min_gap_sec: float = 10.0,
    batch_size: int = 64,
) -> None:
    cfg = load_config(config_path)
    cls_cfg = cfg["classifier"]
    target_h = int(cls_cfg["input_height"])
    target_w = int(cls_cfg["input_width"])
    pad_val = int(cls_cfg["pad_value"])
    classes_cfg = {it: cfg["labels"][it]["classes"] for it in ITEMS}
    violations_cfg = {it: set(cfg["labels"][it]["violations"]) for it in ITEMS}

    manifest_df = pd.read_csv(manifest_csv, encoding="utf-8-sig")
    labeled_df = pd.read_csv(labels_csv, encoding="utf-8-sig") if labels_csv.exists() else pd.DataFrame()
    labeled_files = set()
    cam_counts: dict[str, int] = {}
    if not labeled_df.empty:
        # Khớp theo tên ảnh gốc (<file>_<sec>_<idx>.jpg) và camera
        for _, r in labeled_df.iterrows():
            labeled_files.add((str(r["camera"]), Path(str(r["path"])).name))
            cam_counts[str(r["camera"])] = cam_counts.get(str(r["camera"]), 0) + 1

    unlabeled_mask = [
        (str(r["camera"]), Path(str(r["rel_path"])).name) not in labeled_files
        for _, r in manifest_df.iterrows()
    ]
    pool_df = manifest_df[unlabeled_mask].reset_index(drop=True)
    if pool_df.empty:
        print("Không còn crop nào chưa gắn nhãn.")
        return

    sess = create_ort_session(onnx_path)
    viol_indices = {
        it: [classes_cfg[it].index(v) for v in violations_cfg[it] if v in classes_cfg[it]]
        for it in ITEMS
    }

    scored_rows: list[dict[str, Any]] = []
    for start in range(0, len(pool_df), batch_size):
        chunk = pool_df.iloc[start : start + batch_size]
        tensors = []
        valid_records = []
        for _, row in chunk.iterrows():
            img_path = crops_root / str(row["rel_path"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            tensors.append(preprocess_crop_tensor(bgr, target_h, target_w, pad_val))
            valid_records.append(row)
        if not tensors:
            continue

        outs = sess.run(list(ITEMS), {"input": np.stack(tensors, axis=0)})
        for i, row in enumerate(valid_records):
            cam = str(row["camera"])
            preds: dict[str, str] = {}
            max_probs: list[float] = []
            viol_probs: dict[str, float] = {}
            for h_idx, it in enumerate(ITEMS):
                prob_vec = outs[h_idx][i]
                preds[it] = classes_cfg[it][int(np.argmax(prob_vec))]
                max_probs.append(float(np.max(prob_vec)))
                viol_probs[it] = float(sum(prob_vec[vi] for vi in viol_indices[it]))

            uncertainty = 1.0 - min(max_probs)
            viol_score = (
                2.0 * viol_probs["gloves"]
                + 1.5 * (viol_probs["shirt"] + viol_probs["pants"])
                + 1.0 * viol_probs["cap"]
            )
            cam_bonus = 1.0 / np.sqrt(1.0 + cam_counts.get(cam, 0))
            priority_score = float(viol_score + uncertainty + 0.5 * cam_bonus)

            scored_rows.append(
                {
                    "rel_path": str(row["rel_path"]).replace("\\", "/"),
                    "camera": cam,
                    "file": str(row["file"]),
                    "sec": float(row["sec"]),
                    "priority_score": round(priority_score, 4),
                    "min_conf": round(min(max_probs), 4),
                    "p_gloves_no": round(viol_probs["gloves"], 4),
                    **{f"pred_{it}": preds[it] for it in ITEMS},
                }
            )

    scored_df = pd.DataFrame(scored_rows).sort_values("priority_score", ascending=False).reset_index(drop=True)

    # Khử trùng lặp theo thời gian (tránh lấy liên tiếp các frame cách nhau < min_gap_sec cùng 1 video)
    picked: list[dict[str, Any]] = []
    last_secs: dict[tuple[str, str], list[float]] = {}
    for row in scored_df.to_dict("records"):
        key = (row["camera"], row["file"])
        sec = row["sec"]
        if any(abs(sec - prev_s) < min_gap_sec for prev_s in last_secs.get(key, [])):
            continue
        last_secs.setdefault(key, []).append(sec)
        picked.append(row)
        if len(picked) >= limit:
            break

    picked_df = pd.DataFrame(picked)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "active_candidates.csv"
    picked_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    tasks = []
    for row in picked:
        tasks.append(
            {
                "data": {"image": f"/data/local-files/?d=crops/{row['rel_path']}"},
                "predictions": [
                    {
                        "model_version": onnx_path.stem,
                        "result": [
                            {"from_name": it, "to_name": "img", "type": "choices", "value": {"choices": [row[f"pred_{it}"]]}}
                            for it in ITEMS
                        ],
                    }
                ],
            }
        )
    out_json = out_dir / "label_studio_active.json"
    out_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ACTIVE LEARNING] Chấm {len(scored_df)} ảnh -> chọn {len(picked_df)} ca ưu tiên -> {out_csv} & {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Active Learning chọn ca khó & vi phạm hiếm (Mục 8).")
    parser.add_argument("--manifest-csv", type=Path, default=Path("data/crops/crops_manifest.csv"))
    parser.add_argument("--labels-csv", type=Path, default=Path("data/crops/labels_clean.csv"))
    parser.add_argument("--crops-root", type=Path, default=Path("data/crops"))
    parser.add_argument("--onnx", type=Path, default=Path("results/train/baseline_267_vlm_dryrun/uniform.onnx"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/active_learning"))
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--min-gap-sec", type=float, default=10.0)
    args = parser.parse_args()
    score_unlabeled_crops(
        manifest_csv=args.manifest_csv,
        labels_csv=args.labels_csv,
        crops_root=args.crops_root,
        onnx_path=args.onnx,
        config_path=args.config,
        out_dir=args.out_dir,
        limit=args.limit,
        min_gap_sec=args.min_gap_sec,
    )


if __name__ == "__main__":
    main()
