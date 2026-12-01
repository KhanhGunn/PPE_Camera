"""Tạo và kiểm chứng Golden Set ~50 ảnh theo Mục 11.3 cho người tích hợp hệ thống."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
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


def load_config(path: Path = Path("config/project_config.yaml")) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def select_golden_samples(df: pd.DataFrame, count: int = 50) -> pd.DataFrame:
    """Chọn ~50 ảnh rải đều các camera và ưu tiên có đủ các giá trị hiếm của từng món."""
    selected_idx: list[int] = []
    seen_paths: set[str] = set()

    # Ưu tiên lấy đủ mỗi (item, class) ít nhất vài mẫu
    for item in ITEMS:
        for cls_name in df[item].unique():
            sub = df[df[item] == cls_name].head(4)
            for idx, row in sub.iterrows():
                p = str(row["path"])
                if p not in seen_paths and len(selected_idx) < count:
                    seen_paths.add(p)
                    selected_idx.append(idx)

    # Bổ sung rải đều qua các camera tới đủ `count`
    groups = [g for _, g in df.groupby("camera", sort=True)]
    pos = 0
    while len(selected_idx) < min(count, len(df)):
        progressed = False
        for g in groups:
            if pos < len(g):
                idx = g.index[pos]
                p = str(df.loc[idx, "path"])
                if p not in seen_paths:
                    seen_paths.add(p)
                    selected_idx.append(idx)
                    progressed = True
                    if len(selected_idx) >= min(count, len(df)):
                        break
        if not progressed:
            break
        pos += 1

    return df.loc[selected_idx].reset_index(drop=True)


def build_golden_set(
    labels_csv: Path,
    crops_root: Path,
    onnx_path: Path,
    config_path: Path,
    out_dir: Path,
    count: int = 50,
) -> None:
    cfg = load_config(config_path)
    cls_cfg = cfg["classifier"]
    target_h = int(cls_cfg["input_height"])
    target_w = int(cls_cfg["input_width"])
    pad_val = int(cls_cfg["pad_value"])
    classes_cfg = {item: cfg["labels"][item]["classes"] for item in ITEMS}

    df = pd.read_csv(labels_csv, encoding="utf-8-sig")
    picked = select_golden_samples(df, count=count)

    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    entries: list[dict[str, Any]] = []
    for idx, row in picked.iterrows():
        src = crops_root / str(row["path"])
        dst_name = f"golden_{idx:02d}_{Path(src).name}"
        dst = img_dir / dst_name
        shutil.copy2(src, dst)

        bgr = cv2.imread(str(dst))
        chw = preprocess_crop_tensor(bgr, target_h=target_h, target_w=target_w, pad_value=pad_val)
        outs = sess.run(list(ITEMS), {"input": chw[None, ...]})
        probs = {
            item: [round(float(x), 6) for x in outs[i][0].tolist()]
            for i, item in enumerate(ITEMS)
        }
        preds = {
            item: classes_cfg[item][int(np.argmax(outs[i][0]))]
            for i, item in enumerate(ITEMS)
        }
        entries.append(
            {
                "image": f"images/{dst_name}",
                "source_path": str(row["path"]),
                "probs": probs,
                "preds": preds,
            }
        )

    payload = {
        "onnx_model": str(onnx_path).replace("\\", "/"),
        "preprocess": {
            "height": target_h,
            "width": target_w,
            "pad_value": pad_val,
            "color_order": "RGB",
            "range": "0..255 float32",
        },
        "classes": classes_cfg,
        "samples": entries,
    }
    out_json = out_dir / "golden_outputs.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GOLDEN SET] Đã tạo {len(entries)} ảnh -> {out_dir} & {out_json}")


def verify_golden_set(golden_dir: Path, onnx_path: Path, tol: float = 1e-4) -> None:
    """Script chuẩn cho người tích hợp chạy kiểm tra tiền xử lý + ONNX trên hệ thống mới (Mục 11.3)."""
    data = json.loads((golden_dir / "golden_outputs.json").read_text(encoding="utf-8"))
    prep = data["preprocess"]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    max_diff = 0.0
    mismatches = 0
    for sample in data["samples"]:
        bgr = cv2.imread(str(golden_dir / sample["image"]))
        chw = preprocess_crop_tensor(
            bgr,
            target_h=int(prep["height"]),
            target_w=int(prep["width"]),
            pad_value=int(prep["pad_value"]),
        )
        outs = sess.run(list(ITEMS), {"input": chw[None, ...]})
        for i, item in enumerate(ITEMS):
            expected = np.array(sample["probs"][item], dtype=np.float32)
            actual = outs[i][0]
            diff = float(np.max(np.abs(expected - actual)))
            max_diff = max(max_diff, diff)
            if int(np.argmax(expected)) != int(np.argmax(actual)):
                mismatches += 1

    print(
        f"[VERIFY GOLDEN SET] {len(data['samples'])} ảnh | "
        f"max_diff={max_diff:.2e} (ngưỡng {tol:.1e}) | argmax_mismatches={mismatches}"
    )
    if max_diff > tol or mismatches > 0:
        raise AssertionError("Sai lệch ONNX vượt ngưỡng cho phép!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo & kiểm chứng Golden Set ~50 ảnh (Mục 11.3).")
    parser.add_argument("--verify", action="store_true", help="Chỉ chạy kiểm chứng khớp ONNX với golden_outputs.json.")
    parser.add_argument("--golden-dir", type=Path, default=Path("results/golden_set"))
    parser.add_argument("--labels-csv", type=Path, default=Path("data/crops/labels_clean.csv"))
    parser.add_argument("--crops-root", type=Path, default=Path("data/crops"))
    parser.add_argument("--onnx", type=Path, default=Path("results/train/baseline_267_vlm_dryrun/uniform.onnx"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()

    if args.verify:
        verify_golden_set(args.golden_dir, args.onnx)
    else:
        build_golden_set(args.labels_csv, args.crops_root, args.onnx, args.config, args.golden_dir, count=args.count)
        verify_golden_set(args.golden_dir, args.onnx)


if __name__ == "__main__":
    main()
