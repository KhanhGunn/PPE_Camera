"""Gắn nhãn gợi ý 4 món bằng VLM chạy local qua Ollama (Mục 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import cv2
import ollama
import pandas as pd
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROMPT = """Ảnh là một người trong bếp nhà hàng, quay từ camera trên cao.
Trả lời CHỈ bằng JSON với 4 khóa:
- "cap": "blue" nếu đội mũ lưỡi trai xanh dương; "other" nếu đội thứ khác (mũ bảo hiểm, mũ màu khác, lưới trùm tóc); "none" nếu đầu trần; "na" nếu không thấy đầu.
- "shirt": "black" nếu áo màu đen; "other" nếu màu khác; "na" nếu không thấy.
- "pants": "black" nếu quần dài màu đen; "other" nếu màu khác hoặc quần đùi; "na" nếu không thấy.
- "gloves": "yes" nếu thấy rõ găng xanh dương ở tay; "no" nếu thấy rõ tay không có găng xanh; "na" nếu không thấy tay hoặc không chắc.
Nếu không chắc, chọn "na"."""

REQUIRED_KEYS = ("cap", "shirt", "pants", "gloves")


def load_allowed_values(config_path: Path = Path("config/project_config.yaml")) -> dict[str, set[str]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    labels_cfg = cfg.get("labels") or {}
    return {item: set(labels_cfg[item]["classes"]) for item in REQUIRED_KEYS}


def prepare_vlm_image(img_path: Path, target_height: int = 448) -> tuple[str, Path | None]:
    """Phóng to ảnh crop lên chiều cao target_height (mục 4.2) nếu cần, trả về path đưa vào Ollama."""
    if target_height <= 0:
        return str(img_path), None

    img = cv2.imread(str(img_path))
    if img is None:
        return str(img_path), None

    h, w = img.shape[:2]
    if h >= target_height:
        return str(img_path), None

    scale = target_height / max(1, h)
    new_w = max(1, int(round(w * scale)))
    resized = cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_CUBIC)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    tmp_path = Path(tmp.name)
    tmp.close()
    cv2.imwrite(str(tmp_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(tmp_path), tmp_path


def validate_vlm_payload(
    raw_text: str,
    allowed_values: dict[str, set[str]],
) -> tuple[bool, dict[str, str]]:
    """Kiểm tra JSON trả về có đủ 4 khóa và đúng danh sách giá trị ở Mục 3 hay không."""
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return False, {k: "" for k in REQUIRED_KEYS}

    if not isinstance(parsed, dict):
        return False, {k: "" for k in REQUIRED_KEYS}

    cleaned: dict[str, str] = {}
    valid = True
    for k in REQUIRED_KEYS:
        val = str(parsed.get(k, "")).strip().lower()
        if val not in allowed_values[k]:
            valid = False
            cleaned[k] = ""
        else:
            cleaned[k] = val
    return valid, cleaned


def ask_ollama_vlm(
    model_name: str,
    image_path: Path,
    allowed_values: dict[str, set[str]],
    upscale_height: int = 448,
) -> dict[str, Any]:
    """Gọi Ollama VLM trả về JSON 4 món kèm thời gian chạy và raw output."""
    send_path, tmp_path = prepare_vlm_image(image_path, target_height=upscale_height)
    t0 = time.perf_counter()
    try:
        resp = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": PROMPT, "images": [send_path]}],
            format="json",
            options={"temperature": 0, "num_ctx": 2048},
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 3)
    raw_text = str(resp["message"]["content"]).strip()
    valid, cleaned = validate_vlm_payload(raw_text, allowed_values)
    return {
        "valid": valid,
        "elapsed_s": elapsed,
        "raw_response": raw_text,
        **cleaned,
    }


def export_label_studio_tasks(
    df: pd.DataFrame,
    model_name: str,
    out_json: Path,
    local_prefix: str = "crops/",
) -> None:
    """Xuất file JSON định dạng pre-annotation của Label Studio (Mục 5)."""
    tasks: list[dict[str, Any]] = []
    for row in df.to_dict("records"):
        rel = str(row["selected_rel_path"]).replace("\\", "/")
        task: dict[str, Any] = {
            "data": {"image": f"/data/local-files/?d={local_prefix}{rel}"}
        }
        if bool(row.get("vlm_valid")):
            result = [
                {
                    "from_name": k,
                    "to_name": "img",
                    "type": "choices",
                    "value": {"choices": [row[k]]},
                }
                for k in REQUIRED_KEYS
                if row.get(k)
            ]
            task["predictions"] = [{"model_version": model_name, "result": result}]
        tasks.append(task)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")


def _select_stratified(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Lấy tối đa `limit` ảnh rải đều qua tất cả các camera thay vì dồn vào vài camera đầu."""
    if limit <= 0 or limit >= len(df):
        return df.copy()
    groups = [g.reset_index(drop=True) for _, g in df.groupby("camera", sort=True)]
    picked_rows: list[dict[str, Any]] = []
    idx = 0
    while len(picked_rows) < limit:
        added_this_round = False
        for g in groups:
            if idx < len(g):
                picked_rows.append(g.iloc[idx].to_dict())
                added_this_round = True
                if len(picked_rows) >= limit:
                    break
        if not added_this_round:
            break
        idx += 1
    return pd.DataFrame(picked_rows)


def run_batch(
    input_csv: Path,
    crops_root: Path,
    out_jsonl: Path,
    out_csv: Path,
    out_ls_json: Path,
    config_path: Path,
    model_name: str,
    upscale_height: int,
    limit: int,
    stratified: bool = True,
) -> None:
    allowed_values = load_allowed_values(config_path)
    df = pd.read_csv(input_csv)
    if limit > 0:
        df = _select_stratified(df, limit) if stratified else df.head(limit).copy()

    done_map: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done_map[str(rec["selected_rel_path"])] = rec
            except (json.JSONDecodeError, KeyError):
                continue

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "a", encoding="utf-8") as log_f:
        for row in tqdm(df.to_dict("records"), desc=f"VLM ({model_name})", unit="ảnh"):
            key = str(row["selected_rel_path"])
            if key in done_map:
                continue

            img_path = crops_root / key
            try:
                res = ask_ollama_vlm(
                    model_name=model_name,
                    image_path=img_path,
                    allowed_values=allowed_values,
                    upscale_height=upscale_height,
                )
            except Exception as exc:
                res = {
                    "valid": False,
                    "elapsed_s": 0.0,
                    "raw_response": f"ERROR: {exc}",
                    "cap": "",
                    "shirt": "",
                    "pants": "",
                    "gloves": "",
                }

            record = {
                "selected_rel_path": key,
                "camera": row["camera"],
                "file": row["file"],
                "sec": row["sec"],
                "model": model_name,
                "vlm_valid": res["valid"],
                "elapsed_s": res["elapsed_s"],
                "cap": res["cap"],
                "shirt": res["shirt"],
                "pants": res["pants"],
                "gloves": res["gloves"],
                "raw_response": res["raw_response"],
            }
            log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_f.flush()
            done_map[key] = record

    merged_rows = [done_map[str(r["selected_rel_path"])] for r in df.to_dict("records")]
    out_df = pd.DataFrame(merged_rows)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    export_label_studio_tasks(out_df, model_name=model_name, out_json=out_ls_json)

    valid_cnt = int(out_df["vlm_valid"].sum()) if not out_df.empty else 0
    avg_sec = float(out_df["elapsed_s"].mean()) if not out_df.empty else 0.0
    print(
        f"\n[XONG VLM] Tổng: {len(out_df)} ảnh | JSON hợp lệ: {valid_cnt}/{len(out_df)} "
        f"| Tốc độ TB: {avg_sec:.2f}s/ảnh"
    )
    print(f"CSV gợi ý: {out_csv}")
    print(f"Label Studio pre-annotations: {out_ls_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gắn nhãn gợi ý bằng Ollama VLM local")
    parser.add_argument("--input-csv", type=Path, default=Path("data/crops/round1_selected.csv"))
    parser.add_argument("--crops-root", type=Path, default=Path("data/crops"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("data/crops/vlm_predictions.jsonl"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/crops/vlm_labels.csv"))
    parser.add_argument("--out-ls-json", type=Path, default=Path("data/crops/label_studio_tasks.json"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--model", type=str, default="qwen3-vl:2b-instruct")
    parser.add_argument("--upscale-height", type=int, default=448)
    parser.add_argument("--limit", type=int, default=0, help="Chạy thử N ảnh đầu (0 = chạy toàn bộ)")
    args = parser.parse_args()

    run_batch(
        input_csv=args.input_csv,
        crops_root=args.crops_root,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
        out_ls_json=args.out_ls_json,
        config_path=args.config,
        model_name=args.model,
        upscale_height=args.upscale_height,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
