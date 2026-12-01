"""Trích xuất nhãn chuẩn từ Label Studio (file JSON export hoặc SQLite local),
tính tỉ lệ VLM gắn sai + ma trận nhầm lẫn (Mục 4.3), và xuất CSV sạch để train.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
import yaml

ITEMS = ("cap", "shirt", "pants", "gloves")


def load_config(config_path: Path = Path("config/project_config.yaml")) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def extract_rel_path(image_field: str) -> str:
    """Rút đường dẫn tương đối trong `data/crops/` từ URL `/data/local-files/?d=crops/...`."""
    parsed = urlparse(image_field)
    d_vals = parse_qs(parsed.query).get("d")
    rel = d_vals[0] if d_vals else image_field
    rel = rel.replace("\\", "/").lstrip("/")
    if rel.startswith("crops/"):
        rel = rel[len("crops/") :]
    return rel


def _parse_ls_result(result_list: list[dict[str, Any]]) -> tuple[dict[str, str], list[str]]:
    values: dict[str, str] = {}
    origins: list[str] = []
    for item in result_list:
        fn = item.get("from_name")
        ch = item.get("value", {}).get("choices", [])
        if fn and ch:
            values[fn] = str(ch[0]).strip().lower()
        if item.get("origin"):
            origins.append(str(item["origin"]))
    return values, origins


def read_from_ls_json(json_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for task in raw:
        img = (task.get("data") or {}).get("image", "")
        anns = [a for a in (task.get("annotations") or []) if not a.get("was_cancelled")]
        if not anns:
            continue
        latest = anns[-1]
        vals, origins = _parse_ls_result(latest.get("result") or [])
        records.append(
            {
                "path": extract_rel_path(img),
                "values": vals,
                "origins": origins,
            }
        )
    return records


def read_from_ls_sqlite(db_path: Path, project_id: int = 1) -> list[dict[str, Any]]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            """
            SELECT t.id, t.data, tc.result, tc.was_cancelled
            FROM task t
            JOIN task_completion tc ON tc.task_id = t.id
            WHERE t.project_id = ? AND COALESCE(tc.was_cancelled, 0) = 0
            ORDER BY t.id ASC, tc.id ASC
            """,
            (project_id,),
        ).fetchall()
    finally:
        con.close()

    by_task: dict[int, dict[str, Any]] = {}
    for tid, data_s, res_s, _ in rows:
        data_obj = json.loads(data_s)
        vals, origins = _parse_ls_result(json.loads(res_s))
        by_task[tid] = {
            "path": extract_rel_path(data_obj.get("image", "")),
            "values": vals,
            "origins": origins,
        }
    return list(by_task.values())


def evaluate_vlm_vs_human(clean_df: pd.DataFrame, vlm_csv: Path, out_report: Path) -> dict[str, Any]:
    """Đo tỉ lệ VLM đúng/sai và ma trận nhầm lẫn so với nhãn chuẩn (Mục 4.3)."""
    if not vlm_csv.exists():
        return {}
    vlm_df = pd.read_csv(vlm_csv, encoding="utf-8-sig")
    merged = clean_df.merge(
        vlm_df,
        left_on="path",
        right_on="selected_rel_path",
        how="inner",
        suffixes=("_gt", "_vlm"),
    )
    report: dict[str, Any] = {"matched_rows": int(len(merged)), "items": {}}
    valid_vlm = merged[merged["vlm_valid"].astype(str).str.lower() == "true"]
    report["vlm_valid_rows"] = int(len(valid_vlm))
    report["vlm_invalid_rows"] = int(len(merged) - len(valid_vlm))

    for item in ITEMS:
        gt_col, vlm_col = f"{item}_gt", f"{item}_vlm"
        sub = valid_vlm.dropna(subset=[gt_col, vlm_col])
        if sub.empty:
            continue
        acc = float((sub[gt_col] == sub[vlm_col]).mean())
        cm = pd.crosstab(sub[gt_col], sub[vlm_col], rownames=["human"], colnames=["vlm"])
        report["items"][item] = {
            "accuracy": round(acc, 4),
            "error_rate": round(1.0 - acc, 4),
            "confusion_matrix": cm.to_dict(),
        }

    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_prepare(
    input_json: Path | None,
    ls_sqlite: Path,
    project_id: int,
    manifest_csv: Path,
    vlm_csv: Path,
    out_csv: Path,
    out_vlm_report: Path,
    config_path: Path,
) -> None:
    cfg = load_config(config_path)
    allowed = {k: set(cfg["labels"][k]["classes"]) for k in ITEMS}

    if input_json is not None and input_json.exists():
        records = read_from_ls_json(input_json)
        source_desc = str(input_json)
    elif ls_sqlite.exists():
        records = read_from_ls_sqlite(ls_sqlite, project_id=project_id)
        source_desc = f"{ls_sqlite} (project_id={project_id})"
    else:
        raise FileNotFoundError("Không tìm thấy file JSON export hoặc SQLite của Label Studio.")

    meta_df = pd.read_csv(manifest_csv, encoding="utf-8-sig")
    meta_map = meta_df.set_index("selected_rel_path").to_dict("index")

    clean_rows: list[dict[str, Any]] = []
    skipped_count = 0
    empty_count = 0
    invalid_count = 0
    untouched_prediction_rows = 0

    for rec in records:
        vals = rec["values"]
        origins = rec["origins"]
        if not vals:
            empty_count += 1
            continue
        if "skip" in vals:
            skipped_count += 1
            continue
        if not all(k in vals and vals[k] in allowed[k] for k in ITEMS):
            invalid_count += 1
            continue
        if origins and all(o == "prediction" for o in origins):
            untouched_prediction_rows += 1

        rel_path = rec["path"]
        meta = meta_map.get(rel_path)
        if meta is None:
            parts = rel_path.split("/")
            cam = parts[-2] if len(parts) >= 2 else ""
            fname = parts[-1].split("_")[0] + ".mp4" if parts else ""
        else:
            cam = str(meta["camera"])
            fname = str(meta["file"])

        clean_rows.append(
            {
                "path": rel_path,
                "camera": cam,
                "file": fname,
                "video_key": f"{cam}/{fname}",
                "cap": vals["cap"],
                "shirt": vals["shirt"],
                "pants": vals["pants"],
                "gloves": vals["gloves"],
            }
        )

    clean_df = pd.DataFrame(clean_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"Nguồn nhãn: {source_desc}")
    print(
        f"Tổng task đọc được: {len(records)} | Hợp lệ để train: {len(clean_df)} | "
        f"Bỏ (skip): {skipped_count} | Trống chưa gắn: {empty_count} | Thiếu/lỗi: {invalid_count}"
    )
    if untouched_prediction_rows > 0:
        print(
            f"[CẢNH BÁO] Có {untouched_prediction_rows}/{len(clean_df)} ảnh giữ nguyên "
            f"origin='prediction' (chưa sửa tay mục nào)."
        )

    if not clean_df.empty:
        print("\nPhân bố nhãn sạch:")
        for item in ITEMS:
            print(f"  {item}: {clean_df[item].value_counts().to_dict()}")
        vlm_rep = evaluate_vlm_vs_human(clean_df, vlm_csv, out_vlm_report)
        if vlm_rep.get("items"):
            print(f"\nĐối chiếu VLM (Mục 4.3) -> {out_vlm_report}:")
            for item, info in vlm_rep["items"].items():
                print(
                    f"  {item}: VLM đúng {info['accuracy']*100:.1f}% "
                    f"(sai {info['error_rate']*100:.1f}%)"
                )


def main() -> None:
    default_db = Path(os.path.expandvars(r"%LOCALAPPDATA%\label-studio\label-studio\label_studio.sqlite3"))
    parser = argparse.ArgumentParser(description="Xuất nhãn sạch từ Label Studio và đo lỗi VLM.")
    parser.add_argument("--input-json", type=Path, default=None)
    parser.add_argument("--ls-sqlite", type=Path, default=default_db)
    parser.add_argument("--project-id", type=int, default=1)
    parser.add_argument("--manifest-csv", type=Path, default=Path("data/crops/round1_selected.csv"))
    parser.add_argument("--vlm-csv", type=Path, default=Path("data/crops/vlm_labels.csv"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/crops/labels_clean.csv"))
    parser.add_argument("--out-vlm-report", type=Path, default=Path("results/train/vlm_error_report.json"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    args = parser.parse_args()
    run_prepare(
        input_json=args.input_json,
        ls_sqlite=args.ls_sqlite,
        project_id=args.project_id,
        manifest_csv=args.manifest_csv,
        vlm_csv=args.vlm_csv,
        out_csv=args.out_csv,
        out_vlm_report=args.out_vlm_report,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
