"""Huấn luyện MobileNetV3-Large 4 đầu ra (Mục 6), đánh giá Precision/Recall + ma trận nhầm lẫn
(Mục 6.6) và xuất + kiểm chứng ONNX (Mục 11.1).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ITEMS, UniformDataset, split_by_video
from src.model import ExportONNXWrapper, UniformClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path = Path("config/project_config.yaml")) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compute_class_weights(
    train_df: pd.DataFrame,
    classes_cfg: dict[str, list[str]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Trọng số lớp tỉ lệ với 1 / sqrt(tần suất) theo Mục 6.5."""
    weights: dict[str, torch.Tensor] = {}
    for item in ITEMS:
        cls_list = classes_cfg[item]
        counts = train_df[item].value_counts().to_dict()
        raw = []
        for cls_name in cls_list:
            cnt = counts.get(cls_name, 0)
            raw.append(1.0 / np.sqrt(cnt) if cnt > 0 else 1.0)
        arr = np.array(raw, dtype=np.float32)
        arr = arr / arr.mean()
        weights[item] = torch.tensor(arr, dtype=torch.float32, device=device)
    return weights


def evaluate_model(
    net: UniformClassifier,
    loader: DataLoader,
    criterions: dict[str, nn.CrossEntropyLoss],
    classes_cfg: dict[str, list[str]],
    violations_cfg: dict[str, list[str]],
    device: torch.device,
) -> dict[str, Any]:
    """Đánh giá Accuracy, Precision/Recall lớp vi phạm và Confusion Matrix (Mục 6.6)."""
    net.eval()
    total_loss = 0.0
    n_samples = 0
    y_true: dict[str, list[int]] = {k: [] for k in ITEMS}
    y_pred: dict[str, list[int]] = {k: [] for k in ITEMS}

    with torch.no_grad():
        for x, targets in loader:
            x = x.to(device, non_blocking=True)
            outputs = net(x)
            batch_loss = torch.tensor(0.0, device=device)
            for idx, item in enumerate(ITEMS):
                tgt = targets[item].to(device, non_blocking=True)
                batch_loss = batch_loss + criterions[item](outputs[idx], tgt)
                preds = outputs[idx].argmax(dim=1).cpu().tolist()
                y_pred[item].extend(preds)
                y_true[item].extend(tgt.cpu().tolist())
            total_loss += float(batch_loss.item()) * x.size(0)
            n_samples += x.size(0)

    metrics: dict[str, Any] = {
        "val_loss": round(total_loss / max(1, n_samples), 4),
        "n_val": n_samples,
        "items": {},
    }
    viol_f1_list: list[float] = []

    for item in ITEMS:
        cls_list = classes_cfg[item]
        yt = np.array(y_true[item], dtype=np.int64)
        yp = np.array(y_pred[item], dtype=np.int64)
        viol_indices = sorted(cls_list.index(v) for v in violations_cfg[item] if v in cls_list)
        if len(viol_indices) > 1:
            # Yêu cầu Mục 3: gộp cap=other và cap=none thành "sai mũ", nhầm giữa 2 nhãn này không trừ điểm.
            canon = viol_indices[0]
            yt_eval = np.where(np.isin(yt, viol_indices), canon, yt)
            yp_eval = np.where(np.isin(yp, viol_indices), canon, yp)
            acc = float((yt_eval == yp_eval).mean()) if len(yt) else 0.0
        else:
            acc = float((yt == yp).mean()) if len(yt) else 0.0
        yt_v = np.isin(yt, viol_indices)
        yp_v = np.isin(yp, viol_indices)

        tp = int((yt_v & yp_v).sum())
        fp = int((~yt_v & yp_v).sum())
        fn = int((yt_v & ~yp_v).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        viol_f1_list.append(f1)

        k_num = len(cls_list)
        cm = np.zeros((k_num, k_num), dtype=int)
        for t_i, p_i in zip(yt.tolist(), yp.tolist()):
            cm[t_i, p_i] += 1

        metrics["items"][item] = {
            "accuracy": round(acc, 4),
            "violation_precision": round(prec, 4),
            "violation_recall": round(rec, 4),
            "violation_f1": round(f1, 4),
            "violation_support": int(yt_v.sum()),
            "classes": cls_list,
            "confusion_matrix": cm.tolist(),
        }

    metrics["mean_accuracy"] = round(float(np.mean([v["accuracy"] for v in metrics["items"].values()])), 4)
    metrics["mean_violation_f1"] = round(float(np.mean(viol_f1_list)), 4)
    return metrics


def export_and_verify_onnx(
    net: UniformClassifier,
    val_loader: DataLoader,
    out_onnx: Path,
    input_h: int,
    input_w: int,
) -> dict[str, Any]:
    """Xuất ONNX (opset 17) và kiểm tra sai số vs PyTorch theo Mục 11.1."""
    wrapper = ExportONNXWrapper(net).cpu().eval()
    dummy = torch.zeros(1, 3, input_h, input_w, dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=list(ITEMS),
        opset_version=17,
        dynamic_axes={
            "input": {0: "batch"},
            **{item: {0: "batch"} for item in ITEMS},
        },
        dynamo=False,
    )

    # Kiểm chứng trên tối đa 1 batch validation thực tế
    batch_x, _ = next(iter(val_loader))
    with torch.no_grad():
        pt_outs = [o.numpy() for o in wrapper(batch_x.cpu())]

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(list(ITEMS), {"input": batch_x.cpu().numpy()})

    max_diff = max(float(np.max(np.abs(p - o))) for p, o in zip(pt_outs, ort_outs))
    argmax_match = all(bool(np.array_equal(p.argmax(axis=1), o.argmax(axis=1))) for p, o in zip(pt_outs, ort_outs))
    return {"max_prob_diff": max_diff, "argmax_100pct_match": argmax_match}


def append_experiment_row(exp_csv: Path, row: dict[str, Any]) -> None:
    exp_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = exp_csv.exists()
    with open(exp_csv, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def train_baseline(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    cfg = load_config(args.config)
    classes_cfg = {item: cfg["labels"][item]["classes"] for item in ITEMS}
    violations_cfg = {item: cfg["labels"][item]["violations"] for item in ITEMS}
    label_to_idx = {item: {c: i for i, c in enumerate(classes_cfg[item])} for item in ITEMS}

    cls_cfg = cfg["classifier"]
    target_h = int(cls_cfg["input_height"])
    target_w = int(cls_cfg["input_width"])
    pad_val = int(cls_cfg["pad_value"])

    df = pd.read_csv(args.labels_csv, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"File nhãn rỗng: {args.labels_csv}")

    train_df, val_df = split_by_video(df, val_ratio=args.val_ratio, seed=args.seed)
    if val_df.empty:
        raise ValueError("Tập validation rỗng sau khi tách theo video.")

    print(
        f"Dữ liệu: {len(df)} ảnh | Train: {len(train_df)} ảnh ({train_df['video_key'].nunique()} video) | "
        f"Val: {len(val_df)} ảnh ({val_df['video_key'].nunique()} video)"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị train: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_ds = UniformDataset(
        train_df,
        args.crops_root,
        label_to_idx,
        is_train=True,
        target_h=target_h,
        target_w=target_w,
        pad_value=pad_val,
        seed=args.seed,
    )
    val_ds = UniformDataset(
        val_df,
        args.crops_root,
        label_to_idx,
        is_train=False,
        target_h=target_h,
        target_w=target_w,
        pad_value=pad_val,
        seed=args.seed,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    num_classes = {item: len(classes_cfg[item]) for item in ITEMS}
    net = UniformClassifier(num_classes=num_classes, pretrained=True, dropout=args.dropout).to(device)

    class_weights = compute_class_weights(train_df, classes_cfg, device)
    criterions = {item: nn.CrossEntropyLoss(weight=class_weights[item]) for item in ITEMS}

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "best.pt"

    best_score = -1.0
    best_epoch = 0
    best_metrics: dict[str, Any] = {}

    for epoch in range(1, args.epochs + 1):
        net.train()
        running_loss = 0.0
        seen = 0
        for x, targets in train_loader:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = net(x)
            loss = sum(criterions[item](outputs[i], targets[item].to(device, non_blocking=True)) for i, item in enumerate(ITEMS))
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
        scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_metrics = evaluate_model(net, val_loader, criterions, classes_cfg, violations_cfg, device)
        score = 0.5 * val_metrics["mean_accuracy"] + 0.5 * val_metrics["mean_violation_f1"]

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = val_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": net.state_dict(),
                    "classes": classes_cfg,
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                best_ckpt,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.3f} | "
                f"val_loss={val_metrics['val_loss']:.3f} | mean_acc={val_metrics['mean_accuracy']*100:.1f}% | "
                f"viol_f1={val_metrics['mean_violation_f1']*100:.1f}%"
            )

    # Load best checkpoint, in báo cáo chi tiết + xuất ONNX
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    net_cpu = UniformClassifier(num_classes=num_classes, pretrained=False, dropout=args.dropout)
    net_cpu.load_state_dict(ckpt["model_state"])
    onnx_path = run_dir / "uniform.onnx"
    onnx_check = export_and_verify_onnx(net_cpu, val_loader, onnx_path, target_h, target_w)

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": args.run_name,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "mean_acc": best_metrics["mean_accuracy"],
        "mean_viol_f1": best_metrics["mean_violation_f1"],
        **{f"{k}_acc": best_metrics["items"][k]["accuracy"] for k in ITEMS},
        **{f"{k}_viol_p": best_metrics["items"][k]["violation_precision"] for k in ITEMS},
        **{f"{k}_viol_r": best_metrics["items"][k]["violation_recall"] for k in ITEMS},
        "onnx_max_diff": round(onnx_check["max_prob_diff"], 7),
        "onnx_argmax_match": onnx_check["argmax_100pct_match"],
    }
    (run_dir / "metrics_best.json").write_text(
        json.dumps({"best_epoch": best_epoch, "metrics": best_metrics, "onnx_check": onnx_check}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    train_df.to_csv(run_dir / "split_train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(run_dir / "split_val.csv", index=False, encoding="utf-8-sig")
    append_experiment_row(args.out_dir / "experiments.csv", summary)

    print(f"\n[BEST EPOCH {best_epoch}] -> {best_ckpt}")
    for item in ITEMS:
        m = best_metrics["items"][item]
        print(
            f"  {item:6s} | acc={m['accuracy']*100:5.1f}% | "
            f"viol_P={m['violation_precision']*100:5.1f}% | viol_R={m['violation_recall']*100:5.1f}% "
            f"(support={m['violation_support']}) | cm={m['confusion_matrix']}"
        )
    print(f"[ONNX] {onnx_path} | max_diff={onnx_check['max_prob_diff']:.2e} | argmax_match={onnx_check['argmax_100pct_match']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline MobileNetV3-Large 4 đầu ra.")
    parser.add_argument("--labels-csv", type=Path, default=Path("data/crops/labels_clean.csv"))
    parser.add_argument("--crops-root", type=Path, default=Path("data/crops"))
    parser.add_argument("--config", type=Path, default=Path("config/project_config.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/train"))
    parser.add_argument("--run-name", type=str, default="baseline_300")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_baseline(args)


if __name__ == "__main__":
    main()
