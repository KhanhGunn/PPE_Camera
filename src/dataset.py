"""Dataset, tiền xử lý letterbox 256x128 RGB 0..255 (Mục 6.2 & 11.2),
augmentation không đổi màu (Mục 6.4) và tách train/val theo video (Mục 6.3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.crop_utils import letterbox_resize_rgb

ITEMS = ("cap", "shirt", "pants", "gloves")


def preprocess_crop_tensor(
    img_bgr: np.ndarray,
    target_h: int = 256,
    target_w: int = 128,
    pad_value: int = 114,
) -> np.ndarray:
    """Tiền xử lý chuẩn [3, 256, 128] float32 RGB 0..255 (dùng chung lúc train & inference ONNX)."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    canvas = letterbox_resize_rgb(img_rgb, target_height=target_h, target_width=target_w, pad_value=pad_value)
    return canvas.transpose(2, 0, 1).astype(np.float32)


def augment_crop_bgr(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation theo Mục 6.4: lệch box, lật ngang, sáng/tương phản, mờ độ phân giải thấp; KHÔNG đổi màu/hue."""
    h, w = img_bgr.shape[:2]

    # 1. Cắt lệch ngẫu nhiên vài phần trăm quanh biên (tối đa 5%)
    if rng.random() < 0.7 and h >= 20 and w >= 20:
        dx1 = int(w * rng.uniform(0.0, 0.05))
        dx2 = int(w * rng.uniform(0.0, 0.05))
        dy1 = int(h * rng.uniform(0.0, 0.04))
        dy2 = int(h * rng.uniform(0.0, 0.04))
        if w - dx1 - dx2 >= 12 and h - dy1 - dy2 >= 12:
            img_bgr = img_bgr[dy1 : h - dy2, dx1 : w - dx2]

    # 2. Lật ngang
    if rng.random() < 0.5:
        img_bgr = cv2.flip(img_bgr, 1)

    # 3. Đổi độ sáng và độ tương phản (không đổi hue)
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-18.0, 18.0))
        img_bgr = cv2.convertScaleAbs(img_bgr, alpha=alpha, beta=beta)

    # 4. Thu nhỏ rồi phóng to lại giả lập camera độ phân giải thấp
    if rng.random() < 0.25:
        scale = float(rng.uniform(0.45, 0.8))
        ch, cw = img_bgr.shape[:2]
        small = cv2.resize(img_bgr, (max(8, int(cw * scale)), max(8, int(ch * scale))), interpolation=cv2.INTER_AREA)
        img_bgr = cv2.resize(small, (cw, ch), interpolation=cv2.INTER_LINEAR)

    return img_bgr


def split_by_video(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách train/validation theo video_key (Mục 6.3), giữ rải đều qua các camera."""
    rng = np.random.default_rng(seed)
    val_videos: set[str] = set()

    for _, cam_df in df.groupby("camera", sort=True):
        vids = sorted(cam_df["video_key"].unique().tolist())
        if len(vids) <= 1:
            continue
        n_val = max(1, int(round(len(vids) * val_ratio)))
        n_val = min(n_val, len(vids) - 1)
        chosen = rng.choice(vids, size=n_val, replace=False).tolist()
        val_videos.update(chosen)

    is_val = df["video_key"].isin(val_videos)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


class UniformDataset(Dataset):
    """Dataset ảnh crop người + nhãn 4 đầu ra."""

    def __init__(
        self,
        df: pd.DataFrame,
        crops_root: Path,
        label_to_idx: dict[str, dict[str, int]],
        is_train: bool = True,
        target_h: int = 256,
        target_w: int = 128,
        pad_value: int = 114,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.crops_root = crops_root
        self.label_to_idx = label_to_idx
        self.is_train = is_train
        self.target_h = target_h
        self.target_w = target_w
        self.pad_value = pad_value
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, int]]:
        row = self.df.iloc[idx]
        img_path = self.crops_root / str(row["path"])
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            img_bgr = np.full((self.target_h, self.target_w, 3), self.pad_value, dtype=np.uint8)

        if self.is_train:
            img_bgr = augment_crop_bgr(img_bgr, self.rng)

        chw = preprocess_crop_tensor(
            img_bgr,
            target_h=self.target_h,
            target_w=self.target_w,
            pad_value=self.pad_value,
        )
        targets = {item: self.label_to_idx[item][str(row[item])] for item in ITEMS}
        return torch.from_numpy(chw), targets
