"""Tiện ích tiền xử lý và cắt ảnh crop dùng chung giữa bước tạo dữ liệu, train và pipeline."""

from __future__ import annotations

import cv2
import numpy as np


def expand_and_clip_box(
    box: tuple[float, float, float, float] | list[float],
    img_width: int,
    img_height: int,
    expand_x: float = 0.08,
    expand_y: float = 0.05,
) -> tuple[int, int, int, int]:
    """Nới bounding box [x1, y1, x2, y2] theo tỷ lệ mỗi bên và cắt gọn trong biên ảnh."""
    x1, y1, x2, y2 = (float(v) for v in box)
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)

    nx1 = max(0, int(round(x1 - expand_x * w)))
    nx2 = min(img_width, int(round(x2 + expand_x * w)))
    ny1 = max(0, int(round(y1 - expand_y * h)))
    ny2 = min(img_height, int(round(y2 + expand_y * h)))
    return nx1, ny1, nx2, ny2


def crop_person(
    frame_bgr: np.ndarray,
    box: tuple[float, float, float, float] | list[float],
    expand_x: float = 0.08,
    expand_y: float = 0.05,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cắt ảnh crop người từ frame BGR theo đúng tỷ lệ nới box của spec."""
    h, w = frame_bgr.shape[:2]
    nx1, ny1, nx2, ny2 = expand_and_clip_box(box, w, h, expand_x=expand_x, expand_y=expand_y)
    return frame_bgr[ny1:ny2, nx1:nx2].copy(), (nx1, ny1, nx2, ny2)


def letterbox_resize_rgb(
    img_rgb: np.ndarray,
    target_height: int = 256,
    target_width: int = 128,
    pad_value: int = 114,
) -> np.ndarray:
    """Resize giữ tỷ lệ (bilinear) và đệm màu cố định vào giữa ảnh về kích thước (H, W)."""
    src_h, src_w = img_rgb.shape[:2]
    if src_h == 0 or src_w == 0:
        return np.full((target_height, target_width, 3), pad_value, dtype=np.uint8)

    scale = min(target_width / src_w, target_height / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_height, target_width, 3), pad_value, dtype=np.uint8)
    top = (target_height - new_h) // 2
    left = (target_width - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas
