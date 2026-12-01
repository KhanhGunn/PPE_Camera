"""Kiến trúc model MobileNetV3-Large 4 đầu ra (Mục 6.1 & 11.1).

Tích hợp chuẩn hóa ImageNet trực tiếp bên trong forward(x) để file ONNX
nhận thẳng ảnh RGB 0..255 [N, 3, 256, 128] float32 theo đúng Spec Mục 11.2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

ITEMS = ("cap", "shirt", "pants", "gloves")


class UniformClassifier(nn.Module):
    """Backbone MobileNetV3-Large (960-d) + 4 đầu phân loại độc lập cho 4 món."""

    def __init__(
        self,
        num_classes: dict[str, int] | None = None,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        counts = num_classes or {"cap": 4, "shirt": 3, "pants": 3, "gloves": 3}

        weights = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = torchvision.models.mobilenet_v3_large(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        feat_dim = 960

        mean = torch.tensor([0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0]).view(1, 3, 1, 1)
        std = torch.tensor([0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0]).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean)
        self.register_buffer("img_std", std)

        self.heads = nn.ModuleDict(
            {
                item: nn.Sequential(
                    nn.Linear(feat_dim, 256),
                    nn.Hardswish(inplace=True),
                    nn.Dropout(p=dropout),
                    nn.Linear(256, counts[item]),
                )
                for item in ITEMS
            }
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: float32 tensor [N, 3, 256, 128], kênh RGB, giá trị pixel 0..255."""
        x_norm = (x - self.img_mean) / self.img_std
        feat = torch.flatten(self.avgpool(self.features(x_norm)), 1)
        return tuple(self.heads[item](feat) for item in ITEMS)


class ExportONNXWrapper(nn.Module):
    """Bọc softmax vào từng đầu ra khi xuất ONNX theo Mục 11.1."""

    def __init__(self, net: UniformClassifier) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(torch.softmax(logits, dim=1) for logits in self.net(x))
