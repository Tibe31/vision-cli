"""Image classification model definition using MobileNet as backbone (PyTorch).

Mirrors the previous TensorFlow architecture: a pretrained MobileNet feature
extractor followed by global average pooling, gaussian-noise regularisation,
dropout, and a task-appropriate linear head (1 logit for binary, N logits for
multi-class). Inputs are expected in [0, 1] (matching the old rescale=1/255
pipeline); no ImageNet mean/std normalisation is applied.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


class GaussianNoise(nn.Module):
    """Add zero-mean Gaussian noise to the input during training only."""

    def __init__(self, sigma: float) -> None:
        super().__init__()
        self.sigma = float(sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.sigma > 0:
            return x + torch.randn_like(x) * self.sigma
        return x


class ImageClassificationModel(nn.Module):
    """MobileNetV2-based classifier.

    Args:
        cfg: Configuration dict with ``cfg['model']`` keys ``input_shape``
            ([H, W, C]), ``dropout``, ``gaussian_noise`` and ``num_classes``.
        pretrained: Load ImageNet-pretrained backbone weights (default True).
    """

    def __init__(self, cfg: dict, pretrained: bool = True) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        self.input_shape = tuple(model_cfg["input_shape"])  # (H, W, C)
        self.num_classes = int(model_cfg["num_classes"])
        drop_rate = float(model_cfg.get("dropout", 0.0))
        gaussian_noise = float(model_cfg.get("gaussian_noise", 0.0))

        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        feature_dim = backbone.last_channel  # 1280 for MobileNetV2

        # Binary problems use a single sigmoid logit; multi-class uses N logits.
        out_dim = 1 if self.num_classes == 2 else self.num_classes

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.noise = GaussianNoise(gaussian_noise)
        self.dropout = nn.Dropout(drop_rate)
        self.classifier = nn.Linear(feature_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.noise(x)
        x = self.dropout(x)
        return self.classifier(x)
