"""Layout-agnostic plate recogniser: a conv-only CTC model with *row unfolding*.

Why this design (see docs/task2_model_and_edge.md for the full trade-off):

* **One model for 1-line and 2-line plates.** The EDA showed that box shape
  cannot reliably tell the layouts apart in the wild, so no router. The CNN
  reduces the plate to a feature map with **two rows** (top half / bottom half
  of the plate) and ``W'`` columns. The rows are concatenated left-to-right,
  top row first, into one sequence of ``2 * W'`` steps that CTC aligns to the
  text. A two-line plate is read line 1 then line 2 - exactly the order of the
  label - while for a single-line plate the network learns to emit the
  characters on one row and blanks on the other.
* **Conv-only, static shapes.** No RNN/attention: every op maps to TensorRT
  (and to DLA where supported), quantises cleanly to INT8, and the latency is
  deterministic. Context along the sequence comes from dilated 1xk convs.
* **Small, with a pretrained stem.** The default backbone is the stem,
  ``layer1`` and ``layer2`` of an ImageNet ResNet-18 (horizontal stride of
  ``layer2`` set to 1, so a 144-px-wide plate keeps 36 columns). On ~1.8k real
  crops a from-scratch CNN sat on the CTC "predict the label prior" plateau
  for 20+ CPU epochs; the pretrained stem plus synthetic pre-training
  (``anpr.train.synth``) removes that plateau. ~0.9M parameters,
  ~0.4 GFLOPs at 48x144 - negligible next to the detectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

from anpr.models.charset import BLANK, NUM_CLASSES, decode_greedy


@dataclass(frozen=True)
class OcrConfig:
    """Architecture hyper-parameters (input is RGB, values in [0, 1])."""

    height: int = 48
    width: int = 144
    backbone: str = "resnet18"  # "resnet18" (stem+layer1+layer2, ImageNet init) or "plain"
    pretrained: bool = True
    channels: tuple[int, int, int, int] = (32, 64, 128, 192)  # used by the "plain" backbone
    context_channels: int = 192
    context_layers: int = 2
    dropout: float = 0.1

    @property
    def rows(self) -> int:
        """Number of feature rows that are unfolded into the sequence."""
        return 2

    @property
    def columns(self) -> int:
        """Feature columns per row (width downsampled by 4)."""
        return self.width // 4

    @property
    def seq_len(self) -> int:
        """CTC sequence length (rows x columns)."""
        return self.rows * self.columns


def _conv_bn(
    c_in: int, c_out: int, k: tuple[int, int] = (3, 3), dilation: tuple[int, int] = (1, 1)
) -> nn.Sequential:
    pad = (dilation[0] * (k[0] - 1) // 2, dilation[1] * (k[1] - 1) // 2)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, padding=pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def build_backbone(cfg: OcrConfig) -> tuple[nn.Module, int]:
    """Return ``(backbone, out_channels)``; output stride is 8 in height, 4 in width."""
    if cfg.backbone == "resnet18":
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        r.layer2[0].conv1.stride = (2, 1)  # keep horizontal resolution for the sequence
        r.layer2[0].downsample[0].stride = (2, 1)
        return nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2), 128
    if cfg.backbone == "plain":
        c1, c2, c3, c4 = cfg.channels
        return (
            nn.Sequential(
                _conv_bn(3, c1),
                nn.MaxPool2d(2),
                _conv_bn(c1, c2),
                _conv_bn(c2, c2),
                nn.MaxPool2d(2),
                _conv_bn(c2, c3),
                _conv_bn(c3, c3),
                nn.MaxPool2d((2, 1)),
                _conv_bn(c3, c4),
                _conv_bn(c4, c4),
            ),
            c4,
        )
    raise ValueError(f"unknown backbone {cfg.backbone}")


class FoldCTCRecognizer(nn.Module):
    """CNN -> 2 x W' feature grid -> row-unfolded sequence -> per-step class logits."""

    mean: torch.Tensor  # registered buffers (ImageNet normalisation), declared for type checkers
    std: torch.Tensor

    def __init__(self, cfg: OcrConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or OcrConfig()
        self.backbone, feat = build_backbone(self.cfg)
        # ImageNet normalisation is part of the graph, so the deployed engine takes [0, 1] RGB.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # Collapse height to exactly 2 rows regardless of input height.
        self.to_rows = nn.AdaptiveAvgPool2d((self.cfg.rows, self.cfg.columns))
        cc = self.cfg.context_channels
        layers = [_conv_bn(feat, cc, k=(1, 3))]
        layers += [
            _conv_bn(cc, cc, k=(1, 3), dilation=(1, 2 ** (i + 1))) for i in range(self.cfg.context_layers - 1)
        ]
        self.context = nn.Sequential(*layers)
        self.dropout = nn.Dropout(self.cfg.dropout)
        self.classifier = nn.Conv2d(cc, NUM_CLASSES, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map images ``[B, 3, H, W]`` to log-probs ``[T, B, C]`` (CTC layout)."""
        f = self.to_rows(self.backbone((x - self.mean) / self.std))  # [B, C, 2, W']
        f = self.context(f)
        logits = self.classifier(self.dropout(f))  # [B, K, 2, W']
        b, k, r, w = logits.shape
        seq = logits.permute(2, 3, 0, 1).reshape(r * w, b, k)  # row-major unfold -> [T, B, K]
        return seq.log_softmax(dim=-1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> list[str]:
        """Greedy-decode a batch of images into strings."""
        self.eval()
        return decode_greedy(self(x).argmax(dim=-1).T.tolist(), blank=BLANK)


def to_tensor(img_bgr: np.ndarray, height: int, width: int) -> torch.Tensor:
    """Resize (no aspect preservation - both layouts fill the canvas) and normalise to [0, 1] RGB."""
    img = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
