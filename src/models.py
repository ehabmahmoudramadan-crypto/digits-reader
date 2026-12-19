"""The two models: a CNN trained from scratch, and MobileNetV2 adapted by transfer learning."""
from __future__ import annotations

import torch
import torch.nn as nn


class CustomCNN(nn.Module):
    """Small VGG-style CNN designed for 28x28 grayscale digits (from scratch)."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.35):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )
        self.features = nn.Sequential(
            block(1, 16), nn.MaxPool2d(2),        # 28 -> 14
            block(16, 32), nn.MaxPool2d(2),       # 14 -> 7
            block(32, 64), nn.MaxPool2d(2),       # 7  -> 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_transfer(arch: str = "mobilenet_v2", num_classes: int = 10, pretrained: bool = True,
                   freeze_backbone: bool = True, dropout: float = 0.2):
    """MobileNetV2 (or ResNet18) with the ImageNet head replaced by a 10-class head."""
    from torchvision import models as tvm
    if arch == "mobilenet_v2":
        weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.mobilenet_v2(weights=weights)
        in_features = net.classifier[-1].in_features
        if freeze_backbone:
            for p in net.features.parameters():
                p.requires_grad = False
        net.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
    elif arch == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = tvm.resnet18(weights=weights)
        if freeze_backbone:
            for name, p in net.named_parameters():
                if not name.startswith("fc."):
                    p.requires_grad = False
        net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(net.fc.in_features, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )
    else:
        raise ValueError(f"unknown architecture: {arch}")
    return net


def unfreeze_last_block(net, arch: str = "mobilenet_v2") -> int:
    """Unfreeze the last feature block so the backbone can adapt; returns #trainable tensors."""
    n = 0
    if arch == "mobilenet_v2":
        for p in net.features[-1].parameters():
            p.requires_grad = True
            n += 1
    else:
        for name, p in net.named_parameters():
            if name.startswith(("layer4", "fc.")):
                p.requires_grad = True
                n += 1
    return n


def count_parameters(net) -> int:
    return sum(p.numel() for p in net.parameters())


def trainable_parameters(net) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
