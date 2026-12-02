"""Re-ID network: ResNet50 backbone with a new embedding head and a training classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReIDNet(nn.Module):
    """ResNet50 -> global average pool -> Linear(2048, dim) -> BatchNorm -> classifier.

    The triplet loss uses the embedding before BatchNorm and cross entropy uses the classifier
    after it ("BNNeck", Luo et al. 2019). At inference the BatchNorm output is L2-normalized.
    """

    def __init__(self, num_classes: int, dim: int = 512, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # drop avgpool and fc
        self.embed = nn.Linear(2048, dim)
        self.bn = nn.BatchNorm1d(dim)
        self.classifier = nn.Linear(dim, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x: torch.Tensor):
        f = self.backbone(x).mean(dim=(2, 3))
        emb = self.embed(f)
        bn = self.bn(emb)
        if self.training:
            return emb, self.classifier(bn)
        return F.normalize(bn, dim=1)


def build_transforms(size: tuple[int, int], train: bool):
    """Resize + ImageNet normalization; training adds flip, pad-and-crop and random erasing."""
    import torchvision.transforms as T

    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if not train:
        return T.Compose([T.Resize(size), T.ToTensor(), norm])
    return T.Compose([
        T.Resize(size), T.RandomHorizontalFlip(), T.Pad(10), T.RandomCrop(size),
        T.ToTensor(), norm, T.RandomErasing(p=0.5),
    ])
