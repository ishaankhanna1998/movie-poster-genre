"""Pretrained CNN with a new output layer for genre classification."""
import torch.nn as nn
from torchvision import models

ARCHS = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}


def build_model(num_classes: int, arch: str = "resnet50", pretrained: bool = True, dropout: float = 0.3):
    """ImageNet-pretrained ResNet with its 1,000-class layer replaced by one output per genre."""
    fn, weights = ARCHS[arch]
    model = fn(weights=weights if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


def set_backbone_trainable(model, trainable: bool):
    """Freeze or unfreeze every layer except the new output layer (`fc`)."""
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = trainable
