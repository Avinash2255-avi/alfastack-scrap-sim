import torch
import torch.nn as nn
from torchvision.models import resnet18, mobilenet_v3_small


def create_model(model_name: str, num_classes: int, pretrained: bool = True):
    model_name = model_name.lower()
    if model_name == "resnet18":
        m = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)
        return m
    elif model_name == "mobilenet_v3_small":
        m = mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
        in_features = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)
        return m
    else:
        raise ValueError(
            f"Unsupported model_name: {model_name}. Use resnet18 or mobilenet_v3_small."
        )
