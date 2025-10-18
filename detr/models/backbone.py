from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
import torchvision


class FrozenBatchNorm2d(torchvision.ops.misc.FrozenBatchNorm2d):
    pass


def _make_backbone(name: str = "resnet50", train_backbone: bool = False, dilation: bool = False) -> Tuple[nn.Module, int]:
    if name == "resnet50":
        backbone = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2, norm_layer=FrozenBatchNorm2d)
        hidden_dim = 2048
    else:
        raise ValueError(f"Unsupported backbone {name}")

    for name_param, parameter in backbone.named_parameters():
        parameter.requires_grad_(train_backbone and ("layer2" in name_param or "layer3" in name_param or "layer4" in name_param))

    if dilation:
        backbone.layer3[0].conv2.stride = (1, 1)
        backbone.layer3[0].downsample[0].stride = (1, 1)
        backbone.layer4[0].conv2.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)

    return_layers = {"layer4": 0}
    backbone = torchvision.models._utils.IntermediateLayerGetter(backbone, return_layers=return_layers)
    num_channels = hidden_dim

    class BackboneWithPos(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = backbone
            self.num_channels = num_channels

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xs = self.body(x)
            return xs["layer4"]

    return BackboneWithPos(), num_channels
