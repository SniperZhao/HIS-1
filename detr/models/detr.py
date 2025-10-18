from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from detr.models.backbone import _make_backbone
from detr.models.position_encoding import PositionEmbeddingSine
from detr.models.transformer import Transformer


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class DETR(nn.Module):
    def __init__(self, num_classes: int, num_queries: int = 100, hidden_dim: int = 256, backbone_name: str = "resnet50"):
        super().__init__()
        self.backbone, num_channels = _make_backbone(backbone_name, train_backbone=False)

        self.input_proj = nn.Conv2d(num_channels, hidden_dim, kernel_size=1)
        self.position_embedding = PositionEmbeddingSine(num_pos_feats=hidden_dim // 2)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.transformer = Transformer(d_model=hidden_dim, nhead=8, num_encoder_layers=6, num_decoder_layers=6)

        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

    def forward(self, images: torch.Tensor, masks: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(images)
        src = self.input_proj(features)
        pos = self.position_embedding(masks)
        hs, _ = self.transformer(src, masks, self.query_embed.weight, pos)
        hs_last = hs[-1]
        outputs_class = self.class_embed(hs_last)
        outputs_bbox = self.bbox_embed(hs_last).sigmoid()
        return {"pred_logits": outputs_class, "pred_boxes": outputs_bbox}
