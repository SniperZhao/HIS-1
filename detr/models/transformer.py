from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class Transformer(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_encoder_layers=6, num_decoder_layers=6,
                 dim_feedforward=2048, dropout=0.1, activation="relu", normalize_before=False):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first=False, norm_first=normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first=False, norm_first=normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)

        self.d_model = d_model
        self.nhead = nhead

    def forward(self, src: torch.Tensor, mask: torch.Tensor, query_embed: torch.Tensor, pos_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standard Transformer forward compatible with PyTorch API.

        - Adds positional encodings to encoder input (src + pos).
        - Uses query embeddings as the decoder target (tgt).
        - Returns a single-layer hs with shape [1, B, Q, C] to match DETR's expectations.
        """
        # flatten NxCxHxW to HWxNxC
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)  # [HW, B, C]
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)  # [HW, B, C]
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)  # [Q, B, C]
        mask = mask.flatten(1)  # [B, HW]

        # Encoder with positional encodings added to src
        memory = self.encoder(src + pos_embed, src_key_padding_mask=mask)  # [HW, B, C]

        # Decoder: use query embeddings as tgt
        tgt = query_embed  # [Q, B, C]
        hs_last = self.decoder(tgt, memory, memory_key_padding_mask=mask)  # [Q, B, C]

        # Return as [num_layers(=1), B, Q, C] and memory as feature map
        hs = hs_last.transpose(0, 1).unsqueeze(0)  # [1, B, Q, C]
        return hs, memory.permute(1, 2, 0).view(bs, c, h, w)
