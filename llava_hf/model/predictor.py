import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.functional import adaptive_avg_pool1d

from torch.nn import TransformerEncoder, TransformerEncoderLayer


class VisionPredictor(nn.Module):
    def __init__(
            self,
            input_dim=4096,
            d_model=512,
            nhead=8,
            dim_feedforward=2048,
            num_layers=2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.num_layers = num_layers

        self.down_mlp = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.d_model),
            nn.GELU(),
        )

        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation='gelu',
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.d_model // 4),
            nn.GELU(),
            nn.Linear(self.d_model // 4, 1),
            # nn.LogSoftmax(dim=-1),
        )

    def forward(self, x, threshold) -> torch.FloatTensor:
        x = self.down_mlp(x)  # [batch_size, seq_len, vit_dim]
        x = self.transformer(x)  # [batch_size, seq_len, vit_dim]
        logits = self.output_mlp(x)  # [batch_size, seq_len, 2]

        mask_prob = torch.sigmoid(logits)

        mask_hard = (mask_prob > threshold).float()
        mask = mask_hard - mask_prob.detach() + mask_prob

        return mask, mask_prob


class TextPredictor(nn.Module):
    def __init__(
            self,
            input_dim=4096,
            d_model=512,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model

        # self.output_mlp = nn.Linear(in_features=input_dim, out_features=1)
        self.output_mlp = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, self.d_model // 4),
            nn.GELU(),
            nn.Linear(self.d_model // 4, 1),
        )

    def forward(self, x, threshold) -> torch.FloatTensor:
        logits = self.output_mlp(x)

        mask_prob = torch.sigmoid(logits)

        mask_hard = (mask_prob > threshold).float()
        mask = mask_hard - mask_prob.detach() + mask_prob

        return mask, mask_prob
