from typing import Tuple

import math
import torch
from torch import nn, Tensor
from torch.nn import TransformerEncoder, TransformerEncoderLayer


# class VisionPredictor(nn.Module):
#     def __init__(
#             self,
#             input_dim=4096,
#             d_model=512,
#             nhead=8,
#             dim_feedforward=2048,
#             num_layers=2,
#     ):
#         super().__init__()
#         self.input_dim = input_dim
#         self.d_model = d_model
#         self.nhead = nhead
#         self.dim_feedforward = dim_feedforward
#         self.num_layers = num_layers
#
#         self.down_mlp = nn.Sequential(
#             nn.LayerNorm(self.input_dim),
#             nn.Linear(self.input_dim, self.d_model),
#             nn.GELU(),
#         )
#
#         encoder_layer = TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=dim_feedforward,
#             activation='gelu',
#             batch_first=True
#         )
#         self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
#
#         self.output_mlp = nn.Sequential(
#             nn.Linear(self.d_model, self.d_model // 2),
#             nn.GELU(),
#             nn.Linear(self.d_model // 2, self.d_model // 4),
#             nn.GELU(),
#             nn.Linear(self.d_model // 4, 1),
#             # nn.LogSoftmax(dim=-1),
#         )
#
#     def forward(self, x, threshold) -> torch.FloatTensor:
#         x = self.down_mlp(x)  # [batch_size, seq_len, vit_dim]
#         x = self.transformer(x)  # [batch_size, seq_len, vit_dim]
#         logits = self.output_mlp(x)  # [batch_size, seq_len, 2]
#
#         mask_prob = torch.sigmoid(logits)
#
#         mask_hard = (mask_prob > threshold).float()
#         mask = mask_hard - mask_prob.detach() + mask_prob
#
#         return mask, mask_prob
#
# class TextPredictor(nn.Module):
#     def __init__(
#             self,
#             input_dim=4096,
#             d_model=512,
#     ):
#         super().__init__()
#         self.input_dim = input_dim
#         self.d_model = d_model
#
#         # self.output_mlp = nn.Linear(in_features=input_dim, out_features=1)
#         self.output_mlp = nn.Sequential(
#             nn.LayerNorm(self.input_dim),
#             nn.Linear(self.input_dim, self.d_model),
#             nn.GELU(),
#             nn.Linear(self.d_model, self.d_model // 2),
#             nn.GELU(),
#             nn.Linear(self.d_model // 2, self.d_model // 4),
#             nn.GELU(),
#             nn.Linear(self.d_model // 4, 1),
#         )
#
#     def forward(self, x, threshold) -> torch.FloatTensor:
#         logits = self.output_mlp(x)
#
#         mask_prob = torch.sigmoid(logits)
#
#         mask_hard = (mask_prob > threshold).float()
#         mask = mask_hard - mask_prob.detach() + mask_prob
#
#         return mask, mask_prob


# --------- 工具：Top-K(按比例) + STE ----------

def ste_topk_mask_from_logits(logits: torch.Tensor, keep_ratio: torch.Tensor, tau: float = 1.0):
    # 归一化 keep_ratio -> 标量，并 clamp 到 [1/N, 1]，避免 K=0

    device, dtype = logits.device, logits.dtype

    logits = logits.reshape(-1)

    N = logits.numel()

    r = torch.tensor(keep_ratio, dtype=dtype, device=device).clamp(1.0 / float(N), 1.0)
    K = int(math.ceil(float(r.item()) * N))  # 至少 1 个

    # print(f"logits={logits.shape}, total={N}, retain={K}")

    with torch.no_grad():
        t = torch.kthvalue(logits, N - K + 1).values
        t = t.to(dtype=logits.dtype, device=logits.device)

    mask_prob = torch.sigmoid((logits - t) / tau)

    mask_hard = (logits >= t).to(logits.dtype)

    mask = mask_hard - mask_prob.detach() + mask_prob  # STE

    mask = mask.unsqueeze(-1)
    mask_prob = mask.unsqueeze(-1)
    return mask, mask_prob


class VisionPredictor(nn.Module):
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
            # nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    # def forward(self, x, threshold):
    #     logits = self.output_mlp(x)
    #     mask_prob = torch.sigmoid(logits)
    #
    #     print(
    #         f"vision predictor cka={threshold}, max_prob={torch.max(mask_prob)}, min_prob={torch.min(mask_prob)}, avg_prob={torch.mean(mask_prob)}")
    #
    #     # mask_hard = (mask_prob > threshold).float()
    #     # mask = mask_hard - mask_prob.detach() + mask_prob
    #     #
    #     # return mask, mask_prob
    #
    #     with torch.no_grad():
    #         thr = threshold.clamp_(1e-6, 1 - 1e-6)
    #         t_logit = torch.log(thr) - torch.log1p(-thr)
    #
    #     mask_hard = (logits > t_logit).float()
    #     mask = mask_hard - mask_prob.detach() + mask_prob
    #     return mask

    def forward(self, x, threshold):
        logits = self.output_mlp(x)
        keep_ratio = torch.clamp(8 * threshold, 0.20, 0.80)

        mask, mask_prob = ste_topk_mask_from_logits(logits, keep_ratio)
        print(f"vision predictor cka={threshold}, keep_ratio={keep_ratio}, keep_tokens={mask.sum()}")
        return mask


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
            # nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    # def forward(self, x, threshold):
    #     logits = self.output_mlp(x)
    #     mask_prob = torch.sigmoid(logits)
    #
    #     print(
    #         f"text predictor cka={threshold}, max_prob={torch.max(mask_prob)}, min_prob={torch.min(mask_prob)}, avg_prob={torch.mean(mask_prob)}")
    #
    #     # mask_hard = (mask_prob > threshold).float()
    #     # mask = mask_hard - mask_prob.detach() + mask_prob
    #     #
    #     # return mask, mask_prob
    #
    #     with torch.no_grad():
    #         # clamp 防止 0/1 溢出
    #         thr = threshold.clamp_(1e-6, 1 - 1e-6)
    #         t_logit = torch.log(thr) - torch.log1p(-thr)
    #
    #     mask_hard = (logits > t_logit).float()
    #     mask = mask_hard - mask_prob.detach() + mask_prob
    #
    #     return mask

    def forward(self, x, threshold):
        logits = self.output_mlp(x)

        # threshold = torch.nan_to_num(threshold, nan=1.0, posinf=1.0, neginf=1.0)

        keep_ratio = torch.clamp(4 * threshold, 0.20, 0.95)

        mask, mask_prob = ste_topk_mask_from_logits(logits, keep_ratio)
        print(f"text predictor cka={threshold}, keep_ratio={keep_ratio}, keep_tokens={mask.sum()}")
        return mask
