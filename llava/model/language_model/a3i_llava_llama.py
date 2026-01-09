#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
import os
from typing import List, Optional, Tuple, Union
import math
import json
import torch
import torch.nn as nn
from tqdm import tqdm

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from transformers.cache_utils import Cache, DynamicCache, logging

from .predictor import VisionPredictor, TextPredictor
from .a3i_modeling_llama import LlamaModel, LlamaForCausalLM, _make_causal_mask
from ..a3i_llava_arch import LlavaMetaModel, LlavaMetaForCausalLM

class A3ILlavaConfig(LlamaConfig):
    model_type = "a3i_llava_llama"

class A3ILlamaDecoderLayer(nn.Module):
    def __init__(
            self,
            layer,
            input_dim=4096,
            d_model=512,
            proj_dim=64,
            lambda_i=0.5,
            lambda_t=0.3,
            layer_cka=0.0,
            enable=False,
            R=None
    ):
        super().__init__()
        # self.layer = layer

        # layer properties
        self.hidden_size = layer.hidden_size
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm

        # child modules
        self.image_predictor = VisionPredictor(input_dim=input_dim, d_model=d_model)
        self.text_predictor = TextPredictor(input_dim=input_dim, d_model=d_model)

        # cka params
        self.proj_dim = proj_dim
        self.layer_cka = layer_cka
        self.lambda_i = lambda_i
        self.lambda_t = lambda_t

        # random projection matrix
        if R is None:
            R = torch.randn(input_dim, proj_dim) / math.sqrt(proj_dim)
        self.register_buffer("proj", R, persistent=False)

        self.enable = enable

        # ---------- cache: projected tokens ----------
        self.register_buffer("vis_sum", torch.zeros(proj_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("txt_sum", torch.zeros(proj_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("vis_gram_sum", torch.zeros(proj_dim, proj_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("txt_gram_sum", torch.zeros(proj_dim, proj_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("vis_count", torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer("txt_count", torch.tensor(0, dtype=torch.long), persistent=False)

    def _reset_cache(self):
        device = self.proj.device
        self.vis_sum = torch.zeros(self.proj_dim, dtype=torch.float32, device=device)
        self.txt_sum = torch.zeros(self.proj_dim, dtype=torch.float32, device=device)
        self.vis_gram_sum = torch.zeros(self.proj_dim, self.proj_dim, dtype=torch.float32, device=device)
        self.txt_gram_sum = torch.zeros(self.proj_dim, self.proj_dim, dtype=torch.float32, device=device)
        self.vis_count = torch.tensor(0, dtype=torch.long, device=device)
        self.txt_count = torch.tensor(0, dtype=torch.long, device=device)

    @torch.no_grad()
    def _debiased_dot_product_cka(self, eps=1e-5) -> torch.Tensor:
        n_vis = self.vis_count.item()
        n_txt = self.txt_count.item()

        if n_vis < 2 or n_txt < 2:
            return torch.tensor(1e-8, device=self.proj.device, dtype=self.proj.dtype)

        s_x = self.vis_gram_sum - (1 / n_vis) * torch.outer(self.vis_sum, self.vis_sum)
        s_y = self.txt_gram_sum - (1 / n_txt) * torch.outer(self.txt_sum, self.txt_sum)

        numerator = torch.trace(s_x @ s_y)
        denominator_x_sq = torch.trace(s_x @ s_x)
        denominator_y_sq = torch.trace(s_y @ s_y)

        if denominator_x_sq <= eps or denominator_y_sq <= eps:
            cka_value = torch.tensor(0.0, device=s_x.device)
        else:
            denominator = torch.sqrt(denominator_x_sq) * torch.sqrt(denominator_y_sq)
            cka_value = numerator / (denominator + eps)

        return cka_value.to(self.proj.dtype)

    def _update_global_stats(
            self,
            stat_sum: torch.Tensor,
            stat_gram_sum: torch.Tensor,
            stat_count: torch.Tensor,
            new_projected_tokens: torch.Tensor,  # [num_new_tokens, proj_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        num_new_tokens = new_projected_tokens.shape[0]
        if num_new_tokens == 0:
            return stat_sum, stat_gram_sum, stat_count

        # 确保新token与统计量在同一设备和数据类型上进行累加
        new_projected_tokens_typed = new_projected_tokens.to(device=stat_sum.device, dtype=stat_sum.dtype)

        stat_sum += new_projected_tokens_typed.sum(dim=0)

        stat_gram_sum += new_projected_tokens_typed.T @ new_projected_tokens_typed
        stat_count += num_new_tokens  # stat_count 是 torch.Tensor
        return stat_sum, stat_gram_sum, stat_count

    @torch.no_grad()
    def _running_mean_var(
            self,
            stat_sum: torch.Tensor,
            stat_gram_sum: torch.Tensor,
            stat_count: torch.Tensor,
            eps: float = 1e-5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 返回: (mu, var_diag) in proj space
        n = int(stat_count.item())
        d = self.proj_dim
        device = stat_sum.device
        dtype = stat_sum.dtype

        if n < 2:
            # decode 前几步或冷启动：零均值、单位方差
            return torch.zeros(d, device=device, dtype=dtype), torch.ones(d, device=device, dtype=dtype)

        mu = stat_sum / max(n, 1)
        # E[yy^T] = gram_sum / n；Var = diag(E[yy^T]) - mu^2
        e_yy = stat_gram_sum / n
        var = torch.diag(e_yy) - mu * mu
        var = torch.clamp(var, min=eps)
        return mu, var

    @torch.no_grad()
    def compute_cka_mask(self, hidden_states, image_tokens, text_tokens, keep_mask, last_layer_attention, eps=1e-5):
        bsz, seq, hidden = hidden_states.shape

        # print(hidden_states.shape, image_tokens.shape, text_tokens.shape, hidden_states.dtype, self.proj.dtype)

        # ------------- view/flatten -------------
        hidden_states = hidden_states.view(bsz * seq, hidden)
        keep_mask = keep_mask.view(bsz * seq)

        image_tokens = (image_tokens.bool() & keep_mask.bool()).view(bsz * seq)
        text_tokens = (text_tokens.bool() & keep_mask.bool()).view(bsz * seq)

        image_hidden_states = hidden_states[image_tokens]  # [b*s, h]
        text_hidden_states = hidden_states[text_tokens]  # [b*s, h]

        # ------------- update ckas -------------
        if image_hidden_states.numel() > 0:
            vis_proj = image_hidden_states.float() @ self.proj.float()
            self.vis_sum, self.vis_gram_sum, self.vis_count = self._update_global_stats(
                self.vis_sum, self.vis_gram_sum, self.vis_count, vis_proj
            )

        if text_hidden_states.numel() > 0:
            text_proj = text_hidden_states.float() @ self.proj.float()
            self.txt_sum, self.txt_gram_sum, self.txt_count = self._update_global_stats(
                self.txt_sum, self.txt_gram_sum, self.txt_count, text_proj
            )

        cka_val = self._debiased_dot_product_cka(eps=eps)
        cka_val = 0.5 * self.layer_cka + 0.5 * cka_val
        # print(f"current cka value = {cka_val}")

        # ------------- update masks -------------

        scores_image = None
        scores_text = None

        # 历史文本分布的 mu/var（投影空间）
        mu_text_proj, var_text_proj = self._running_mean_var(self.txt_sum, self.txt_gram_sum, self.txt_count, eps=eps)

        # print("mu_text_proj=", mu_text_proj)
        # print("var_text_proj=", var_text_proj)

        # 少量 shrink，数值更稳
        if self.txt_count.item() >= 2:
            shrink = 0.1
            var_text_proj = (1.0 - shrink) * var_text_proj + shrink * var_text_proj.mean()

        def normalize_scores(scores: torch.Tensor,
                             pct: float = 0.99,
                             gamma: float = 1.0,
                             ) -> torch.Tensor:

            scores = scores.to(torch.float32)
            clip_min = torch.quantile(scores, 1.0 - pct)
            clip_max = torch.quantile(scores, pct)
            clipped = torch.clamp(scores, clip_min, clip_max)

            # 2. 零一归一化
            clipped_norm = (clipped - clipped.min()) / (clipped.max() - clipped.min())

            # 3. Gamma 校正
            gamma_correct = torch.pow(clipped_norm, gamma)

            return gamma_correct

        if image_hidden_states.numel() > 0:
            vis_proj = (image_hidden_states.float() @ self.proj.float())
            diff_vis = vis_proj - mu_text_proj.unsqueeze(0)

            scores_image_align = (diff_vis * diff_vis / var_text_proj.unsqueeze(0)).mean(dim=-1)

            # print("scores_image=", scores_image.shape, scores_image.max(), scores_image.min(), scores_image.mean())

            scores_image_last = last_layer_attention.mean(dim=1)[0][-1][image_tokens]
            scores_image_self = last_layer_attention.mean(dim=1)[0][image_tokens][:, image_tokens].mean(
                dim=0)
            scores_image_cross = last_layer_attention.mean(dim=1)[0][text_tokens][:, image_tokens].mean(
                dim=0)

            scores_image_align = normalize_scores(-scores_image_align)
            scores_image_self = normalize_scores(scores_image_self)
            scores_image_cross = normalize_scores(scores_image_cross)
            scores_image_last = normalize_scores(scores_image_last)

            # scores_image = scores_image_last
            # scores_image = scores_image_align
            scores_image = 1.0 * scores_image_align + 4.0 * scores_image_self + 5.0 * scores_image_cross

        if text_hidden_states.numel() > 0:
            txt_proj = (text_hidden_states.float() @ self.proj.float())  # [M_t, D]
            diff_txt = txt_proj - mu_text_proj.unsqueeze(0)
            scores_text = (diff_txt * diff_txt / var_text_proj.unsqueeze(0)).mean(dim=-1)

            # print(scores_text.shape, scores_text.cpu().tolist())
            # print("scores_text=", scores_text.shape, scores_text.max(), scores_text.min(), scores_text.mean())

            def chi2_icdf_wilson(p, df, clamp_min=1e-12):
                """
                Wilson–Hilferty 近似的卡方分位数（ICDF）。
                p: 分位数 (0,1)
                df: 自由度 > 0（可标量或张量）
                返回: 与 p/df 广播后的张量
                """
                p = torch.as_tensor(p, dtype=torch.float64)
                df = torch.as_tensor(df, dtype=torch.float64, device=p.device)
                p = torch.clamp(p, torch.finfo(p.dtype).eps, 1 - torch.finfo(p.dtype).eps)

                z = torch.sqrt(torch.tensor(2.0, dtype=p.dtype, device=p.device)) * torch.erfinv(2.0 * p - 1.0)

                a = 1.0 - 2.0 / (9.0 * df)
                b = torch.sqrt(2.0 / (9.0 * df))
                t = a + b * z
                t = torch.clamp(t, min=clamp_min)  # 确保正数
                x = df * t ** 3
                return x.to(dtype=torch.float32)

            alpha = 0.01
            df = float(self.proj_dim)
            thr_sum = chi2_icdf_wilson(1 - alpha, df)  # 标量 tensor，CPU 即可

            # print("thr_sum=", thr_sum)
            # print("thr_mask=", scores_text >= thr_sum)

        cka_mask = torch.zeros(bsz * seq, dtype=hidden_states.dtype, device=hidden_states.device)

        if scores_image is not None:
            # image_threshold = self.lambda_i * torch.sqrt(torch.clamp(1.0 - cka_val, min=0.0) + eps)
            # keep_ratio = torch.clamp_(4 * cka_val, 0.2, 0.8)
            # keep_ratio = 0.25
            # keep_ratio = 0.50
            # N = image_tokens.sum()
            # K = int(N * keep_ratio)
            #
            # image_mask = torch.zeros_like(scores_image, dtype=hidden_states.dtype, device=hidden_states.device)
            # topk_tokens, token_k_token_index = torch.topk(scores_image, k=K)
            # image_mask[token_k_token_index] = 1
            # cka_mask[image_tokens] = image_mask
            # print("image_tokens = ", N, "retrain_tokens=", image_mask.sum())

            keep_ratio = 0.25
            N = image_tokens.sum()
            K = int(N * keep_ratio)

            image_mask = torch.zeros_like(scores_image, dtype=hidden_states.dtype, device=hidden_states.device)
            topk_tokens, token_k_token_index = torch.topk(scores_image, k=K)
            image_mask[token_k_token_index] = 1

            # keep_ratio = 0.25
            # N = image_tokens.sum()
            # K = int(N * keep_ratio)
            # image_mask_attn = torch.zeros_like(scores_image_cross, dtype=hidden_states.dtype,
            #                                    device=hidden_states.device)
            # topk_tokens, token_k_token_index = torch.topk(scores_image_cross, k=K)
            # image_mask_attn[token_k_token_index] = 1
            #
            # image_mask = (image_mask.bool() & image_mask_attn.bool()).to(cka_mask.dtype)

            cka_mask[image_tokens] = image_mask

        if scores_text is not None:
            keep_ratio = 1.0
            N = text_tokens.sum()
            K = math.ceil(N * keep_ratio)

            text_masks = torch.zeros_like(scores_text, dtype=hidden_states.dtype, device=hidden_states.device)
            topk_tokens, token_k_token_index = torch.topk(-scores_text, k=K)
            text_masks[token_k_token_index] = 1
            cka_mask[text_tokens] = text_masks

            # text_threshold = self.lambda_t * (torch.clamp(1.0 - cka_val, min=0.0))
            # text_threshold = (cka_val / 50)
            # text_mask = (scores_text > text_threshold).to(dtype=hidden_states.dtype, device=hidden_states.device)
            # cka_mask[text_tokens] = text_mask
            # print("text_tokens = ", scores_text.numel(), "retrain_tokens=", text_mask.sum())

        cka_mask = cka_mask.view(bsz, seq)
        return cka_mask

    def layer_forward(
            self,
            hidden_states: torch.Tensor,
            cka_mask: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states = hidden_states * cka_mask.unsqueeze(-1)

        # training
        if attention_mask is not None:
            ############### Self Attention ###############
            neg_inf = torch.finfo(hidden_states.dtype).min
            additive_mask = (1.0 - cka_mask) * neg_inf  # * torch.finfo(hidden_states.dtype).min  # (B, L)
            additive_mask = additive_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            additive_mask = additive_mask.detach()

            attention_mask = attention_mask + additive_mask

        # hidden_states = hidden_states * (cka_mask.unsqueeze(-1) + 1e-6)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states * cka_mask.unsqueeze(-1)

        ############### Fully Connected ###############
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        hidden_states = hidden_states * cka_mask.unsqueeze(-1)
        hidden_states = self.mlp(hidden_states)

        hidden_states = residual + hidden_states * cka_mask.unsqueeze(-1)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs

    def forward(
            self,
            hidden_states,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            image_tokens=None,
            text_tokens=None,
            keep_mask=None,
            last_layer_attention=None,
            **kwargs
    ):
        input_states = hidden_states
        if self.enable:
            if past_key_value is None or len(past_key_value) == 0:
                self._reset_cache()

            cka_mask = self.compute_cka_mask(hidden_states, image_tokens, text_tokens, keep_mask, last_layer_attention)
            # print(hidden_states.shape, cka_mask.shape, cka_mask.sum())

            keep_mask = (keep_mask * cka_mask).clamp_(0, 1)
            # print(hidden_states.dtype, keep_mask.shape, keep_mask.sum())

            # hidden_states = hidden_states[keep_mask.bool()]
            # hidden_states = hidden_states.unsqueeze(0)
            #
            # print(input_states.shape, hidden_states.shape)

        output = self.layer_forward(
            hidden_states,
            keep_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs
        )

        return output + (keep_mask,)

class A3ILlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = A3ILlavaConfig

    def __init__(self, config: LlamaConfig):
        super(A3ILlavaLlamaModel, self).__init__(config)

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            image_tokens=None,
            text_tokens=None
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        seq_length_with_past = seq_length
        past_key_values_length = 0

        if past_key_values is not None:
            past_key_values_length = past_key_values[0][0].shape[2]
            seq_length_with_past = seq_length_with_past + past_key_values_length

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        # embed positions
        if attention_mask is None:
            attention_mask = torch.ones(
                (batch_size, seq_length_with_past), dtype=torch.bool, device=inputs_embeds.device
            )
        attention_mask = self._prepare_decoder_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        )

        hidden_states = inputs_embeds

        if self.gradient_checkpointing and self.training:
            if use_cache:
                use_cache = False

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        bsz, seq, _ = hidden_states.shape
        keep_mask = torch.ones(bsz, seq, dtype=hidden_states.dtype, device=hidden_states.device)
        # keep_mask.requires_grad = False
        # print("attention_mask=", attention_mask.shape)

        last_layer_attention = None

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            layer_output_attention = (not decoder_layer.enable) or (output_attentions)

            if self.gradient_checkpointing and self.training:
                def create_custom_forward(module):
                    def custom_forward(hidden_states, attention_mask, position_ids, image_tokens, text_tokens,
                                       keep_mask, last_layer_attention):
                        return module(
                            hidden_states,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_value,
                            output_attentions=layer_output_attention,
                            use_cache=use_cache,
                            image_tokens=image_tokens,
                            text_tokens=text_tokens,
                            keep_mask=keep_mask,
                            last_layer_attention=last_layer_attention
                        )

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    attention_mask,
                    position_ids,
                    image_tokens,
                    text_tokens,
                    keep_mask,
                    last_layer_attention
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    # output_attentions=output_attentions,
                    output_attentions=layer_output_attention,
                    use_cache=use_cache,
                    image_tokens=image_tokens,
                    text_tokens=text_tokens,
                    keep_mask=keep_mask,
                    last_layer_attention=last_layer_attention
                )

            hidden_states = layer_outputs[0]

            # if isinstance(decoder_layer, A3ILlamaDecoderLayer):
            keep_mask = layer_outputs[-1]

            if layer_output_attention:
                last_layer_attention = layer_outputs[1]

            if use_cache:
                # next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)
                next_decoder_cache += (layer_outputs[2 if layer_output_attention else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

class A3ILlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = A3ILlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = A3ILlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @staticmethod
    def load_layer_cka(layer_cka_path):
        layer_cka_path = layer_cka_path.split("&")

        layer_cka_list = None

        for path in layer_cka_path:
            with open(path, "r") as file:
                value = json.load(file)
                if layer_cka_list == None:
                    layer_cka_list = value
                else:
                    layer_cka_list += value

        if layer_cka_list is not None:
            layer_cka_list = [value / len(layer_cka_path) for value in layer_cka_list]

        return layer_cka_list

    def apply_layer_with_predictor(
            self,
            input_dim=4096,
            d_model=512,
            proj_dim=64,
            layer_cka_list=None,
            seed=20251114,
            # enable_layers=[2, 15, 30],
            enable_layers=[2, 25],
            torch_dtype=torch.float16,
    ):
        layers = self.model.layers
        device = self.model.device

        # if os.environ["enable_layers"]:
        #     enable_layers = os.environ["enable_layers"]
        #     print(enable_layers)

        if layer_cka_list is None:
            layer_cka_list = [0.0] * len(layers)

        # initialize the random matrix
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        R = torch.randn(input_dim, proj_dim, generator=g) / math.sqrt(proj_dim)
        R = R.to(device).to(torch_dtype)
        # R = R.to(device).to(torch.float32)

        bar_format = "Apply layer with predictor: " + "{l_bar}{bar}{r_bar}"
        for i, layer in tqdm(enumerate(layers), bar_format=bar_format, ncols=100, total=len(layers)):
            enable = i in enable_layers
            new_layer = A3ILlamaDecoderLayer(
                layer=layer, input_dim=input_dim, d_model=d_model,
                proj_dim=proj_dim, layer_cka=layer_cka_list[i],
                enable=enable,
                R=R
            ).to(self.device).to(torch_dtype)
            self.model.layers[i] = new_layer

    def get_model(self):
        return self.model

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            images: Optional[torch.FloatTensor] = None,
            image_sizes: Optional[List[List[int]]] = None,
            return_dict: Optional[bool] = None,
            image_tokens=None,
            text_tokens=None,
            **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
                token_types_padded
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                images,
                image_sizes
            )

            image_tokens = (token_types_padded == 1)
            text_tokens = (token_types_padded == 0)

        if input_ids is not None:
            image_tokens = (input_ids == IMAGE_TOKEN_INDEX)
            text_tokens = (input_ids != IMAGE_TOKEN_INDEX) & (input_ids != IGNORE_INDEX)

        # print(inputs_embeds.shape if inputs_embeds is not None else None,
        #       input_ids.shape if input_ids is not None else None, image_tokens.shape, text_tokens.shape)

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            image_tokens=image_tokens,
            text_tokens=text_tokens
        )

    @torch.no_grad()
    def generate(
            self,
            inputs: Optional[torch.Tensor] = None,
            images: Optional[torch.Tensor] = None,
            image_sizes: Optional[torch.Tensor] = None,
            **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:

        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)

        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
                ,
                token_types_padded
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                image_sizes=image_sizes
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
            b, s, h = inputs_embeds.shape
            token_types_padded = torch.zeros(b, s, device=inputs_embeds.device)

        image_tokens = (token_types_padded == 1)
        text_tokens = (token_types_padded == 0)

        if inputs is not None:
            image_tokens = (inputs == IMAGE_TOKEN_INDEX)
            text_tokens = (inputs != IMAGE_TOKEN_INDEX) & (inputs != IGNORE_INDEX)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            image_tokens=image_tokens,
            text_tokens=text_tokens,
            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs['images'] = images
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs

AutoConfig.register("a3i_llava_llama", A3ILlavaConfig)
AutoModelForCausalLM.register(A3ILlavaConfig, A3ILlavaLlamaForCausalLM)

# def inference_forward(
#         self,
#         hidden_states,
#         cka_mask,
#         attention_mask,
#         position_ids,
#         past_key_value,
#         output_attentions,
#         use_cache,
#         **kwargs
# ):
#     if past_key_value is not None:
#         if isinstance(past_key_value, Cache):
#             past_kv_len = past_key_value.get_seq_length()
#         else:
#             past_kv_len = past_key_value[0].shape[2]
#     else:
#         past_kv_len = 0
#
#     """ 使用 gather/scatter 的前向传播，用于推理 """
#     B, L_q, D = hidden_states.shape
#     residual = hidden_states
#
#     # 1. 识别并收集活跃的 tokens
#     active_mask = cka_mask.bool()  # (B, L_q)
#     num_active_tokens_per_sample = torch.sum(active_mask, dim=1)
#
#     # 如果当前步骤没有活跃 token，则直接返回，不更新任何东西
#     if torch.all(num_active_tokens_per_sample == 0):
#         outputs = (hidden_states,)
#         if output_attentions: outputs += (None,)
#         if use_cache: outputs += (past_key_value,)  # 返回旧的 KV Cache
#         return outputs
#
#     # Gather 活跃 token 的 hidden_states 和 position_ids
#     # 我们需要一个 batch_indices 来配合 active_mask 进行 gather
#     # batch_indices: [[0, 0, 0], [1, 1, 1] ..., [B-1, B-1,B-1]]
#     batch_indices = torch.arange(B, device=hidden_states.device).view(-1, 1).expand(-1, L_q)
#     active_batch_indices = batch_indices[active_mask]  # (N_active,)
#     active_hidden_states = hidden_states[active_mask]  # (N_active, D)
#     active_position_ids = position_ids[active_mask]  # (N_active,)
#
#     # 2. Self-Attention for Active Tokens
#     normed_active_hidden_states = self.input_layernorm(active_hidden_states)
#
#     # 关键：为 Attention 准备输入
#     # 我们需要将 active_hidden_states 重新组织成 (B, L_active_padded, D) 的形式，因为 attention 层需要 batch 维度
#     # 这会引入一些 padding token，但只在活跃 token 之间，计算量仍然远小于原始大小
#
#     # 找出单个样本中最大的活跃 token 数
#     max_active_len = num_active_tokens_per_sample.max().item()
#
#     # 创建填充后的张量
#     padded_hidden_states = torch.zeros(B, max_active_len, D, dtype=normed_active_hidden_states.dtype,
#                                        device=normed_active_hidden_states.device)
#     padded_position_ids = torch.zeros(B, max_active_len, dtype=active_position_ids.dtype,
#                                       device=active_position_ids.device)
#
#     # 创建一个 mask 用于 attention，标记哪些是真实 token，哪些是 padding
#     active_attn_mask = torch.arange(max_active_len, device=hidden_states.device)[None,
#                        :] < num_active_tokens_per_sample[:, None]
#
#     # 使用 advanced indexing 将 active_hidden_states 填充到 padded_hidden_states
#     padded_hidden_states[
#         active_batch_indices, torch.arange(max_active_len, device=hidden_states.device)[None, :].expand(B, -1)[
#             active_attn_mask]] = normed_active_hidden_states
#     padded_position_ids[
#         active_batch_indices, torch.arange(max_active_len, device=hidden_states.device)[None, :].expand(B, -1)[
#             active_attn_mask]] = active_position_ids
#
#     # ====================================================================
#     # 2.1 构建紧凑的 Attention Mask (这是需要修复的部分)
#     # ====================================================================
#     B, max_active_len, D = padded_hidden_states.shape
#
#     # 为 active tokens 之间创建因果 mask (B, 1, max_active_len, max_active_len)
#     # _make_causal_mask 假定没有 past_key_values_length，所以它创建的是一个纯粹的方阵 causal mask
#     causal_mask = _make_causal_mask((B, max_active_len), hidden_states.dtype, hidden_states.device)
#
#     #### 有个问题，这个是不是对于padded token，只是为0，但是没有在attention mask里屏蔽掉？
#
#     # 处理与 KV Cache 的 attention
#     if past_kv_len > 0:
#         # 在 decoding 阶段，原始 attention_mask 包含了对 KV Cache 的可见性信息。
#         # 形状是 (B, 1, L_q, L_kv_total)
#         # 我们只需要它指向 past_kv 的部分
#         # 假设当前 L_q 个 token 都能看到所有 past_kv
#         # 创建一个 (B, 1, max_active_len, past_kv_len) 的全零（即允许 attention）的 mask
#         kv_cache_mask = torch.zeros(
#             (B, 1, max_active_len, past_kv_len),
#             dtype=hidden_states.dtype,
#             device=hidden_states.device
#         )
#
#         # 将两个 mask 拼接起来
#         # kv_cache_mask: (B, 1, max_active_len, past_kv_len)
#         # causal_mask:   (B, 1, max_active_len, max_active_len)
#         compact_attention_mask = torch.cat([kv_cache_mask, causal_mask], dim=-1)
#     else:
#         # 在 prefill 阶段, past_kv_len is 0, 所以 compact_attention_mask 就是 causal_mask
#         compact_attention_mask = causal_mask
#
#     # 现在 compact_attention_mask 的形状是 (B, 1, max_active_len, past_kv_len + max_active_len)
#     # 这正是 LlamaAttention.forward 所期望的 attention_mask 形状
#     # （如果 Query 长度是 max_active_len，Key/Value 总长度是 past_kv_len + max_active_len）
#
#     attn_output, self_attn_weights, present_key_value = self.self_attn(
#         hidden_states=padded_hidden_states,
#         attention_mask=compact_attention_mask,
#         position_ids=padded_position_ids,
#         past_key_value=past_key_value,
#         output_attentions=output_attentions,
#         use_cache=use_cache,
#     )
#
#     # present_key_value 现在包含旧的 cache 和新计算的 active token 的 K/V
#     # 如果 LlamaAttention 实现正确，它的 shape 是 (B, num_heads, L_kv_total, head_dim)
#     # print(attn_output.shape, active_attn_mask.shape)
#     # attn_output_active = attn_output[active_attn_mask.unsqueeze(-1).expand_as(attn_output)].view(-1, D)
#     attn_output_active = attn_output[active_attn_mask]  # (N_active, D)
#
#     # 3. Scatter Attention 结果
#     new_hidden_states = torch.zeros_like(hidden_states)
#     new_hidden_states[active_mask] = attn_output_active
#     hidden_states = residual + new_hidden_states
#
#     # 4. MLP for Active Tokens
#     residual = hidden_states
#
#     # Gather 活跃 token (此时它们已经包含了 attention 的输出)
#     active_hidden_states_for_mlp = hidden_states[active_mask]
#
#     normed_active_mlp_input = self.post_attention_layernorm(active_hidden_states_for_mlp)
#     active_mlp_output = self.mlp(normed_active_mlp_input)
#
#     # Scatter MLP 结果
#     mlp_update = torch.zeros_like(hidden_states)
#     mlp_update[active_mask] = active_mlp_output
#     hidden_states = residual + mlp_update
#
#     outputs = (hidden_states,)
#     if output_attentions: outputs += (self_attn_weights,)
#     if use_cache: outputs += (present_key_value,)
#
#     return outputs
#
#
# def forward(
#         self,
#         hidden_states,
#         attention_mask: Optional[torch.Tensor] = None,
#         position_ids: Optional[torch.LongTensor] = None,
#         past_key_value: Optional[Cache] = None,
#         output_attentions: Optional[bool] = False,
#         use_cache: Optional[bool] = False,
#         image_tokens=None,
#         text_tokens=None,
#         keep_mask=None,
#         **kwargs
# ):
#     # print("A3ILlamaDecoderLayer", hidden_states.shape if hidden_states is not None else None,
#     #       image_tokens.shape, text_tokens.shape)
#
#     # if self.training:
#     if True:
#
#         self._reset_cache()
#         cka_mask = self.compute_cka_mask(hidden_states, image_tokens, text_tokens, keep_mask)
#         # print(hidden_states.shape, cka_mask.shape, cka_mask.sum())
#
#         keep_mask = (keep_mask * cka_mask).clamp_(0, 1)
#         # print(hidden_states.dtype, keep_mask.shape, keep_mask.sum())
#
#         output = self.training_forward(
#             hidden_states,
#             keep_mask,
#             attention_mask=attention_mask,
#             position_ids=position_ids,
#             past_key_value=past_key_value,
#             output_attentions=output_attentions,
#             use_cache=use_cache,
#             **kwargs
#         )
#
#         return output + (keep_mask,)
#     else:
#
#         if past_key_value is not None:
#             if isinstance(past_key_value, Cache):
#                 past_kv_len = past_key_value.get_seq_length()
#             else:
#                 past_kv_len = past_key_value[0].shape[2]
#         else:
#             past_kv_len = 0
#
#         if past_kv_len == 0:
#             self._reset_cache()
#
#         # 计算 cka mask (B, L_q)
#         cka_mask = self.compute_cka_mask(hidden_states, image_tokens, text_tokens)
#         keep_mask = ((keep_mask.bool() & cka_mask.bool()).to(keep_mask.dtype))
#
#         output = self.inference_forward(
#             hidden_states,
#             keep_mask,
#             attention_mask,
#             position_ids,
#             past_key_value,
#             output_attentions,
#             use_cache,
#             **kwargs
#         )
#         return output + (keep_mask,)
#
# def compute_cka_mask(self, hidden_states, image_tokens, text_tokens, keep_mask, eps=1e-5):
#     bsz, seq, hidden = hidden_states.shape
#
#     # print(hidden_states.shape, image_tokens.shape, text_tokens.shape, hidden_states.dtype, self.proj.dtype)
#
#     # view shape
#     hidden_states = hidden_states.view(bsz * seq, hidden)
#     keep_mask = keep_mask.view(bsz * seq)
#
#     # mask tokens
#     image_tokens = image_tokens.bool() & keep_mask.bool()
#     text_tokens = text_tokens.bool() & keep_mask.bool()
#
#     # view size
#     image_tokens = image_tokens.view(bsz * seq)
#     text_tokens = text_tokens.view(bsz * seq)
#
#     image_hidden_states = hidden_states[image_tokens]
#     text_hidden_states = hidden_states[text_tokens]
#
#     if image_hidden_states.numel() > 0:
#         with torch.no_grad():
#             vis_proj = image_hidden_states.float() @ self.proj.float()
#             self.vis_sum, self.vis_gram_sum, self.vis_count = self._update_global_stats(
#                 self.vis_sum, self.vis_gram_sum, self.vis_count, vis_proj
#             )
#
#     if text_hidden_states.numel() > 0:
#         with torch.no_grad():
#             text_proj = text_hidden_states.float() @ self.proj.float()
#             self.txt_sum, self.txt_gram_sum, self.txt_count = self._update_global_stats(
#                 self.txt_sum, self.txt_gram_sum, self.txt_count, text_proj
#             )
#
#     #  incremental update CKA
#     cka_val = self._debiased_dot_product_cka(eps=eps)
#     cka_val = 0.7 * self.layer_cka + 0.3 * cka_val
#     # print(f"current cka value = {cka_val}")
#
#     # image_threshold = self.lambda_i * torch.sqrt(torch.clamp(1.0 - cka_val, min=0.0) + eps)
#     # text_threshold = self.lambda_t * (torch.clamp(1.0 - cka_val, min=0.0))
#
#     text_threshold = torch.sqrt(torch.clamp(cka_val, min=0.0) + eps)
#     image_threshold = (torch.clamp(cka_val, min=0.0))
#
#     # 3. update mask
#     cka_mask = torch.zeros(bsz * seq, 1, dtype=hidden_states.dtype, device=hidden_states.device)
#
#     if image_hidden_states.numel() > 0:
#         image_mask = self.image_predictor(image_hidden_states, image_threshold)
#         image_mask = image_mask.to(hidden_states.dtype).to(hidden_states.device)
#         cka_mask[image_tokens] = image_mask
#
#     if text_hidden_states.numel() > 0:
#         text_mask = self.text_predictor(text_hidden_states, text_threshold)
#         text_mask = text_mask.to(hidden_states.dtype).to(hidden_states.device)
#         cka_mask[text_tokens] = text_mask
#
#     # print(
#     #     f"CKA={cka_val:.4f}, {hidden_states.dtype}, "
#     #     f"{image_threshold:.4f}-{image_mask.shape}-{torch.sum(image_mask)}, "
#     #     f"{text_threshold:.4f}-{text_mask.shape}-{torch.sum(text_mask)}"
#     # )
#
#     cka_mask = cka_mask.view(bsz, seq)
#     return cka_mask
