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
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from tqdm import tqdm

from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput
from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from transformers.cache_utils import Cache, DynamicCache, logging

from .predictor import VisionPredictor, TextPredictor
from .a3i_modeling_llama import LlamaModel, LlamaForCausalLM, _make_causal_mask
from ..a3i_llava_arch import LlavaMetaModel, LlavaMetaForCausalLM

from dataclasses import dataclass

@dataclass
class BaseModelOutputWithCKA(BaseModelOutputWithPast):
    cka_loss_list: List[torch.Tensor] = None

class AlignLlavaConfig(LlamaConfig):
    model_type = "align_llava_llama"

class AlignLlamaDecoderLayer(nn.Module):
    def __init__(
            self,
            layer,
            input_dim=4096,
            d_model=512,
            proj_dim=64,
            lambda_i=0.5,
            lambda_t=0.3,
            layer_cka=0.0,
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

    # --- 新增：batch 内可微 CKA（基于特征协方差） ---
    def _batch_feature_cka(self, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # x: [n_i, hidden], y: [n_t, hidden]（未投影）
        # 在低维随机投影空间计算，数值用 FP32 更稳
        x = x.float() @ self.proj.float()  # [n_i, d]
        y = y.float() @ self.proj.float()  # [n_t, d]

        # 去中心化（按样本维度）
        x = x - x.mean(dim=0, keepdim=True)
        y = y - y.mean(dim=0, keepdim=True)

        # 协方差（特征×特征）
        nx = max(x.shape[0] - 1, 1)
        ny = max(y.shape[0] - 1, 1)
        Sx = (x.t() @ x) / nx  # [d, d]
        Sy = (y.t() @ y) / ny  # [d, d]

        # CKA = tr(Sx Sy) / (||Sx||_F ||Sy||_F)
        num = (Sx * Sy).sum()
        den = torch.sqrt((Sx * Sx).sum() + eps) * torch.sqrt((Sy * Sy).sum() + eps)
        cka = num / (den + eps)
        return cka.clamp(min=0.0, max=1.0)

    def compute_cka_value(self, hidden_states, image_tokens, text_tokens, keep_mask, eps=1e-6):
        # 这里保持原接口名，但实现换成可微分
        bsz, seq, hidden = hidden_states.shape
        flat = hidden_states.view(bsz * seq, hidden)
        km = keep_mask.view(bsz * seq).bool()

        img_mask = (image_tokens.bool().view(bsz * seq)) & km
        txt_mask = (text_tokens.bool().view(bsz * seq)) & km

        x = flat[img_mask]  # [n_i, hidden]
        y = flat[txt_mask]  # [n_t, hidden]

        if x.shape[0] < 2 or y.shape[0] < 2:
            # batch 里没有足够的 image/text token，就不施加对齐惩罚
            return hidden_states.new_zeros(())

        cka_val = self._batch_feature_cka(x, y, eps=eps)

        return cka_val.to(hidden_states.dtype)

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

        cka_values = self.compute_cka_value(hidden_states, image_tokens, text_tokens, keep_mask)
        print(cka_values)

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

        return output + (keep_mask, cka_values)

class AlignLlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = AlignLlavaConfig

    def __init__(self, config: LlamaConfig):
        super(AlignLlavaLlamaModel, self).__init__(config)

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
    ) -> Union[Tuple, BaseModelOutputWithCKA]:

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

        last_layer_attention = None

        cka_loss_list = []

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            layer_output_attention = output_attentions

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
            keep_mask = layer_outputs[-2]
            cka_val = layer_outputs[-1]

            # cka_loss = (1.0 - cka_val)
            cka_loss = cka_val

            cka_loss_list.append(cka_loss)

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
        return BaseModelOutputWithCKA(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            cka_loss_list=cka_loss_list
        )

class AlignLlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = AlignLlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = AlignLlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def apply_layer_with_predictor(
            self,
            input_dim=4096,
            d_model=512,
            proj_dim=64,
            seed=20251114,
            torch_dtype=torch.float16,
    ):
        layers = self.model.layers
        device = self.model.device

        layer_cka_list = [0.0] * len(layers)

        # initialize the random matrix
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        R = torch.randn(input_dim, proj_dim, generator=g) / math.sqrt(proj_dim)
        R = R.to(device).to(torch_dtype)
        # R = R.to(device).to(torch.float32)

        bar_format = "Apply layer with predictor: " + "{l_bar}{bar}{r_bar}"
        for i, layer in tqdm(enumerate(layers), bar_format=bar_format, ncols=100, total=len(layers)):
            new_layer = AlignLlamaDecoderLayer(
                layer=layer, input_dim=input_dim, d_model=d_model,
                proj_dim=proj_dim, layer_cka=layer_cka_list[i],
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

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            image_tokens=image_tokens,
            text_tokens=text_tokens
        )

        hidden_states = outputs[0]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

            cka_loss_list = outputs[-1]
            cka_loss = torch.stack(cka_loss_list)

            loss += cka_loss.mean() * 1.0

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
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

AutoConfig.register("align_llava_llama", AlignLlavaConfig)
AutoModelForCausalLM.register(AlignLlavaConfig, AlignLlavaLlamaForCausalLM)
