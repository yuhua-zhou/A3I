from transformers.models.llama.modeling_llama import LlamaModel, LlamaForCausalLM
from transformers.models.llava.modeling_llava import LlavaForConditionalGeneration, LlavaCausalLMOutputWithPast, \
    LlavaConfig
from transformers.cache_utils import Cache, DynamicCache, logging
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

logger = logging.get_logger(__name__)
from llava_hf.model.predictor import VisionPredictor, TextPredictor

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LlavaForConditionalGenerationWithPredictor(LlavaForConditionalGeneration):
    def __init__(self, config: LlavaConfig):
        super().__init__(config)
        self.language_model = LlamaForCausalLMWithPredictor(config.text_config)

    def apply_layer_with_predictor(
            self,
            input_dim=4096,
            d_model=512,
            cka_size=24,
            proj_dim=64,
            max_tokens=96,
            layer_cka_list=None
    ):
        layers = self.language_model.model.layers

        if layer_cka_list is None:
            layer_cka_list = [0.0] * len(layers)

        from tqdm import tqdm
        bar_format = "apply layer with predictor: " + "{l_bar}{bar}{r_bar}"
        for i, layer in tqdm(enumerate(layers), bar_format=bar_format, ncols=100, total=len(layers)):
            new_layer = LlamaDecoderLayerWithPredictor(
                layer, input_dim=input_dim, d_model=d_model, cka_size=cka_size, proj_dim=proj_dim,
                max_tokens=max_tokens, layer_cka=layer_cka_list[i]
            ).to(self.language_model.device)

            self.language_model.model.layers[i] = new_layer

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            pixel_values: torch.FloatTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            vision_feature_layer: Optional[int] = None,
            vision_feature_select_strategy: Optional[str] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            num_logits_to_keep: int = 0,
    ) -> Union[Tuple, LlavaCausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        vision_feature_layer = (
            vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
        )
        vision_feature_select_strategy = (
            vision_feature_select_strategy
            if vision_feature_select_strategy is not None
            else self.config.vision_feature_select_strategy
        )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both pixel_values and inputs_embeds at the same time, and must specify either one"
            )

        legacy_processing = False
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

            # if the number of image tokens is more than image embeddings seq length, then prob we expanded it in processing
            # not very reliable, but we don't expect one to actually pass 500+ images for one prompt
            # In case we're in decoding stage, legacy behavior is checked by presence of pixel values even if use_cache=True
            legacy_processing = (
                                        (input_ids == self.config.image_token_index).sum(
                                            1).max() < self.config.image_seq_length
                                ) or (input_ids.shape[-1] == 1 and pixel_values is not None)

        image_features = None
        if pixel_values is not None:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                vision_feature_layer=vision_feature_layer,
                vision_feature_select_strategy=vision_feature_select_strategy,
            )

        if legacy_processing:
            logger.warning_once(
                "Expanding inputs for image tokens in LLaVa should be done in processing. "
                "Please add `patch_size` and `vision_feature_select_strategy` to the model's processing config or set directly "
                "with `processor.patch_size = {{patch_size}}` and processor.vision_feature_select_strategy = {{vision_feature_select_strategy}}`. "
                "Using processors without these attributes in the config is deprecated and will throw an error in v4.47."
            )
            # prefill stage vs decoding stage (legacy behavior copied)
            if input_ids.shape[1] != 1:
                inputs_embeds, attention_mask, labels, position_ids = self._merge_input_ids_with_image_features(
                    image_features, inputs_embeds, input_ids, attention_mask, labels
                )
                cache_position = torch.arange(attention_mask.shape[1], device=attention_mask.device)
            else:
                # Retrieve the first layer to inspect the logits and mask out the hidden states
                # that are set to 0
                first_layer_past_key_value = past_key_values[0][0][:, :, :, 0]

                # Sum all dimensions of head_dim (-2) to avoid random errors such as: https://github.com/huggingface/transformers/pull/28032#issuecomment-1863691941
                batch_index, non_attended_tokens = torch.where(first_layer_past_key_value.float().sum(-2) == 0)

                # Get the target length
                target_length = input_ids.shape[1]
                past_length = first_layer_past_key_value.shape[-1]

                extended_attention_mask = torch.ones(
                    (attention_mask.shape[0], past_length),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )

                # Filter out only the tokens that can be un-attended, this can happen
                # if one uses Llava + Fused modules where the cache on the
                # first iteration is already big enough, or if one passes custom cache
                valid_indices = non_attended_tokens < extended_attention_mask.size(-1)
                new_batch_index = batch_index[valid_indices]
                new_non_attended_tokens = non_attended_tokens[valid_indices]

                # Zero-out the places where we don't need to attend
                extended_attention_mask[new_batch_index, new_non_attended_tokens] = 0

                attention_mask = torch.cat((extended_attention_mask, attention_mask[:, -target_length:]), dim=1)
                position_ids = torch.sum(attention_mask, dim=1).unsqueeze(-1) - 1
                cache_position = torch.arange(attention_mask.shape[1], device=attention_mask.device)[-target_length:]

        # TODO: @raushan retain only the new behavior after v4.47
        elif image_features is not None:
            n_image_tokens = (input_ids == self.config.image_token_index).sum().item()
            n_image_features = image_features.shape[0] * image_features.shape[1]

            if n_image_tokens != n_image_features:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                )
            special_image_mask = (
                (input_ids == self.config.image_token_index)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        image_tokens = input_ids == self.config.image_token_index
        # image_tokens = image_tokens.unsqueeze(2)
        text_tokens = input_ids != self.config.image_token_index
        # text_tokens = text_tokens.unsqueeze(2)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            num_logits_to_keep=num_logits_to_keep,
            image_tokens=image_tokens,
            text_tokens=text_tokens,
        )

        logits = outputs[0]

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            if attention_mask is not None:
                # we use the input attention mask to shift the logits and labels, because it is 2D.
                # we also crop attn mask in case it is longer, which happens in PrefixTuning with peft
                shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1):].to(logits.device)
                shift_logits = logits[..., :-1, :][shift_attention_mask.to(logits.device) != 0].contiguous()
                shift_labels = labels[..., 1:][shift_attention_mask.to(labels.device) != 0].contiguous()
            else:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1).to(shift_logits.device)
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return LlavaCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )


class LlamaForCausalLMWithPredictor(LlamaForCausalLM):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModelWithPredictor(config)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            num_logits_to_keep: int = 0,
            image_tokens: Optional[torch.LongTensor] = None,
            text_tokens: Optional[torch.LongTensor] = None,
            **loss_kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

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
            cache_position=cache_position,
            image_tokens=image_tokens,
            text_tokens=text_tokens
        )

        hidden_states = outputs[0]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
            logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **loss_kwargs)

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


class LlamaModelWithPredictor(LlamaModel):
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            image_tokens: Optional[torch.LongTensor] = None,
            text_tokens: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You cannot specify both input_ids and inputs_embeds at the same time, and must specify either one"
            )

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        return_legacy_cache = False
        if (
                use_cache and not isinstance(past_key_values, Cache) and not self.training
        ):  # kept for BC (non `Cache` `past_key_values` inputs)
            return_legacy_cache = True
            past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            logger.warning_once(
                "We detected that you are passing `past_key_values` as a tuple and this is deprecated and will be removed in v4.43. "
                "Please use an appropriate `Cache` class (https://huggingface.co/docs/transformers/v4.41.3/en/internal/generation_utils#transformers.Cache)"
            )

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = self._update_causal_mask(
            attention_mask, inputs_embeds, cache_position, past_key_values, output_attentions
        )
        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    causal_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                    image_tokens,
                    text_tokens
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states=hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    image_tokens=image_tokens,
                    text_tokens=text_tokens
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if return_legacy_cache:
            next_cache = next_cache.to_legacy_cache()

        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class LlamaDecoderLayerWithPredictor(nn.Module):
    def __init__(
            self,
            layer,
            input_dim=4096,
            d_model=512,
            cka_size=24,
            proj_dim=64,
            max_tokens=96,
            lambda_i=0.4,
            lambda_t=0.2,
            layer_cka=0.0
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
        self.cka_size = cka_size
        self.proj_dim = proj_dim
        self.max_tokens = max_tokens
        self.layer_cka = layer_cka
        self.lambda_i = lambda_i
        self.lambda_t = lambda_t

        # random projection matrix
        R = torch.randn(input_dim, proj_dim) / math.sqrt(proj_dim)
        self.register_buffer("proj", R, persistent=False)

        # ---------- cache: projected tokens ----------
        self.register_buffer("vis_sum", torch.zeros(proj_dim), persistent=False)
        self.register_buffer("txt_sum", torch.zeros(proj_dim), persistent=False)
        self.register_buffer("vis_gram_sum", torch.zeros(proj_dim, proj_dim), persistent=False)
        self.register_buffer("txt_gram_sum", torch.zeros(proj_dim, proj_dim), persistent=False)
        self.register_buffer("vis_count", torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer("txt_count", torch.tensor(0, dtype=torch.long), persistent=False)

    def _reset_cache(self):
        device = self.proj.device
        self.vis_sum = torch.zeros(self.proj_dim, device=device)
        self.txt_sum = torch.zeros(self.proj_dim, device=device)
        self.vis_gram_sum = torch.zeros(self.proj_dim, self.proj_dim, device=device)
        self.txt_gram_sum = torch.zeros(self.proj_dim, self.proj_dim, device=device)
        self.vis_count = torch.tensor(0, dtype=torch.long, device=device)
        self.txt_count = torch.tensor(0, dtype=torch.long, device=device)

    def _debiased_doct_product_cka(self, eps=1e-5) -> torch.Tensor:
        n_vis = self.vis_count.item()
        n_txt = self.txt_count.item()

        if n_vis < 2 or n_txt < 2:
            return torch.tensor(0.0, device=self.proj.device, dtype=self.proj.dtype)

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

    def compute_cka_mask(self, hidden_states, image_tokens, text_tokens, eps=1e-5):
        bsz, seq, hidden = hidden_states.shape

        # view shape
        hidden_states = hidden_states.view(bsz * seq, hidden)
        image_tokens = image_tokens.view(bsz * seq)
        text_tokens = text_tokens.view(bsz * seq)

        # find image / text hidden states
        image_idx = torch.where(image_tokens)
        text_idx = torch.where(text_tokens)
        image_hidden_states = hidden_states[image_idx]
        text_hidden_states = hidden_states[text_idx]

        vis_proj = image_hidden_states @ self.proj
        text_proj = text_hidden_states @ self.proj
        self.vis_sum, self.vis_gram_sum, self.vis_count = self._update_global_stats(
            self.vis_sum, self.vis_gram_sum, self.vis_count, vis_proj
        )
        self.txt_sum, self.txt_gram_sum, self.txt_count = self._update_global_stats(
            self.txt_sum, self.txt_gram_sum, self.txt_count, text_proj
        )

        #  incremental update CKA
        cka_val = self._debiased_doct_product_cka(eps=eps)
        cka_val += self.layer_cka

        image_threshold = self.lambda_i * torch.sqrt(torch.clamp(1 - cka_val, min=0.0) + eps)
        text_threshold = self.lambda_t * (torch.clamp(1 - cka_val, min=0.0))

        # 3. update mask
        image_mask, image_mask_prob = self.image_predictor(image_hidden_states, image_threshold)
        image_mask = image_mask.to(hidden_states.dtype).to(hidden_states.device)
        text_mask, text_mask_prob = self.text_predictor(text_hidden_states, text_threshold)
        text_mask = text_mask.to(hidden_states.dtype).to(hidden_states.device)

        # print(
        #     f"CKA={cka_val:.4f}, {hidden_states.dtype}, "
        #     f"{image_threshold:.4f}-{image_mask.shape}-{torch.sum(image_mask)}, "
        #     f"{text_threshold:.4f}-{text_mask.shape}-{torch.sum(text_mask)}"
        # )

        # cka_mask = torch.zeros_like(hidden_states)
        cka_mask = torch.zeros(bsz * seq, 1, dtype=hidden_states.dtype, device=hidden_states.device)
        cka_mask[image_idx] = image_mask
        cka_mask[text_idx] = text_mask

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
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
            **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # eval
        # if attention_mask is None:
        #     B, L, _ = hidden_states.shape
        #     past_len = past_key_value.get_seq_length(self.self_attn.layer_idx) \
        #         if (use_cache and past_key_value is not None) else 0
        #
        #     # 自己构建下三角mask
        #     attn_bias = torch.zeros(B, past_len + L, dtype=additive_mask.dtype, device=additive_mask.device)
        #     temp_mask = torch.ones(B, past_len + L, dtype=torch.bool, device=additive_mask.device).tril(diagonal=0)
        #     attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        #
        #     attention_mask = attn_bias.unsqueeze(1).unsqueeze(2)
        #     attention_mask[:, :, :, past_len:] = additive_mask

        # training
        if attention_mask is not None:
            ############### Self Attention ###############
            additive_mask = (1.0 - cka_mask) * (-1e4)  # * torch.finfo(hidden_states.dtype).min  # (B, L)
            additive_mask = additive_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            additive_mask = additive_mask.detach()

            attention_mask = attention_mask + additive_mask

        hidden_states = hidden_states * (cka_mask.unsqueeze(-1) + 1e-6)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        ############### Fully Connected ###############
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = hidden_states * (cka_mask.unsqueeze(-1) + 1e-6)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs

    def forward(
            self,
            hidden_states,
            image_tokens,
            text_tokens,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
            **kwargs
    ):
        if self.training:
            self._reset_cache()

        # print(
        #     f"attention_mask={attention_mask.shape if attention_mask is not None else None}",
        #     f"position_ids={position_ids.shape if position_ids is not None else None}",
        #     f"cache_position={cache_position.shape if cache_position is not None else None}",
        #     f"position_embeddings={position_embeddings[0].shape, position_embeddings[1].shape if position_embeddings is not None else None}",
        # )

        cka_mask = self.compute_cka_mask(hidden_states, image_tokens, text_tokens)
        return self.layer_forward(
            hidden_states,
            cka_mask,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs
        )
        # else:  # 暂时还没实现output attention这个
        #     bsz, seq, hidden = hidden_states.shape
        #
        #     cka_mask = self.compute_cka_mask(hidden_states, image_tokens, text_tokens)
        #     results = torch.zeros_like(hidden_states, dtype=hidden_states.dtype, device=hidden_states.device)
        #
        #     for i in range(bsz):
        #         selected_idx = cka_mask[i].bool()
        #
        #         # mask
        #         selected_cka_mask = cka_mask[i][selected_idx].unsqueeze(0)
        #         selected_hidden_states = hidden_states[i][selected_idx].unsqueeze(0)
        #
        #         # only consider selected tokens
        #         if selected_hidden_states.size(0) <= 0:
        #             continue
        #
        #         # position id
        #         selected_position_ids = position_ids[i][selected_idx].unsqueeze(0) if position_ids is not None else None
        #         selected_cache_position = cache_position[selected_idx] if cache_position is not None else None
        #
        #         # position embeddings
        #         if position_embeddings is not None:
        #             (cos, sin) = position_embeddings
        #             selected_cos = cos[i][selected_idx].unsqueeze(0)
        #             selected_sin = sin[i][selected_idx].unsqueeze(0)
        #             selected_position_embeddings = (selected_cos, selected_sin)
        #         else:
        #             selected_position_embeddings = None
        #
        #         processed_result = self.layer_forward(
        #             hidden_states=selected_hidden_states,
        #             cka_mask=selected_cka_mask,
        #             attention_mask=attention_mask,
        #             position_ids=selected_position_ids,
        #             cache_position=selected_cache_position,
        #             past_key_value=past_key_value,
        #             output_attentions=output_attentions,
        #             use_cache=use_cache,
        #             position_embeddings=selected_position_embeddings,
        #             **kwargs
        #         )
        #
        #         results[i][selected_idx] = processed_result[0][0]
        #         results[i][~selected_idx] = hidden_states[i][~selected_idx]
        #
        #     output = (results, None, None)
        #     return output

# def _reset_cache(self):
#     """ 显式重置缓存 """
#     self.vis_cache = torch.empty(0, self.proj_dim).to(self.vis_cache.device)
#     self.txt_cache = torch.empty(0, self.proj_dim).to(self.txt_cache.device)
#
# def _update_cache(self, cache: torch.Tensor, new: Optional[torch.Tensor]) -> torch.Tensor:
#     """
#     把 new token 追加到 cache，裁剪到 max_tokens
#     """
#
#     if new is None:
#         return cache
#     cache = torch.cat([cache, new], dim=0)
#     return cache[-self.max_tokens:]
#
# # -------- CKA computation with cache --------
# @staticmethod
# def linear_CKA(X, Y, eps=1e-5):
#     original_type = X.dtype
#     X = X.to(torch.float32)
#     Y = Y.to(torch.float32)
#
#     X_centered = X - X.mean(dim=0, keepdim=True)
#     Y_centered = Y - Y.mean(dim=0, keepdim=True)
#
#     K_X = torch.matmul(X_centered, X_centered.T)
#     K_Y = torch.matmul(Y_centered, Y_centered.T)
#
#     numerator = torch.trace(K_X @ K_Y)
#     denominator = torch.sqrt(torch.trace(K_X @ K_X)) * torch.sqrt(torch.trace(K_Y @ K_Y))
#     cka_value = numerator / (denominator + eps)
#
#     return cka_value.to(original_type)
#
# # -------- CKA 计算（带缓存） --------
# def _get_cka(self, vis: torch.Tensor, txt: torch.Tensor) -> float:
#     return self.layer_cka
#     """
#     vis, txt 已是池化并投影后的 [cka_size, proj_dim]
#     把新 token 拼到缓存，超出长度就裁掉最早的
#     """
#
#     vis_proj = vis @ self.proj
#     txt_proj = txt @ self.proj
#
#     # cat & truncate
#     self.vis_cache = self._update_cache(self.vis_cache, vis_proj)
#     self.txt_cache = self._update_cache(self.txt_cache, txt_proj)
#
#     vx = self.vis_cache  # [n, r]
#     ty = self.txt_cache  # [n, r]
#
#     x_pool = adaptive_avg_pool1d(vx.permute(1, 0), output_size=self.cka_size).permute(1, 0)
#     y_pool = adaptive_avg_pool1d(ty.permute(1, 0), output_size=self.cka_size).permute(1, 0)
#
#     cka = self.linear_CKA(x_pool, y_pool)
#     return cka + self.layer_cka
#
# def compute_cka_mask(self, hidden_states, image_tokens, text_tokens, eps=1e-5):
#     bsz, seq, hidden = hidden_states.shape
#
#     # view shape
#     hidden_states = hidden_states.view(bsz * seq, hidden)
#     image_tokens = image_tokens.view(bsz * seq)
#     text_tokens = text_tokens.view(bsz * seq)
#
#     # find image / text hidden states
#     image_idx = torch.where(image_tokens)
#     text_idx = torch.where(text_tokens)
#     image_hidden_states = hidden_states[image_idx]
#     text_hidden_states = hidden_states[text_idx]
#
#     #  incremental update CKA
#     cka_val = self._get_cka(image_hidden_states, text_hidden_states)
#
#     image_threshold = self.lambda_i * torch.sqrt(1 - cka_val + eps)
#     text_threshold = self.lambda_t * (1 - cka_val)
#
#     # 3. update mask
#     image_mask, image_mask_prob = self.image_predictor(image_hidden_states, image_threshold)
#     image_mask = image_mask.to(hidden_states.dtype).to(hidden_states.device)
#     text_mask, text_mask_prob = self.text_predictor(text_hidden_states, text_threshold)
#     text_mask = text_mask.to(hidden_states.dtype).to(hidden_states.device)
#
#     # print(
#     #     f"CKA={cka_val:.4f}, {hidden_states.dtype}, "
#     #     f"{image_threshold:.4f}-{image_mask.shape}-{torch.sum(image_mask)}, "
#     #     f"{text_threshold:.4f}-{text_mask.shape}-{torch.sum(text_mask)}"
#     # )
#
#     # cka_mask = torch.zeros_like(hidden_states)
#     cka_mask = torch.zeros(bsz * seq, 1, dtype=hidden_states.dtype, device=hidden_states.device)
#     cka_mask[image_idx] = image_mask
#     cka_mask[text_idx] = text_mask
#
#     cka_mask = cka_mask.view(bsz, seq)
#     return cka_mask
