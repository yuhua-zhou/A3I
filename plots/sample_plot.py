import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import cv2
import argparse
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from typing import Optional
import matplotlib.cm as cm
import torch.nn.functional as F

from llava.model.builder import load_pretrained_model
from llava.constants import *
from llava.mm_utils import tokenizer_image_token

device = "cuda:0" if torch.cuda.is_available() else "cpu"

def parse_args():
    parser = argparse.ArgumentParser(description='Tuning Pruned LLM')
    parser.add_argument('--pretrained', type=str, default="liuhaotian/llava-v1.5-7b",
                        help='base model name')
    # parser.add_argument('--model_name', type=str, default="llava", help='model name')
    # parser.add_argument('--model_base', type=str, default=None, help='model_base')
    parser.add_argument('--model_name', type=str, default="a3i", help='model name')
    parser.add_argument('--model_base', type=str, default="checkpoints/llava-1.5-7b-finetune_a3i/", help='model_base')

    args = parser.parse_args()
    return args

def layer_forward_hook(module, args, kwargs, output, process_tokens):
    hidden_states = args[0]
    keep_mask = kwargs["keep_mask"]
    image_tokens = kwargs["image_tokens"]
    text_tokens = kwargs["text_tokens"]

    image_mask = keep_mask[image_tokens]
    text_mask = keep_mask[text_tokens]

    # print(
    #     hidden_states.shape, keep_mask.sum(), image_mask.sum(), text_mask.sum(),
    # )

    import math
    g = torch.Generator(device="cpu")
    g.manual_seed(42)
    R = torch.randn(4096, 64, generator=g) / math.sqrt(64)

    hidden_states = (hidden_states.cpu().float() @ R).double()
    image_hidden_states = hidden_states[image_tokens.cpu().bool()]
    text_hidden_states = hidden_states[text_tokens.cpu().bool()]

    mu_text = text_hidden_states.mean(dim=0)
    var_text = torch.var(text_hidden_states, dim=0)

    diff_text = text_hidden_states - mu_text
    diff_image = image_hidden_states - mu_text

    scores_image = (diff_image ** 2 / var_text).mean(dim=-1)
    scores_text = (diff_text ** 2 / var_text).mean(dim=-1)

    # print(scores_image.shape, scores_image.max(), scores_image.min(), scores_image.mean())

    process_tokens.append(
        (image_mask, scores_image, image_tokens, text_tokens, image_hidden_states, text_hidden_states)
    )

def load_model(args):
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_name=args.model_name,
        model_path=args.pretrained,
        model_base=args.model_base,
    )
    # model = model.to(device)

    global process_tokens
    process_tokens = []

    for i, layer in enumerate(model.model.layers):
        # if i in [2]:
        # layer.enable = True
        layer.register_forward_hook(partial(layer_forward_hook, process_tokens=process_tokens), with_kwargs=True)

    print("model.training=", model.training)
    return tokenizer, model, image_processor, context_len

def process_input(image_file, prompt, tokenizer, image_processor):
    image = Image.open(image_file).convert('RGB')
    image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values']
    image_tensor = image_tensor.to(device).to(torch.float16)

    input_ids = tokenizer_image_token(
        prompt,
        tokenizer,
        image_token_index=IMAGE_TOKEN_INDEX,
        return_tensors='pt'
    ).unsqueeze(0).to(device)

    return image_tensor, input_ids

@torch.inference_mode()
def generate_response(model, tokenizer, image_tensor, input_ids, max_new_tokens=200):
    global process_tokens

    output = model(
        input_ids=input_ids,
        images=image_tensor,
        output_attentions=True,
        output_hidden_states=True
    )

    return output

    # output_ids = model.generate(
    #     input_ids,
    #     images=image_tensor,
    #     do_sample=True,
    #     temperature=0.2,
    #     max_new_tokens=1,
    #     # max_new_tokens=max_new_tokens,
    #     use_cache=True
    # )
    #
    # global process_tokens
    #
    # output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    # print("output=", output)
    # return output

def avg_cosine_similarity(image_tokens, text_tokens):
    # 归一化 token 向量
    image_norm = F.normalize(image_tokens, p=2, dim=1)  # (len_image, h)
    text_norm = F.normalize(text_tokens, p=2, dim=1)  # (len_text, h)

    # 计算 cosine 相似度矩阵: (len_image, len_text)
    sim_matrix = torch.mm(image_norm, text_norm.t())

    # 对每个 image token 计算与所有 text tokens 的平均相似度
    avg_sim_per_image = sim_matrix.mean(dim=1)  # (len_image,)

    return avg_sim_per_image

# NEW: 工具函数——把 image_processor 的规范化像素反归一化成 0~1 RGB
def unnormalize_clip(pixel_values: torch.Tensor) -> np.ndarray:
    """
    pixel_values: (1, 3, 336, 336) tensor, normalized by CLIP mean/std.
    return: (336, 336, 3) float32 in [0,1]
    """
    assert pixel_values.ndim == 4 and pixel_values.shape[-2:] == (336, 336), "Expect (1,3,336,336)"
    x = pixel_values[0].float().cpu()  # (3,336,336)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
    x = (x * std) + mean
    x = x.clamp(0.0, 1.0)
    x = x.permute(1, 2, 0).numpy()  # (336,336,3)
    return x

def render_attn_mask_on_image(
        rgb_336: np.ndarray,
        scores_576: np.ndarray,  # (576,) 或 None
        out_path: str = "plots/attn_overlay_336.png",
        fill_alpha: float = 0.45,  # mask 透明度
        draw_grid: bool = True,  # 是否画 14×14 网格
        cmap: str = "jet",  # matplotlib 色盘名称
):
    """
    将 24×24 的 attention score 可视化并叠加到 336×336 的 RGB 图上。
    不再绘制任何文字。
    """
    assert rgb_336.shape[:2] == (336, 336), "Expect 336×336 image"
    assert scores_576.size == 24 * 24, "scores_576 must have 576 elements"

    # 1. 原图 uint8 备份
    canvas = (np.clip(rgb_336, 0, 1) * 255).astype(np.uint8)

    # 3. 将 24×24 → 336×336 （双线性插值）
    score_map = scores_576.reshape(24, 24).astype(np.float32)

    def normalize_scores(scores, pct=99.0):

        # 1. 截断极端值（保留 99% 动态范围）
        clip_min, clip_max = np.percentile(scores, [100 - pct, pct])
        clipped = np.clip(scores, clip_min, clip_max)

        # 2. 归一化到 [0, 1]
        clipped_norm = (clipped - clipped.min()) / (clipped.max() - clipped.min())

        # 3. Gamma 校正（<1 拉伸暗部，>1 压暗亮部）
        gamma = 1.0  # 可调：0.4~0.8 之间试试
        gamma_correct = np.power(clipped_norm, gamma)

        return gamma_correct

    score_map = normalize_scores(score_map)

    # 4. 放大
    attn_336 = cv2.resize(score_map, (336, 336), interpolation=cv2.INTER_LINEAR)

    colormap = cm.get_cmap(cmap)  # matplotlib 色盘
    heatmap_rgb = (colormap(attn_336)[:, :, :3] * 255).astype(np.uint8)  # H×W×3

    # 5. 叠加：heatmap * alpha + image * (1-alpha)
    overlay = cv2.addWeighted(heatmap_rgb, fill_alpha, canvas, 1 - fill_alpha, 0)

    # 6. 可选：画 14×14 网格
    if draw_grid:
        PS = 14
        gray_grid = (180, 180, 180)
        for i in range(0, 336, PS):
            cv2.line(overlay, (0, i), (336, i), gray_grid, 1)
            cv2.line(overlay, (i, 0), (i, 336), gray_grid, 1)

    # 7. 保存
    cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"[Saved] {out_path}")

    return overlay

def render_masked_image_from_tokens(
        rgb_336: np.ndarray,
        drop_mask_576: np.ndarray,
        fill_color=(0.5, 0.5, 0.5),
        out_path="plots/masked_336.png"
):
    assert rgb_336.shape[:2] == (336, 336), "Expect 336x336 image"
    mask24 = drop_mask_576.reshape(24, 24).astype(bool)  # 24×24（每个元素是一块 patch）
    mask336 = mask24.repeat(14, axis=0).repeat(14, axis=1)  # 上采样到 336×336

    img = rgb_336.copy()
    fill = np.array(fill_color, dtype=np.float32).reshape(1, 1, 3)
    mask3 = np.expand_dims(mask336, axis=2)  # (336,336,1)

    img_masked = np.where(~mask3, fill, img)  # 丢弃的位置用填充色替换

    # 保存/显示
    plt.figure(figsize=(12, 12), dpi=300)
    plt.imshow(img_masked)
    plt.axis("off")

    plt.tight_layout(pad=0)
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"[Saved] {out_path}")

def main(args):
    tokenizer, model, image_processor, context_len = load_model(args)

    image_file = "plots/000000143132.jpg"

    system_prompt = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions.\n"
    )

    prompt = system_prompt + "USER: <image>\nWhat's the content of the image? ASSISTANT:"
    image_tensor, input_ids = process_input(image_file, prompt, tokenizer, image_processor)

    output = generate_response(model, tokenizer, image_tensor, input_ids)

    attentions = output.attentions

    #########################################################

    global process_tokens

    # 1) 反归一化拿到 336×336 RGB
    rgb_336 = unnormalize_clip(image_tensor)  # (336,336,3), float [0,1]

    drop_mask_576, scores_image, image_tokens, text_tokens, image_hidden_states, text_hidden_states = process_tokens[3]
    image_tokens = image_tokens.view(-1)
    text_tokens = text_tokens.view(-1)
    drop_mask_576 = drop_mask_576.cpu().numpy()

    # mask
    render_masked_image_from_tokens(
        rgb_336=rgb_336,
        drop_mask_576=drop_mask_576,
        fill_color=(0.0, 0.0, 0.0),
        out_path="plots/masked_336.png"
    )

    # plot results
    image_last_attentions = attentions[2].mean(dim=1)[0][-1][image_tokens]
    image_self_attentions = attentions[2].mean(dim=1)[0][image_tokens][:, image_tokens].mean(dim=0)
    image_cross_attentions = attentions[2].mean(dim=1)[0][text_tokens][:, image_tokens].mean(dim=0)
    cosine_scores = avg_cosine_similarity(image_hidden_states, text_hidden_states)
    drop_mask_576, twm_scores_image, image_tokens, text_tokens, _, _ = process_tokens[3]

    attn_collections = [
        # (image_last_attentions, "self_attn_numbered_336", "Last-Attn. Values Mask"),
        (cosine_scores, "cosine_numbered_336", "Cosine Similarity Values Mask"),
        (image_self_attentions, "self_attn_numbered_336", "Self-Attn. Values Mask"),
        (image_cross_attentions, "cross_attn_numbered_336", "Cross-Attn. Values Mask"),
        (-twm_scores_image, "twm_numbered_336", "Alignment Values Mask"),
    ]

    n_attns = len(attn_collections)
    fig, axes = plt.subplots(1, n_attns, figsize=(4 * n_attns, 4.5))

    for i, attn_mask in enumerate(attn_collections):
        scores_image, save_name, title = attn_mask
        scores_image = scores_image.cpu().numpy()

        overlaped_image = render_attn_mask_on_image(
            rgb_336=rgb_336,
            scores_576=scores_image,
            out_path=f"plots/{save_name}.png"
        )
        axes[i].imshow(overlaped_image)
        # axes[i].set_title(title, fontsize=18)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig("plots/attn_mask_collection.png", dpi=300)
    plt.savefig("plots/attn_mask_collection.pdf", dpi=300)
    plt.show()

if __name__ == "__main__":
    args = parse_args()
    main(args)
