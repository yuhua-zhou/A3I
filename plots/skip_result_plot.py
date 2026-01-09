import os

import numpy as np

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import json
import argparse
import torch
import json
from PIL import Image
from peft import PeftModel
from datasets import load_dataset
from functools import partial

from llava.model.builder import load_pretrained_model
from llava.constants import *
from llava.mm_utils import tokenizer_image_token

import wandb
from accelerate import Accelerator
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

accelerator = Accelerator()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20250926)

wandb.init("AAAI", mode="disabled")

def parse_args():
    parser = argparse.ArgumentParser(description='Tuning Pruned LLM')

    # Model Type&Path
    parser.add_argument('--base_model', type=str,
                        default="/mnt/nas_v2/self-define/zhouyuhua/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/6ceb2ed33cb8f107a781c431fe2e61574da69369",
                        help='base model name')
    parser.add_argument('--output_dir', type=str, default="./tune_log/aaai/", help='output directory')
    parser.add_argument('--layer_cka_path', type=str,
                        default="motivation/llava7b_coco_cka.json&motivation/llava7b_vqa_cka.json",
                        help='output directory')

    args = parser.parse_args()
    torch_version = int(torch.__version__.split('.')[1])
    args.torch_version = torch_version

    return args

def load_layer_cka(args):
    layer_cka_path = args.layer_cka_path.split("&")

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

def _reset_cache(model):
    layers = model.base_model.model.model.layers
    for layer in layers:
        layer._reset_cache()

def predictor_forward_hook(module, input, output, container):
    mask = output[0]

    if mask.numel() > 0:
        mask = mask.view(mask.shape[0] * mask.shape[1], -1)
        # print(torch.sum(mask), mask.shape[0], torch.sum(mask) / mask.shape[0])
        container["processed"] += (torch.sum(mask)).detach().item()
        container["sum"] += mask.shape[0]

def load_model(args):
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path="liuhaotian/llava-v1.5-7b",
        model_base="checkpoints/llava-1.5-7b-finetune_a3i",
        model_name="a3i",
    )
    # model = model.to(device)

    print("model.training=", model.training)
    return tokenizer, model, image_processor, context_len

def process_input(image, prompt, tokenizer, image_processor):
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
    output = model(input_ids=input_ids, images=image_tensor)
    return

    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        do_sample=True,
        temperature=0.2,
        max_new_tokens=max_new_tokens,
        use_cache=True
    )

    output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]

@torch.inference_mode()
def coco_decision(model, tokenizer, image_processor):
    data = load_dataset("jxie/coco_captions", split="validation")
    print(data[0])

    for instance in tqdm(data):
        _reset_cache(model)
        image = instance["image"]
        prompt = f"USER: <image>\n{instance['caption']} ASSISTANT:"
        image_tensor, input_ids = process_input(image, prompt, tokenizer, image_processor)
        generate_response(model, tokenizer, image_tensor, input_ids)

def main(args):
    tokenizer, model, image_processor, context_len = load_model(args)

    image_decisions = []
    text_decisions = []

    layers = model.base_model.model.model.layers

    # add hook
    for i, layer in enumerate(layers):
        image_decision = {"processed": 0, "sum": 0}
        text_decision = {"processed": 0, "sum": 0}
        image_decisions.append(image_decision)
        text_decisions.append(text_decision)

        image_predictor = layer.image_predictor
        text_predictor = layer.text_predictor

        image_predictor.register_forward_hook(partial(predictor_forward_hook, container=image_decision))
        text_predictor.register_forward_hook(partial(predictor_forward_hook, container=text_decision))

    coco_decision(model, tokenizer, image_processor)

    # print(image_decisions, text_decisions)

    image_decisions = [d["processed"] / d["sum"] for d in image_decisions]
    text_decisions = [d["processed"] / d["sum"] for d in text_decisions]

    with open("plots/skip_result.json", "w+") as file:
        file.write(json.dumps({
            "image_decisions": image_decisions,
            "text_decisions": text_decisions
        }))

if __name__ == "__main__":
    # token_prune_vis_32L.py
    import matplotlib.pyplot as plt
    import numpy as np
    import matplotlib as mpl

    # 1. 32 层数据 -------------------------------------------------------------
    layers = np.arange(1, 33)  # 1~32
    # 示例：前 16 层剪枝率逐渐升高，后 16 层逐渐下降；CKA 同步下降再回升
    vis_skip = np.concatenate([np.linspace(0.05, 0.75, 16),
                               np.linspace(0.7, 0.05, 16)])
    txt_skip = np.concatenate([np.linspace(0.02, 0.55, 16),
                               np.linspace(0.5, 0.02, 16)])
    vis_cka = np.concatenate([np.linspace(0.96, 0.60, 16),
                              np.linspace(0.62, 0.94, 16)])
    txt_cka = np.concatenate([np.linspace(0.97, 0.65, 16),
                              np.linspace(0.67, 0.95, 16)])

    # 2. 画布与轴 -------------------------------------------------------------
    fig = plt.figure(figsize=(14, 5))  # 横向拉长
    ax_heat = plt.gca()
    ax_cka = ax_heat.twinx()
    ax_delta = fig.add_axes([0.82, 0.15, 0.08, 0.7])

    # 3. 热图数据：2×32 矩阵 ---------------------------------------------------
    skip_mat = np.vstack([vis_skip, txt_skip])
    im = ax_heat.imshow(skip_mat, cmap='Reds', aspect='auto', vmin=0, vmax=1)
    # 坐标轴
    ax_heat.set_yticks([0, 1])
    ax_heat.set_yticklabels(['Visual', 'Text'])
    ax_heat.set_xticks(np.arange(len(layers)))
    ax_heat.set_xticklabels(layers, fontsize=8)
    ax_heat.set_xlabel('Layer')
    ax_heat.set_title('Token Skip Rate vs CKA (32 layers)', fontsize=13)

    # 4. 格内数值（可选） ------------------------------------------------------
    for i in range(2):
        for j in range(len(layers)):
            txt = f'{skip_mat[i, j]:.2f}'
            col = 'w' if skip_mat[i, j] > 0.5 else 'k'
            ax_heat.text(j, i, txt, ha='center', va='center', color=col, fontsize=6)

    # 5. CKA 折线 -------------------------------------------------------------
    ax_cka.plot(layers - 1, vis_cka, color='steelblue', marker='o', markersize=4, label='Visual CKA')
    ax_cka.plot(layers - 1, txt_cka, color='darkgreen', marker='s', markersize=4, label='Text CKA')
    ax_cka.set_ylim(0, 1)
    ax_cka.set_ylabel('CKA')
    ax_cka.legend(loc='upper left', bbox_to_anchor=(0., 1.15), frameon=False)

    # 6. 右侧差值条形 ----------------------------------------------------------
    delta = vis_skip - txt_skip
    colors = ['crimson' if d > 0 else 'royalblue' for d in delta]
    ax_delta.barh(np.arange(len(layers)), delta, color=colors, alpha=0.7, height=0.8)
    ax_delta.axvline(0, color='k', linewidth=0.8)
    ax_delta.set_yticks(np.arange(len(layers)))
    ax_delta.set_yticklabels(layers, fontsize=7)
    ax_delta.set_xlabel('Δ skip (V-T)')
    ax_delta.set_title('V-T gap', fontsize=9)

    # 7. 色条 -----------------------------------------------------------------
    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.8, pad=0.02)
    cbar.set_label('Skip rate')

    # 8. 保存 -----------------------------------------------------------------
    plt.tight_layout(rect=[0, 0, 0.8, 1])
    plt.savefig('token_prune_map_32L.png', dpi=300)
    plt.show()