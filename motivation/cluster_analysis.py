import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import math
import json
import argparse
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import SpectralClustering
from sklearn.manifold import MDS
from tqdm import tqdm
from functools import partial

from llava.model.builder import load_pretrained_model
from llava.constants import *
from llava.mm_utils import tokenizer_image_token

device = "cuda:0" if torch.cuda.is_available() else "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description='Tuning Pruned LLM')
    parser.add_argument('--pretrained', type=str, default="liuhaotian/llava-v1.5-7b",
                        help='base model name')
    parser.add_argument('--model_name', type=str, default="a3i", help='model name')
    parser.add_argument('--model_base', type=str, default="checkpoints/llava-1.5-7b-finetune_a3i/", help='model_base')

    args = parser.parse_args()
    return args


def layer_forward_hook(module, args, kwargs, output, process_tokens):
    hidden_states = args[0]
    keep_mask = kwargs["keep_mask"]
    image_tokens = kwargs["image_tokens"]
    text_tokens = kwargs["text_tokens"]

    image_hidden_states = hidden_states[image_tokens.bool() & keep_mask.bool()]
    text_hidden_states = hidden_states[text_tokens.bool() & keep_mask.bool()]

    process_tokens.append((
        image_hidden_states,
        text_hidden_states
    ))

    print(hidden_states.shape, keep_mask.sum(), image_hidden_states.shape, text_hidden_states.shape)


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
        layer.enable = False
        if i in [2]:
            layer.enable = True
        if i in list(range(32)):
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
    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        do_sample=True,
        temperature=0.2,
        max_new_tokens=1,
        # max_new_tokens=max_new_tokens,
        use_cache=True
    )

    global process_tokens

    output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    print("output=", output)
    return output


################################## plot ##################################

def plot_tsne_clustering(layer_idx, image_hidden_states, text_hidden_states):
    image_hidden_states = image_hidden_states.cpu()
    text_hidden_states = text_hidden_states.cpu()

    # 3. 合并并记录标签
    X = torch.cat([image_hidden_states, text_hidden_states], dim=0).numpy()  # (b*(s1+s2), h)
    y = np.array([0] * image_hidden_states.shape[0] + [1] * text_hidden_states.shape[0])  # 0=分布1，1=分布2

    # 4. t-SNE 降维
    # 数据量大时先 PCA 到 64 维再 t-SNE 可加速
    X = PCA(n_components=64, random_state=42).fit_transform(X)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000, verbose=1)
    Z = tsne.fit_transform(X)  # (b*(s1+s2), 2)

    # 5. 画图
    plt.figure(figsize=(5, 4))
    plt.scatter(Z[y == 0, 0], Z[y == 0, 1], s=15, label='Image Features', c='tab:blue', alpha=0.6)
    plt.scatter(Z[y == 1, 0], Z[y == 1, 1], s=15, label='Text Features', c='tab:orange', alpha=0.6)
    plt.legend()
    plt.title('t-SNE of Image and Text Features')
    plt.tight_layout()
    plt.savefig(f"motivation/tsne_clustering_results_on_layer_{layer_idx}.png", dpi=300)
    # plt.savefig(f"/home/madacheng/tsne_clustering_results_on_layer_{layer_idx}.png", dpi=300)
    plt.show()


def plot_cka_clustering(layer_idx, image_hidden_states, text_hidden_states):
    proj_dim = 64
    R = torch.randn(image_hidden_states.shape[-1], proj_dim) / math.sqrt(proj_dim)

    image_hidden_states = image_hidden_states.cpu().float() @ R
    text_hidden_states = text_hidden_states.cpu().float() @ R

    # --------- 基础工具 ---------
    def center_gram(K: np.ndarray) -> np.ndarray:
        """对 Gram 矩阵做双中心化 (H K H)"""
        n = K.shape[0]
        row_mean = K.mean(axis=1, keepdims=True)
        col_mean = K.mean(axis=0, keepdims=True)
        total_mean = K.mean()
        return K - row_mean - col_mean + total_mean

    def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
        """
        线性 CKA（样本为行，特征为列）。
        返回值 ∈ [0,1]，越大表示两种表示越一致。
        """
        Kx = X @ X.T
        Ky = Y @ Y.T
        Kx = center_gram(Kx)
        Ky = center_gram(Ky)
        hsic = (Kx * Ky).sum()
        norm = np.sqrt((Kx * Kx).sum() * (Ky * Ky).sum())
        return float(hsic / (norm + 1e-12))

    def _pairwise_sq_dists(X: np.ndarray) -> np.ndarray:
        # 计算样本间平方距离矩阵
        XX = np.sum(X * X, axis=1, keepdims=True)
        D2 = XX + XX.T - 2 * (X @ X.T)
        np.maximum(D2, 0, out=D2)
        return D2

    V = np.asarray(image_hidden_states)
    T = np.asarray(text_hidden_states)

    s1, s2 = V.shape[0], T.shape[0]
    sample_size = min(s1, s2, 1024)

    rng = np.random.default_rng(42)
    n_rounds = 200
    kernel = "linear"

    cka_vals = []
    for _ in range(n_rounds):
        idx_v = rng.choice(s1, size=sample_size, replace=False)
        idx_t = rng.choice(s2, size=sample_size, replace=False)
        X = V[idx_v]
        Y = T[idx_t]

        val = linear_cka(X, Y)

        cka_vals.append(val)

    cka_vals = np.array(cka_vals)

    # 绘图：分布直方图 + 均值/中位数参考线
    plt.figure(figsize=(6, 4.5))
    plt.hist(cka_vals, bins=30, alpha=0.9)
    plt.axvline(cka_vals.mean(), linestyle="--", linewidth=1.5, label=f"mean={cka_vals.mean():.3f}")
    med = float(np.median(cka_vals))
    plt.axvline(med, linestyle=":", linewidth=1.5, label=f"median={med:.3f}")
    plt.title(f"CKA distribution (kernel={kernel}, n_rounds={n_rounds}, n={sample_size})")
    plt.xlabel("CKA")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"motivation/cka_clustering_results_on_layer_{layer_idx}.png", dpi=300)
    # plt.savefig(f"/home/madacheng/cka_clustering_results_on_layer_{layer_idx}.png", dpi=300)
    plt.show()


################################## plot ##################################

def main(args):
    tokenizer, model, image_processor, context_len = load_model(args)

    image_file = "motivation/australia.jpg"

    system_prompt = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions.\n"
    )

    prompt = system_prompt + "USER: <image>\nWhat's the content of the image? ASSISTANT:"
    image_tensor, input_ids = process_input(image_file, prompt, tokenizer, image_processor)

    output = generate_response(model, tokenizer, image_tensor, input_ids)

    #########################################################

    global process_tokens
    # for i, layer_idx in tqdm(enumerate([0, 3, 31])):
    for i, layer_idx in tqdm(enumerate(range(32))):
        layer = process_tokens[i]
        image_hidden_states, text_hidden_states = layer

        plot_tsne_clustering(layer_idx, image_hidden_states, text_hidden_states)
        # plot_cka_clustering(layer_idx, image_hidden_states, text_hidden_states)


if __name__ == "__main__":
    args = parse_args()
    main(args)
