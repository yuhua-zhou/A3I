import json
import os

import torch

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"

from datasets import load_dataset
from transformers import AutoProcessor, LlavaForConditionalGeneration
from torch.nn.functional import adaptive_avg_pool1d
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

torch.manual_seed(20251114)
device = "cuda" if torch.cuda.is_available() else "cpu"

system_prompt = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions.\n"
)

def load_model(model_id):
    model = LlavaForConditionalGeneration.from_pretrained(model_id)
    model = model.to(torch.bfloat16).to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)

    return model, processor

# ============================================================
def analyze_hidden(hidden_states, image_idx, text_idx):
    def compute_CKA(X, Y, eps=1e-5):
        _, hidden = X.size()
        target_tokens = min(X.shape[0], Y.shape[0])

        X = adaptive_avg_pool1d(X.permute(1, 0), output_size=target_tokens).permute(1, 0)
        Y = adaptive_avg_pool1d(Y.permute(1, 0), output_size=target_tokens).permute(1, 0)

        X_centered = X - X.mean(dim=0, keepdim=True)
        Y_centered = Y - Y.mean(dim=0, keepdim=True)

        K_X = torch.matmul(X_centered, X_centered.T)
        K_Y = torch.matmul(Y_centered, Y_centered.T)

        numerator = torch.trace(K_X @ K_Y)
        denominator = torch.sqrt(torch.trace(K_X @ K_X)) * torch.sqrt(torch.trace(K_Y @ K_Y))
        cka_value = numerator / (denominator + eps)

        return cka_value.item()

    results = []
    for i in range(hidden_states.shape[0]):
        image_states = hidden_states[i, image_idx, :]
        text_states = hidden_states[i, text_idx, :]

        cka_value = compute_CKA(image_states, text_states)
        results.append(cka_value)

    return results

def coco_cka(model, processor):
    data = load_dataset("jxie/coco_captions", split="validation")
    print(data[0])

    cka_values = []

    for instance in tqdm(data):
        prompt = system_prompt + f"USER: <image>\n{instance['caption']} ASSISTANT:"
        inputs = processor(images=instance["image"], text=prompt, return_tensors="pt").to(device)
        output = model(**inputs, output_attentions=True, output_hidden_states=True)
        hidden_states = output["hidden_states"]
        hidden_states = torch.cat(list(hidden_states), dim=0).detach().cpu().to(torch.float32)

        text_idx, = torch.where(inputs["input_ids"][0] != 32000)
        image_idx, = torch.where(inputs["input_ids"][0] == 32000)
        text_idx = text_idx.detach().cpu()
        image_idx = image_idx.detach().cpu()

        instance_cka = analyze_hidden(hidden_states=hidden_states, image_idx=image_idx, text_idx=text_idx)
        cka_values.append(instance_cka)

    cka_values = np.array(cka_values)
    print(cka_values.shape)
    cka_values = cka_values.mean(axis=0)
    print(cka_values.shape, cka_values)
    json.dump(cka_values.tolist(), open("motivation/llava7b_coco_cka.json", "w"))

def vqa_cka(model, processor):
    data = load_dataset("lmms-lab/VQAv2", split="validation[:30000]")
    print(data)
    print(data[0])

    cka_values = []

    for instance in tqdm(data):
        prompt = system_prompt + f"USER: <image>\n{instance['question']} ASSISTANT:"
        inputs = processor(images=instance["image"], text=prompt, return_tensors="pt").to(device)
        output = model(**inputs, output_attentions=True, output_hidden_states=True)
        hidden_states = output["hidden_states"]
        hidden_states = torch.cat(list(hidden_states), dim=0).detach().cpu().to(torch.float32)

        text_idx, = torch.where(inputs["input_ids"][0] != 32000)
        image_idx, = torch.where(inputs["input_ids"][0] == 32000)
        text_idx = text_idx.detach().cpu()
        image_idx = image_idx.detach().cpu()

        instance_cka = analyze_hidden(hidden_states=hidden_states, image_idx=image_idx, text_idx=text_idx)
        cka_values.append(instance_cka)

    cka_values = np.array(cka_values)
    print(cka_values.shape)
    cka_values = cka_values.mean(axis=0)
    print(cka_values.shape, cka_values)
    json.dump(cka_values.tolist(), open("motivation/llava7b_vqa_cka.json", "w"))

# ============================================================

def analyze_hidden_twm(hidden_states, image_idx, text_idx):
    """
    计算每一层图像特征与文本特征分布的 Mahalanobis 距离 (TWM)。
    """

    def compute_TWM(image_states, text_states, eps=1e-5):
        # image_states: [N_img, D]
        # text_states: [N_text, D]

        # 1. 计算文本特征的统计量 (Mean & Variance)
        # 我们将文本特征视为该层语义空间的"基准分布"
        mu_text = text_states.mean(dim=0, keepdim=True)  # [1, D]

        # 计算方差用于白化 (Diagonal Whitening)
        # 注意：由于 N_text << D，使用全协方差矩阵求逆是不稳定的，这里使用对角方差近似。
        var_text = text_states.var(dim=0, unbiased=True, keepdim=True)
        std_text = torch.sqrt(var_text + eps)  # 添加 eps 防止除零

        # 2. 计算图像特征相对于文本中心的"白化"距离
        # (Image - Text_Mean) / Text_Std
        img_centered = image_states - mu_text
        img_whitened = img_centered / std_text

        # 3. 计算欧氏距离 (在白化空间中即为马氏距离的对角近似)
        # 对每个图像 token 计算距离平方: sum((x_i)^2)
        dist_sq = torch.sum(img_whitened ** 2, dim=1)  # [N_img]

        # 开根号得到距离，并对所有图像 token 取平均
        # 这是一个标量，表示该层图像模态偏离文本模态的程度
        twm_score = torch.sqrt(dist_sq).mean()

        return twm_score.item()

    results = []
    # hidden_states shape: [Layers, Seq_Len, Dim]
    for i in range(hidden_states.shape[0]):
        # 提取当前层对应的图像和文本向量
        image_states = hidden_states[i, image_idx, :]
        text_states = hidden_states[i, text_idx, :]

        # 确保数据不为空 (防止某些极端case)
        if text_states.shape[0] > 1 and image_states.shape[0] > 0:
            twm_value = compute_TWM(image_states, text_states)
        else:
            twm_value = float('nan')  # 或者 0.0

        results.append(twm_value)

    return results

def coco_twm(model, processor):
    print("Starting COCO TWM Analysis...")
    data = load_dataset("jxie/coco_captions", split="validation")
    # print(data[0])

    twm_values = []

    for instance in tqdm(data):
        prompt = system_prompt + f"USER: <image>\n{instance['caption']} ASSISTANT:"
        inputs = processor(images=instance["image"], text=prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model(**inputs, output_attentions=True, output_hidden_states=True)

        hidden_states = output["hidden_states"]
        # Stack layers: [Layers, Batch=1, Seq, Dim] -> [Layers, Seq, Dim]
        hidden_states = torch.cat(list(hidden_states), dim=0).squeeze(1).detach().cpu().to(torch.float32)

        # 获取 mask 索引
        text_idx, = torch.where(inputs["input_ids"][0] != 32000)
        image_idx, = torch.where(inputs["input_ids"][0] == 32000)
        text_idx = text_idx.detach().cpu()
        image_idx = image_idx.detach().cpu()

        instance_twm = analyze_hidden_twm(hidden_states=hidden_states, image_idx=image_idx, text_idx=text_idx)
        twm_values.append(instance_twm)

    twm_values = np.array(twm_values)
    print("Results shape:", twm_values.shape)

    # 计算所有样本的平均 TWM (按层平均)
    mean_twm = np.nanmean(twm_values, axis=0)  # 使用 nanmean 以防有个别 nan
    print("Layer-wise TWM Scores:", mean_twm)

    json.dump(mean_twm.tolist(), open("motivation/llava7b_coco_twm.json", "w"))

def vqa_twm(model, processor):
    print("Starting VQA TWM Analysis...")
    data = load_dataset("lmms-lab/VQAv2", split="validation[:30000]")
    # print(data[0])

    twm_values = []

    for instance in tqdm(data):
        prompt = system_prompt + f"USER: <image>\n{instance['question']} ASSISTANT:"
        inputs = processor(images=instance["image"], text=prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model(**inputs, output_attentions=True, output_hidden_states=True)

        hidden_states = output["hidden_states"]
        hidden_states = torch.cat(list(hidden_states), dim=0).squeeze(1).detach().cpu().to(torch.float32)

        text_idx, = torch.where(inputs["input_ids"][0] != 32000)
        image_idx, = torch.where(inputs["input_ids"][0] == 32000)
        text_idx = text_idx.detach().cpu()
        image_idx = image_idx.detach().cpu()

        instance_twm = analyze_hidden_twm(hidden_states=hidden_states, image_idx=image_idx, text_idx=text_idx)
        twm_values.append(instance_twm)

    twm_values = np.array(twm_values)
    print("Results shape:", twm_values.shape)

    mean_twm = np.nanmean(twm_values, axis=0)
    print("Layer-wise TWM Scores:", mean_twm)

    json.dump(mean_twm.tolist(), open("motivation/llava7b_vqa_twm.json", "w"))

def plot_result(model_scale="7b"):
    coco_cka_path = f"motivation/llava{model_scale}_coco_cka.json"
    vqa_cka_path = f"motivation/llava{model_scale}_vqa_cka.json"

    coco_cka = json.load(open(coco_cka_path))
    vqa_cka = json.load(open(vqa_cka_path))

    coco_cka = coco_cka[:-1]
    vqa_cka = vqa_cka[:-1]

    coco_cka = np.array(coco_cka)
    vqa_cka = np.array(vqa_cka)

    # 创建画布和主坐标系
    fig, ax = plt.subplots(figsize=(14, 10))

    n_layers = len(coco_cka)

    # 图层索引
    layers = np.arange(0, n_layers)

    # 绘制背靠背柱状图
    coco_bars = ax.barh(layers, -np.array(coco_cka), color='#EA949A', alpha=1, label='COCO', edgecolor='black',
                        height=0.8)
    # VQA 向右延伸（正方向）
    vqa_bars = ax.barh(layers, vqa_cka, color='#8FBC8F', alpha=1, label='VQAV2', edgecolor='black',
                       height=0.8)  # 使用更深的绿色

    # 为每个COCO柱子添加数值标签（左侧）
    for i, bar in enumerate(coco_bars):
        width = -bar.get_width()  # 获取绝对值
        if width > 0.01:  # 只显示大于0.01的值避免拥挤
            ax.text(-width - 0.01,  # x坐标（左侧）
                    bar.get_y() + bar.get_height() / 2,  # y坐标（柱子中心）
                    f'{width:.3f}',  # 格式化数值
                    ha='right', va='center', fontsize=13, color='black')

    # 为每个VQA柱子添加数值标签（右侧）
    for i, bar in enumerate(vqa_bars):
        width = bar.get_width()
        if width > 0.01:
            ax.text(width + 0.01,  # x坐标（右侧）
                    bar.get_y() + bar.get_height() / 2,  # y坐标（柱子中心）
                    f'{width:.3f}',  # 格式化数值
                    ha='left', va='center', fontsize=13, color='black')

    # 设置坐标轴范围（消除上下端空隙）
    ax.set_ylim(n_layers, -1)

    # 对称 x 轴（基于数据自动留白到 0.1 的刻度边界）
    xmax = float(np.max([coco_cka.max(), vqa_cka.max()]))
    xmax = np.ceil((xmax + 0.02) * 10) / 10.0  # 往上取整到 0.1
    ax.set_xlim(-xmax, xmax)

    # 设置X轴标签
    ax.set_xlabel('CKA Value', fontsize=22, labelpad=10)

    # 自定义X轴刻度（显示绝对值）
    xticks = np.arange(-xmax, xmax, 0.1)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f'{abs(x):.1f}' for x in xticks], fontsize=15)

    # 设置Y轴（图层索引）
    ax.set_ylabel('Layer Index', fontsize=22, labelpad=10)
    ax.set_yticks(layers)
    ax.set_yticklabels([f'{i}' for i in layers], fontsize=15)

    # （可选）保留每层的次刻度但不显示标签/刻度线
    # ax.yaxis.set_minor_locator(MultipleLocator(1))
    # ax.tick_params(axis='y', which='minor', length=0)
    ax.tick_params(axis='y', which='both', length=0)  # 隐藏Y轴刻度线

    # 添加标题（在图例上方）
    plt.title(
        f'CKA Alignment Trend Across Layers on LLaVA-1.5-{model_scale.upper()}',
        fontsize=24, pad=50
    )

    # 添加图例（在标题下方）
    ax.legend(
        loc='upper center', bbox_to_anchor=(0.5, 1.08),
        ncol=2, frameon=True, fontsize=18,
        fancybox=False, shadow=False
    )

    # 添加网格线
    ax.grid(linestyle='--', alpha=0.4)

    # 调整布局
    plt.tight_layout()
    plt.savefig(f'motivation/coco_vqa_cka_{model_scale}_results.png', dpi=600, bbox_inches='tight')
    plt.show()

def main(model_id):
    model, processor = load_model(model_id)
    # coco_cka(model, processor)
    # vqa_cka(model, processor)
    coco_twm(model, processor)
    # vqa_twm(model, processor)

if __name__ == "__main__":
    model_ids = [
        "llava-hf/llava-1.5-7b-hf",
        # "llava-hf/llava-1.5-13b-hf"
    ]

    for model_id in model_ids:
        main(model_id)

    # plot_result(model_scale="7b")
    # plot_result(model_scale="13b")
