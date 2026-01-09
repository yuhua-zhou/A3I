import os
import torch

HF_HOME = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["HF_HOME"] = HF_HOME
from transformers import LlavaForConditionalGeneration, AutoProcessor
from PIL import Image

#################################################
model_id = "llava-hf/llava-1.5-7b-hf"
processor = AutoProcessor.from_pretrained(model_id)

system_prompt = "USER:"
image_prompt = "<image>"
instruction_prompt = "What's the content of the image?"
output_prompt = "ASSISTANT: The image features a city street with a stop sign, a red building."

prompt = f"{system_prompt} {image_prompt}\n{instruction_prompt} {output_prompt}"
image = Image.open("./australia.jpg")
inputs = processor(images=image, text=prompt, return_tensors="pt", return_offsets_mapping=True)

text_idx, = torch.where(inputs["input_ids"][0] != 32000)
image_idx, = torch.where(inputs["input_ids"][0] == 32000)

#################################################

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import seaborn as sns

model_output = torch.load('attn_values.pth', weights_only=False)
print(model_output.keys())
# odict_keys(['logits', 'past_key_values', 'hidden_states', 'attentions', 'image_hidden_states'])

hidden_states = model_output["hidden_states"]
attentions = model_output["attentions"]
image_hidden_states = model_output["image_hidden_states"]


#################################################
# compute ARank for each layer

def batch_matrix_rank(A, tol=None):
    if A.dim() < 3:
        raise ValueError("输入张量形状应为 (batch_size, m, n)")

    S = torch.linalg.svdvals(A)

    if tol is None:
        max_S = S[:, 0]
        m, n = A.shape[-2], A.shape[-1]
        tol = max_S * max(m, n) * torch.finfo(S.dtype).eps
        tol = tol.unsqueeze(-1)

    ranks = (S > tol).sum(dim=-1).float()
    return torch.mean(ranks).item()


for i, attn in enumerate(attentions):
    rank = batch_matrix_rank(attn[0].to(torch.float32))
    print(f"Ranks of layer {i} = {rank}")

#################################################

hidden_states = torch.cat(list(hidden_states), dim=0).detach().cpu().to(torch.float32)
attentions = torch.cat(list(attentions), dim=0).detach().cpu().to(torch.float32)
attentions = attentions.mean(dim=1)  # head mean

print(hidden_states.shape, attentions.shape)

#################################################

layer, seq_len, _ = attentions.shape


# configs = {"cbar": False}
# for i in [0]:
#     layer_attn = attentions[i, :, :]
#     # for j in range(layer_attn.size(0)):
#     #     layer_attn[j, :] /= torch.max(layer_attn[j, :])
#
#     # sns.heatmap(layer_attn, **configs)
#     im = plt.imshow(layer_attn, cmap='viridis', aspect='auto', interpolation='nearest', norm=plt.Normalize(0.001, 1))
#
#     plt.savefig(f"attn_map_{i}.png")
#
# # fig, axes = plt.subplots(nrows=1, ncols=1, figsize=(25, 25))
# #
# # configs = {}
# # for i in range(layer):
# #     # sns.heatmap(attentions[i, :, :], ax=axes[i], **configs)
# #     sns.heatmap(attentions[i, :, :], ax=axes, **configs)
# #     break
# #
# # plt.tight_layout()
# # plt.savefig("attn_map.png")
# # plt.show()
#
# #################################################


def draw_attention_ratio(data):
    layers = list(range(len(data)))

    plt.figure(figsize=(15, 6))
    image_ratio = [d[0] for d in data]
    text_ratio = [d[1] for d in data]

    plt.bar(layers, image_ratio, color='#17becf', label='Image Tokens')
    plt.bar(layers, text_ratio, bottom=image_ratio, color='#bcbd22', label='Text Tokens')

    plt.axhline(0.5, color='black', linestyle='--', linewidth=2)

    plt.xticks(layers)
    plt.ylim(0, 1)
    plt.xlabel("Layer Number", fontsize=15)
    plt.ylabel("Attention Ratio", fontsize=15)
    plt.title("Attention Proportion Across Layers", fontsize=17)
    plt.legend(fontsize=15)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("attn_ratio.png")
    plt.show()


results = []
for i in range(layer):
    image_attn = attentions[i, image_idx, image_idx]
    text_attn = attentions[i, text_idx, text_idx]
    image_attn_values = image_attn.mean()
    text_attn_values = text_attn.mean()

    image_text_attn_sum = image_attn_values + text_attn_values

    print(
        f"layer {i}, image_attn={image_attn_values}, text_attn={text_attn_values}, "
        f"image_portion={image_attn_values / image_text_attn_sum}, "
        f"text_portion={text_attn_values / image_text_attn_sum}"
    )

    results.append([(image_attn_values / image_text_attn_sum).item(), (text_attn_values / image_text_attn_sum).item()])

draw_attention_ratio(results)
