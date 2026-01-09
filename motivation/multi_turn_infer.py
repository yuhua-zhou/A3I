import os
import torch
import time

HF_HOME = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["HF_HOME"] = HF_HOME
from transformers import LlavaForConditionalGeneration, AutoProcessor
from torch.nn.functional import adaptive_avg_pool1d
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "/mnt/nas_v2/self-define/zhouyuhua/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/6ceb2ed33cb8f107a781c431fe2e61574da69369"

model = LlavaForConditionalGeneration.from_pretrained(model_id)
model = model.to(torch.bfloat16).to(device)
model.eval()
processor = AutoProcessor.from_pretrained(model_id)

chat_history = []
start_evt = torch.cuda.Event(enable_timing=True)
end_evt = torch.cuda.Event(enable_timing=True)

############### analyze attn ###############

def analyze_attn(attentions, image_idx, text_idx, conversation_id):
    def draw_attention_ratio(data):
        import matplotlib.pyplot as plt

        layers = list(range(len(data)))

        plt.figure(figsize=(15, 6))
        image_ratio = [d[0] for d in data]
        text_ratio = [d[1] for d in data]

        plt.bar(layers, image_ratio, color='#A7CFE2', label='Image Tokens')
        plt.bar(layers, text_ratio, bottom=image_ratio, color='#FEC37E', label='Text Tokens')

        plt.axhline(0.5, color='black', linestyle='--', linewidth=2)

        plt.xticks(layers)
        plt.ylim(0, 1)
        plt.xlim(-0.5, len(data) - 0.5)
        plt.xlabel("Layer Index", fontsize=20)
        plt.ylabel("Attention Ratio", fontsize=20)
        plt.title("Attention Proportion Across Layers", fontsize=25)
        plt.legend(fontsize=22)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"attn_ratio_{conversation_id}.png")
        plt.show()

    layer, seq_len, _ = attentions.shape

    results = []
    for i in range(layer):
        image_attn = attentions[i, image_idx, image_idx]
        text_attn = attentions[i, text_idx, text_idx]
        image_attn_values = image_attn.mean()
        text_attn_values = text_attn.mean()

        image_text_attn_sum = image_attn_values + text_attn_values

        results.append(
            [(image_attn_values / image_text_attn_sum).item(), (text_attn_values / image_text_attn_sum).item()]
        )

    draw_attention_ratio(results)

def analyze_hidden(hidden_states, image_idx, text_idx, conversation_id):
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

    print(hidden_states.shape)
    for i in range(hidden_states.shape[0]):
        image_states = hidden_states[i, image_idx, :]
        text_states = hidden_states[i, text_idx, :]

        cka_value = compute_CKA(image_states, text_states)

        print(f"round-{conversation_id}-layer-{i}-cka-{cka_value}")

############### cuda time ###############

def cuda_time(fn, *args, **kwargs):
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start_evt.record()
    result = fn(*args, **kwargs)
    end_evt.record()
    torch.cuda.synchronize()
    return start_evt.elapsed_time(end_evt) / 1000, result

############### chat once ###############
@torch.no_grad()
def chat_once(history, image, max_new_tokens=128):
    prompt = processor.apply_chat_template(
        history,
        add_generation_prompt=True,
        tokenize=False
    )

    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device, torch.float16)

    output = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=False)
    answer = processor.decode(output[0][inputs["input_ids"].shape[-1]:],
                              skip_special_tokens=True)

    with torch.no_grad():
        model_output = model(input_ids=output, output_attentions=True, output_hidden_states=True)
        attentions = model_output["attentions"]
        attentions = torch.cat(list(attentions), dim=0).detach().cpu().to(torch.float32)
        attentions = attentions.mean(dim=1)  # head mean

        hidden_states = model_output["hidden_states"]
        hidden_states = torch.cat(list(hidden_states), dim=0).detach().cpu().to(torch.float32)

        text_idx, = torch.where(output[0] != 32000)
        image_idx, = torch.where(output[0] == 32000)
        text_idx = text_idx.detach().cpu()
        image_idx = image_idx.detach().cpu()

        analyze_attn(attentions, image_idx, text_idx, conversation_id=len(history))
        # analyze_hidden(hidden_states, image_idx, text_idx, conversation_id=len(history))

    history.append({
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": answer
        }]
    })

    return answer, prompt

############### generate results ###############


image = Image.open("./australia.jpg")

questions = [
    # "hello!",
    # "What's the content of the image?",
    # "How many people in this picture?",
    # "What is the name of the red building?",
    # "Tell me more details about this building.",
    "What can you infer about the weather?"
]

for i, question in enumerate(questions):
    chat_history.append({
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": f"{question}"},
        ] if i == 0 else [
            {"type": "text", "text": f"{question}"},
        ]
    })

    answer, prompt = chat_once(history=chat_history, image=image)
