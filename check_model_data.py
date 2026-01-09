import os

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlavaForConditionalGeneration

# model_id = "llava-hf/llava-1.5-7b-hf"
# model = LlavaForConditionalGeneration.from_pretrained(model_id)
# print(model)

# model_id = "llava-hf/llama3-llava-next-8b-hf"
# model = LlavaForConditionalGeneration.from_pretrained(model_id)
# print(model)

# model_id = "liuhaotian/llava-v1.5-13b"
# model = LlavaForConditionalGeneration.from_pretrained(model_id)
# print(model)


# from llava.model.builder import load_pretrained_model
# from llava.mm_utils import get_model_name_from_path
# from llava.eval.run_llava import eval_model
#
# tokenizer, model, image_processor, context_len = load_pretrained_model(
#     model_path=model_id,
#     model_base=None,
#     model_name=get_model_name_from_path(model_id)
# )

# from datasets import load_dataset
#
# data = load_dataset("lmms-lab/MME")
# print(data)
#
# data = load_dataset("lmms-lab/ScienceQA", "ScienceQA-FULL")
# print(data)
#
# data = load_dataset("lmms-lab/ai2d")
# print(data)
#
# data = load_dataset("lmms-lab/MMBench", "en")
# print(data)
#
# data = load_dataset("lmms-lab/POPE")
# print(data)
#
# data = load_dataset("jxie/coco_captions", split="validation")
# print(data)
#
# data = load_dataset("lmms-lab/VQAv2", split="validation")
# print(data)
#
# data = load_dataset("lmms-lab/GQA", name="testdev_balanced_instructions")
# print(data["testdev"])
#
# data = load_dataset("lmms-lab/textvqa", split="test")
# print(data)
#
# data = load_dataset("lmms-lab/SEED-Bench", split="test")
# print(data)
#
# # data = load_dataset("liuhaotian/LLaVA-Instruct-150K")
# # data = load_dataset("./LLaVA-instrcut-150K")
# # print(data)


# Load model directly

# from transformers import AutoProcessor, AutoModelForVision2Seq
# from transformers import Qwen2VLForConditionalGeneration, set_seed, Qwen2VLProcessor, Qwen2VLForInterCoT
#
# model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
# processor = Qwen2VLProcessor.from_pretrained(model_id)
# model = Qwen2VLForInterCoT.from_pretrained(model_id, attn_implementation="eager").to(device='cuda',
#                                                                                      dtype=torch.float16)
# print(model)

# from datasets import load_dataset
#
# data = load_dataset("bespokelabs/Bespoke-Stratos-17k")
# print(data)

# Load model directly
# from transformers import AutoModelForCausalLM
# model = AutoModelForCausalLM.from_pretrained("inclusionAI/LLaDA2.0-mini", trust_remote_code=True, dtype="auto")
# print(model)



import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 你也可以换成： "inclusionAI/LLaDA2.0-mini-CAP"
model_id = "inclusionAI/LLaDA2.0-mini"

device = "cuda:0" if torch.cuda.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    device_map=device,   # 单卡最省心；多卡可用 device_map="auto"
)
# 官方示例用 bf16（有些显卡不支持就降级）
if device.startswith("cuda") and torch.cuda.is_bf16_supported():
    model = model.to(torch.bfloat16)
else:
    model = model.to(torch.float16)


model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

prompt = "用中文解释什么是扩散语言模型，并给一个形象的比喻。"
input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
).to(device)

with torch.no_grad():
    output_ids = model.generate(
        inputs=input_ids,
        eos_early_stop=True,
        gen_length=512,
        block_length=32,
        steps=32,
        temperature=0.0,
    )

print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
