import os
import time

os.environ['BASELINE'] = 'OURS'
os.environ['LAYER_INDEX'] = '0'
os.environ['SUBSET_RATIO'] = '0.198'

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import json
import torch
from PIL import Image
from tqdm import tqdm

from llava.model.builder import load_pretrained_model
from llava.constants import *
from llava.mm_utils import tokenizer_image_token
import wandb
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
wandb.init("AAAI", mode="disabled")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20251114)

def load_model():
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path="liuhaotian/llava-v1.5-7b",
        model_base=None,
        model_name="llava",
    )
    # model = model.to(device)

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
    # for i in tqdm(range(1)):
    #     output = model(input_ids=input_ids, images=image_tensor)
    # return output

    start_time = time.perf_counter()

    for i in tqdm(range(1)):
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=True,
            temperature=0.2,
            # max_new_tokens=3,
            max_new_tokens=max_new_tokens,
            use_cache=True
        )
    end_time = time.perf_counter()

    # Before calling batch_decode
    print("Tokenizer vocab size:", tokenizer.vocab_size)
    print("Model config vocab size:", model.config.vocab_size)
    print("output_ids shape:", output_ids.shape)
    print("output_ids max value:", output_ids.max().item())
    print("output_ids min value:", output_ids.min().item())
    print("output_ids:", output_ids)

    output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    print(output)
    print(f"time cost={end_time - start_time}s, output={output}")
    return output

def main():
    tokenizer, model, image_processor, context_len = load_model()
    # from transformers.debug_utils import DebugUnderflowOverflow
    # debug_overflow = DebugUnderflowOverflow(model)

    # return
    image_file = "../../../motivation/australia.jpg"
    system_prompt = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions.\n"
    )
    system_prompt=""

    prompt = system_prompt + "USER: <image>\nWhat's the content of the image? ASSISTANT:"
    image_tensor, input_ids = process_input(image_file, prompt, tokenizer, image_processor)

    output = generate_response(model, tokenizer, image_tensor, input_ids)

if __name__ == "__main__":
    main()
