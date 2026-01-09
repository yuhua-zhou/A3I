import os
import time

import numpy as np

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import json
import argparse
import torch
from PIL import Image
from tqdm import tqdm
from functools import partial

from llava.model.builder import load_pretrained_model
from llava.constants import *
from llava.mm_utils import tokenizer_image_token
from llava.model.language_model.pmod_llava_llama import ModLayer
import wandb
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
wandb.init("AAAI", mode="disabled")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20251114)


def parse_args():
    parser = argparse.ArgumentParser(description='Tuning Pruned LLM')
    parser.add_argument('--pretrained', type=str,
                        default="liuhaotian/llava-v1.5-13b",
                        # default="liuhaotian/llava-v1.5-7b",
                        help='base model name')
    parser.add_argument('--model_name', type=str, default="pmod", help='model name')
    parser.add_argument('--model_base', type=str,
                        # default="checkpoints/llava-v1.5-7b/0820_02_16-llava-v1.5-7b-ft-mod-shiftedcos_decay_0.85_0.15-vision_all-0.5-tanh_0.2_1-pad-pretrain-square",
                        default="checkpoints/llava-v1.5-13b/0909_01_33-llava-v1.5-13b-ft-mod-shiftedcos_decay_0.85_0.15-vision_all-0.5-tanh_0.2_1-pad-pretrain-square",
                        help='model_base')

    args = parser.parse_args()
    return args


def layer_forward_hook(module, args, kwargs, output, process_tokens):
    hidden_states = args[0]

    if isinstance(module, ModLayer):
        kept_tokens = output[-1]
        print(kept_tokens.shape)
        b, s, h = kept_tokens.shape
    else:
        print(hidden_states.shape)
        b, s, h = hidden_states.shape

    process_tokens.append(b * s)


def load_model(args):
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_name=args.model_name,
        model_path=args.pretrained,
        model_base=args.model_base,
    )
    # model = model.to(device)

    global process_tokens
    process_tokens = []

    for layer in model.model.layers:
        layer.register_forward_hook(partial(layer_forward_hook, process_tokens=process_tokens), with_kwargs=True)

    print(model)
    # model.eval()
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
    output = model(input_ids=input_ids, images=image_tensor)

    global process_tokens

    print("Average process tokens = ", np.array(process_tokens).mean())

    return output

    # start_time = time.perf_counter()
    # output_ids = model.generate(
    #     input_ids,
    #     images=image_tensor,
    #     do_sample=True,
    #     temperature=0.2,
    #     max_new_tokens=1,
    #     # max_new_tokens=max_new_tokens,
    #     use_cache=True
    # )
    # end_time = time.perf_counter()
    #
    # global process_tokens
    #
    # print("Average process tokens = ", np.array(process_tokens).mean())
    #
    # output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    # print(output)
    # print(f"time cost={end_time - start_time}s, output={output}")
    # return output


def main(args):
    tokenizer, model, image_processor, context_len = load_model(args)
    image_file = "../../motivation/australia.jpg"

    system_prompt = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions.\n"
    )

    prompt = system_prompt + "USER: <image>\nWhat's the content of the image? ASSISTANT:"
    image_tensor, input_ids = process_input(image_file, prompt, tokenizer, image_processor)

    output = generate_response(model, tokenizer, image_tensor, input_ids)


if __name__ == "__main__":
    args = parse_args()
    main(args)
