import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import json
import torch
from PIL import Image

from llava.model.builder import load_pretrained_model
from llava.constants import *
from llava.mm_utils import tokenizer_image_token
import wandb
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
wandb.init("AAAI", mode="disabled")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20250802)

def load_model():
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path="liuhaotian/llava-v1.5-7b",
        model_base="checkpoints/llava-v1.5-7b/0820_02_16-llava-v1.5-7b-ft-mod-shiftedcos_decay_0.85_0.15-vision_all-0.5-tanh_0.2_1-pad-pretrain-square",
        model_name="pmod"
    )

    # model = model.to(device)
    # print(model)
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
    # output = model(input_ids=input_ids, images=image_tensor)
    # return output

    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        do_sample=True,
        temperature=0.2,
        max_new_tokens=max_new_tokens,
        use_cache=True
    )

    output = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    print("output_ids=", output_ids)
    print("output=", output)
    return output

def main():
    tokenizer, model, image_processor, context_len = load_model()

    # for n, p in model.named_parameters():
    #     print(n, p.dtype, p.device)
    #
    # return
    from transformers.debug_utils import DebugUnderflowOverflow
    debug_overflow = DebugUnderflowOverflow(model)

    image_file = "../../motivation/australia.jpg"
    prompt = "USER: <image>\nWhat's the content of the image? ASSISTANT:"
    image_tensor, input_ids = process_input(image_file, prompt, tokenizer, image_processor)

    output = generate_response(model, tokenizer, image_tensor, input_ids)

if __name__ == "__main__":
    main()
