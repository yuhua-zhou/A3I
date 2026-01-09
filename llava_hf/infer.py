import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import json
import argparse
import torch
from PIL import Image
from transformers import AutoProcessor
from peft import PeftModel

from llava_hf.model.modeling_llava import LlavaForConditionalGenerationWithPredictor

import wandb
from accelerate import Accelerator
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

accelerator = Accelerator()
device = "cuda:2" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20250802)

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

def load_model(args):
    model = LlavaForConditionalGenerationWithPredictor.from_pretrained(args.base_model)

    model.apply_layer_with_predictor(
        d_model=128,
        proj_dim=128,
        max_tokens=256,
        layer_cka_list=load_layer_cka(args)
    )

    model = model.to(torch.bfloat16).to(device)
    model = PeftModel.from_pretrained(model, args.output_dir)

    predictor_path = args.output_dir + "predictor.bin"
    state = torch.load(predictor_path)
    model.load_state_dict(state, strict=False)

    model.eval()
    processor = AutoProcessor.from_pretrained(args.base_model)

    return model, processor

def main(args):
    model, processor = load_model(args)

    prompt = "USER: <image>\nWhat's the content of the image? ASSISTANT:"
    image = Image.open("../motivation/australia.jpg")
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)

    print("process results ", inputs["input_ids"].shape,
          inputs["pixel_values"].shape)  # torch.Size([1, 597]) torch.Size([1, 3, 336, 336])

    # output = model(**inputs, use_cache=False)
    generate_ids = model.generate(**inputs, max_new_tokens=64, use_cache=False)
    print("generate ids=", generate_ids.shape)
    result = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    print(result)

if __name__ == "__main__":
    args = parse_args()
    main(args)
