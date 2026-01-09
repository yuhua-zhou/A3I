import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 或 "true"

import argparse
import torch
import json
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from transformers import AutoProcessor, LlavaProcessor, LlavaForConditionalGeneration
from peft import LoraConfig, get_peft_model, TaskType

from model.modeling_llava import LlavaForConditionalGenerationWithPredictor
from model.dataset import LlavaDataset

import wandb
from accelerate import Accelerator
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

accelerator = Accelerator()
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(20250802)

wandb.init("AAAI", mode="disabled")


def parse_args():
    parser = argparse.ArgumentParser(description='Tuning Pruned LLM')

    # Model Type&Path
    parser.add_argument('--base_model', type=str, default="llava-hf/llava-1.5-7b-hf", help='base model name')
    parser.add_argument('--output_dir', type=str, default="./tune_log/openbookqa/deputy/", help='output directory')

    # Training Hyperparameters
    parser.add_argument('--batch_size', type=int, default=4, help='batch size')
    parser.add_argument('--num_epochs', type=int, default=2, help='number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=16, help='gradient accumulation steps')
    parser.add_argument('--cutoff_len', type=int, default=1024, help='cutoff length')
    # Lora Configuration
    parser.add_argument('--lora_r', type=int, default=8, help='lora r')
    parser.add_argument('--lora_alpha', type=int, default=16, help='lora alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.05, help='lora dropout')
    # parser.add_argument('--lora_target_modules', type=str,
    # default="q_proj,k_proj,v_proj,o_proj,gate_proj,down_proj,up_proj", help='lora target modules')
    parser.add_argument('--lora_target_modules', type=str,
                        default="q_proj,v_proj,up_proj,down_proj", help='lora target modules')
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
    processor = AutoProcessor.from_pretrained(args.base_model)
    # model = LlavaForConditionalGeneration.from_pretrained(args.base_model)
    model = LlavaForConditionalGenerationWithPredictor.from_pretrained(args.base_model)
    model.apply_layer_with_predictor(
        d_model=128,
        proj_dim=128,
        max_tokens=256,
        layer_cka_list=load_layer_cka(args)
    )
    model = model.to(torch.bfloat16).to(device)

    target_modules = [
        n.replace(".weight", "") for n, p in model.named_parameters() if
        any((module in n and "vision_tower" not in n) for module in args.lora_target_modules.split(","))
    ]
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )

    model = get_peft_model(model, config)
    # print(model)

    for n, p in model.named_parameters():
        if "predictor" in n:
            p.requires_grad = True

    model.print_trainable_parameters()
    return model, processor


def save_predictor_parameters(model, output_dir):
    predictor_state = {n: p.detach().cpu() for n, p in model.named_parameters() if "predictor" in n}
    torch.save(predictor_state, os.path.join(output_dir, "predictor.bin"))


def train_model(args, model, processor, train_data):
    from transformers.debug_utils import DebugUnderflowOverflow
    debug_overflow = DebugUnderflowOverflow(model)
    # torch.autograd.set_detect_anomaly(True)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
            num_train_epochs=args.num_epochs,
            logging_steps=1,
            save_strategy="epoch",
            bf16=True,
            # max_steps=2,
            optim="adamw_torch",
            remove_unused_columns=False,  # 让 Trainer 不去掉 pixel_values
            dataloader_num_workers=4,
            report_to="none",  # or "wandb"
        ),
        train_dataset=train_data,
        data_collator=DataCollatorForSeq2Seq(
            processor.tokenizer,
            pad_to_multiple_of=8,
            return_tensors="pt",
            padding=True,
            max_length=args.cutoff_len
        )
    )

    trainer.train()
    model.config.use_cache = False
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    save_predictor_parameters(model, args.output_dir)


def main(args):
    model, processor = load_model(args)
    train_data = LlavaDataset(
        # data_path="LLaVA-Instruct-150K/detail_23k.json",
        # data_path="LLaVA-Instruct-150K/conversation_58k.json",
        data_path="LLaVA-Instruct-150K/llava_instruct_80k.json",
        processor=processor,
        image_folder="LLaVA-Instruct-150K/images/train2017/",
        max_length=args.cutoff_len
    )

    train_model(args, model, processor, train_data)


if __name__ == "__main__":
    args = parse_args()
    main(args)
