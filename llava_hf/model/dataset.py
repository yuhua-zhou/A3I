import os, torch, re
import torch
import json
import os
import time
from typing import Dict

from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, LlamaTokenizerFast, LlavaProcessor

class LlavaDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
            self,
            data_path: str,
            processor,
            image_folder: str,
            max_length: int = 1024
    ):
        super().__init__()
        list_data_dict = json.load(open(data_path, "r"))

        self.max_length = max_length
        self.processor = processor
        self.image_folder = image_folder
        self.list_data_dict = [
            {**data, "image": data["image"].replace("coco/train2017/", "")} for data in list_data_dict if
            ("image" in data and os.path.exists(image_folder + data["image"].replace("coco/train2017/", "")))
        ]

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        '''
            {
            "id": "000000442786",
            "image": "000000442786.jpg",
            "conversations": [
              {
                "from": "human",
                "value": "What do you see happening in this image?\n<image>"
              },
              {
                "from": "gpt",
                "value": "The scene depicts a lively plaza area with several people walking and enjoying their time. A man is standing in the plaza with his legs crossed, holding a kite in his hand. The kite has multiple sections attached to it, spread out in various directions as if ready for flight.\n\nNumerous people are scattered throughout the plaza, walking and interacting with others. Some of these individuals are carrying handbags, and others have backpacks. The image captures the casual, social atmosphere of a bustling plaza on a nice day."
              }
            ]
          }
        '''

        instance = self.list_data_dict[i]

        image_file = instance["image"]  # .replace("coco/train2017/", "")
        image = Image.open(os.path.join(self.image_folder, image_file)).convert("RGB")
        conversations = instance["conversations"]

        system_prompt = (
            "A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions.\n"
        )

        prompt_parts = [system_prompt]

        for turn in conversations:
            turn_value = turn["value"]
            if turn["from"] == "human":
                prompt_parts.append("USER: " + turn_value + " ")
            else:
                prompt_parts.append("ASSISTANT: " + turn_value + self.processor.tokenizer.eos_token)

        full_prompt_text = "".join(prompt_parts)

        inputs = self.processor(
            text=full_prompt_text,
            images=image,
            return_tensors="pt",
            add_special_tokens=True
            # padding="max_length",
            # truncation=True,
            # max_length=self.max_length
        )

        input_ids = inputs["input_ids"][0]
        pixel_values = inputs["pixel_values"][0]

        num_image_tokens = (input_ids == 32000).sum().item()

        labels = input_ids.clone()

        current_token_idx = 0

        # 1. Mask system prompt
        # Re-tokenize the system prompt part *exactly* as it was fed to the main processor call.
        system_prompt_tokens = self.processor.tokenizer(
            system_prompt,
            return_tensors="pt",
            add_special_tokens=False
        ).input_ids[0]

        # print("system", system_prompt_tokens)

        has_bos = self.processor.tokenizer.bos_token_id is not None and \
                  input_ids[0] == self.processor.tokenizer.bos_token_id

        if has_bos:
            labels[0] = -100  # Mask BOS token if present
            current_token_idx = 1  # Start masking from the token after BOS

        # Mask system prompt (if not already part of a template handled by processor)
        len_system_prompt_tokens = len(system_prompt_tokens)
        if current_token_idx + len_system_prompt_tokens <= self.max_length:
            labels[current_token_idx: current_token_idx + len_system_prompt_tokens] = -100
        current_token_idx += len_system_prompt_tokens

        # 2. Mask user turns, keep assistant turns
        for turn in conversations:
            if current_token_idx >= self.max_length:  # Stop if we exceed max_length
                break

            turn_value = turn["value"]
            turn_value = turn_value.replace(self.processor.image_token, self.processor.image_token * num_image_tokens)

            if turn["from"] == "human":
                # Format exactly as in full_prompt_text construction
                turn_text = "\nUSER: " + turn_value + " ASSISTANT:"
                turn_tokens = self.processor.tokenizer(
                    turn_text,
                    return_tensors="pt",
                    add_special_tokens=False
                ).input_ids[0]
                turn_tokens = turn_tokens[2:]
                len_turn_tokens = len(turn_tokens)

                end_idx = min(self.max_length, current_token_idx + len_turn_tokens)
                labels[current_token_idx: end_idx] = -100
                # print("human: ", current_token_idx, len_turn_tokens, end_idx, turn_tokens)
                current_token_idx += len_turn_tokens

            else:  # assistant
                # Format exactly as in full_prompt_text construction
                turn_text = turn_value + self.processor.tokenizer.eos_token
                turn_tokens = self.processor.tokenizer(
                    turn_text,
                    return_tensors="pt",
                    add_special_tokens=False
                ).input_ids[0]
                len_turn_tokens = len(turn_tokens)

                # Assistant tokens are targets, so no change to labels (they are cloned from input_ids)
                # print("gpt: ", current_token_idx, len_turn_tokens, current_token_idx + len_turn_tokens,
                #       turn_tokens)
                current_token_idx += len_turn_tokens

        # 3. Mask any remaining padding tokens in labels
        # If input_ids were padded, clone would copy pad_token_id. These should be -100.
        if self.processor.tokenizer.pad_token_id is not None:
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

        # 4. If truncation happened, ensure any part of label beyond actual content but before padding is -100
        if current_token_idx < self.max_length:
            labels[current_token_idx:] = -100

        return {
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixel_values
        }

if __name__ == "__main__":
    from tqdm import tqdm

    device = "cuda:0"
    model_id = "/mnt/nas_v2/self-define/zhouyuhua/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/6ceb2ed33cb8f107a781c431fe2e61574da69369/"
    processor = AutoProcessor.from_pretrained(model_id)

    dataset_list = [
        # "detail_23k",
        "conversation_58k",
        "complex_reasoning_77k",
        "llava_instruct_80k",
        "llava_instruct_150k",
        "llava_v1_5_mix665k"
    ]

    # start_time = time.time()
    # dataset = LlavaDataset(
    #     processor=processor,
    #     data_path="/mnt/nas_v2/self-define/zhouyuhua/A3I/LLaVA-Instruct-150K/" + dataset_list[0] + ".json",
    #     image_folder="/mnt/nas_v2/self-define/zhouyuhua/A3I/LLaVA-Instruct-150K/images/train2017/",
    # )
    #
    # data = dataset[6]
    # input_ids = data["input_ids"]
    # labels = data["labels"]
    #
    # import sys
    #
    # torch.set_printoptions(threshold=sys.maxsize)
    # print(input_ids.shape, input_ids)
    # print(labels.shape, labels)

    # prefix = "hello.\n"
    # system_prompt1 = prefix + "USER: how are you"
    # input_ids = processor.tokenizer(system_prompt1, add_special_tokens=False)["input_ids"]
    # print(input_ids)
    #
    # system_prompt2 = processor.tokenizer.bos_token + "USER: how are you"
    # a = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
    # b = processor.tokenizer(system_prompt2, add_special_tokens=False)["input_ids"]
    # print(a + b)

    for dataset_name in dataset_list:
        start_time = time.time()
        dataset = LlavaDataset(
            processor=processor,
            data_path="/mnt/nas_v2/self-define/zhouyuhua/A3I/LLaVA-Instruct-150K/" + dataset_name + ".json",
            image_folder="/mnt/nas_v2/self-define/zhouyuhua/A3I/LLaVA-Instruct-150K/images/train2017/",
        )

        data = dataset[6]
        input_ids = data["input_ids"]
        labels = data["labels"]

        print(input_ids.shape, labels.shape)

        max_seq_length = 0
        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            max_seq_length = max(data["input_ids"].shape[0], max_seq_length)

        time_cost = time.time() - start_time
        print(f"len = {len(dataset)}, max_seq_length = {max_seq_length}, time_cost={time_cost}s")
