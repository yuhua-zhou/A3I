import os
import torch

HF_HOME = "/mnt/nas_v2/self-define/zhouyuhua/huggingface"
os.environ["HF_HOME"] = HF_HOME
from transformers import LlavaForConditionalGeneration, AutoProcessor
from PIL import Image
import requests

device = "cuda" if torch.cuda.is_available() else "cpu"
model_id = "llava-hf/llava-1.5-7b-hf"
save_path = f"{HF_HOME}/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/6ceb2ed33cb8f107a781c431fe2e61574da69369"

model = LlavaForConditionalGeneration.from_pretrained(model_id)
model = model.to(torch.bfloat16).to(device)
model.eval()
# print(model)
processor = AutoProcessor.from_pretrained(model_id)

# url = "https://www.ilankelman.org/stopsigns/australia.jpg"
# image = Image.open(requests.get(url, stream=True).raw)

############### generate results ###############

prompt = "USER: <image>\nWhat's the content of the image? ASSISTANT:"
image = Image.open("./australia.jpg")
inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
print("generate results", inputs["input_ids"].shape,
      inputs["pixel_values"].shape)  # torch.Size([1, 597]) torch.Size([1, 3, 336, 336])

generate_ids = model.generate(**inputs, max_new_tokens=128)
result = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
print(result)

############### instruction output ###############
prompt = "USER: <image>\nWhat's the content of the image? ASSISTANT: The image features a city street with a stop sign, a red building."
image = Image.open("./australia.jpg")
inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
print("instruction output", inputs["input_ids"].shape,
      inputs["pixel_values"].shape)  # torch.Size([1, 612]) torch.Size([1, 3, 336, 336])

output = model(**inputs, output_attentions=True, output_hidden_states=True)
torch.save(output, "attn_values.pth")
