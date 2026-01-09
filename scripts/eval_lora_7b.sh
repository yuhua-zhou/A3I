#!/bin/bash
export PYTHONPATH="."

export USE_PATH=/mnt/nas_v2/self-define/zhouyuhua/
export HF_HOME=${USE_PATH}/huggingface
export HF_TOKEN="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"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export CUDA_VISIBLE_DEVICES=0
export PRETRAINED=liuhaotian/llava-v1.5-7b
#export PRETRAINED=liuhaotian/llava-v1.5-13b

tasks=(
"mme"
"ai2d"
"mmbench_en_dev"
"pope"
#"vqav2_val"
#"gqa"
#"textvqa_val"
#"seedbench"
#"scienceqa"
)


for ((j=0; j<${#tasks[@]}; j+=1)); do
  accelerate launch --num_processes=1 --main_process_port=12340 -m lmms_eval \
  --model llava \
  --model_args pretrained=${PRETRAINED},device_map=auto,model_name=lora_llava,model_base=checkpoints/llava-1.5-7b-finetune_lora \
  --tasks ${tasks[$j]} \
  --batch_size 1 \
  --output_path results/lora/
  wait  # Wait for all tuning and evaluation processes to finish
done



