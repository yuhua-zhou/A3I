#!/bin/bash
export PYTHONPATH="."

export USE_PATH=/mnt/nas_v2/self-define/zhouyuhua/
export HF_HOME=${USE_PATH}/huggingface
export HF_TOKEN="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"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export CUDA_VISIBLE_DEVICES=2
export PRETRAINED=liuhaotian/llava-v1.5-7b
#export PRETRAINED=liuhaotian/llava-v1.5-13b

tasks=(
"mme" # batch = 16
"ai2d" # batch = 16
"mmbench_en_dev" # batch = 16
"pope" # batch = 16
"vqav2_val" # batch = 16
"gqa" # batch = 16
"textvqa_val" # batch = 16
"seedbench" # batch = 16
"scienceqa"  # batch = 1
)

batch_sizes=(
4 4 4 4 16 4 4 4 1
)

export CUDA_LAUNCH_BLOCKING=1
export PYTHONFAULTHANDLER=1

for ((j=0; j<${#tasks[@]}; j+=1)); do
  echo "${tasks[$j]}"
  accelerate launch  --num_processes=1 --main_process_port=12342 -m lmms_eval \
  --model llava \
  --model_args pretrained=${PRETRAINED},device_map=auto,model_name=dynamic,model_base=checkpoints/dynamic-llava-7b/ \
  --tasks ${tasks[$j]} \
  --batch_size 1 \
  --output_path results/dynamic/
  wait  # Wait for all tuning and evaluation processes to finish
done

#export CUDA_LAUNCH_BLOCKING=1
#export PYTHONFAULTHANDLER=1
#python infer.py
