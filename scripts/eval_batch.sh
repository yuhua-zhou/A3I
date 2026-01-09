#!/bin/bash
export PYTHONPATH="."

export USE_PATH=/mnt/nas_v2/self-define/zhouyuhua/
export HF_HOME=${USE_PATH}/huggingface
export HF_TOKEN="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"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export PRETRAINED=liuhaotian/llava-v1.5-7b

#batch_sizes=(1 2 4 8 16)
#gpu_ids=(3 4 5 6 7)

batch_sizes=(16)
gpu_ids=(0)

run_eval(){
  local gpu_id=$1
  local batch_size=$2
  local port=$((11547+gpu_id))

  CUDA_VISIBLE_DEVICES=${gpu_id} accelerate launch --num_processes=1 --main_process_port=${port} -m lmms_eval \
  --model llava \
  --model_args pretrained=${PRETRAINED},device_map=auto \
  --tasks mme \
  --batch_size ${batch_size} \
  --output_path results/llava/batch/${batch_size}/

  CUDA_VISIBLE_DEVICES=${gpu_id} accelerate launch --num_processes=1 --main_process_port=${port} -m lmms_eval \
  --model llava \
  --model_args pretrained=${PRETRAINED},device_map=auto \
  --tasks gqa \
  --batch_size ${batch_size} \
  --output_path results/llava/batch/${batch_size}/

  CUDA_VISIBLE_DEVICES=${gpu_id} accelerate launch --num_processes=1 --main_process_port=${port} -m lmms_eval \
  --model llava \
  --model_args pretrained=${PRETRAINED},device_map=auto \
  --tasks pope \
  --batch_size ${batch_size} \
  --output_path results/llava/batch/${batch_size}/

  CUDA_VISIBLE_DEVICES=${gpu_id} accelerate launch --num_processes=1 --main_process_port=${port} -m lmms_eval \
  --model llava \
  --model_args pretrained=${PRETRAINED},device_map=auto \
  --tasks ai2d \
  --batch_size ${batch_size} \
  --output_path results/llava/batch/${batch_size}/
}

for ((j=0; j<${#batch_sizes[@]}; j+=1)); do
  batch_size=${batch_sizes[$j]}
  gpu_id=${gpu_ids[$j]}
  run_eval "${gpu_id}" "${batch_size}" &
done
wait  # Wait for all tuning and evaluation processes to finish


