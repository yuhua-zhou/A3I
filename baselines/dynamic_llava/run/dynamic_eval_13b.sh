#!/bin/bash
export PYTHONPATH="."

export USE_PATH=/mnt/nas_v2/self-define/zhouyuhua/
export HF_HOME=${USE_PATH}/huggingface
export HF_TOKEN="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"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export CUDA_VISIBLE_DEVICES=2
export PRETRAINED=liuhaotian/llava-v1.5-13b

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

run_eval(){
  local gpu_id=$1
  local task=$2
  local master_port=$((13344 + gpu_id))

  export CUDA_VISIBLE_DEVICES=${gpu_id}

  echo "Start Evaluation ${task} on gpu=${gpu_id}, master_port=${master_port}"
  accelerate launch  --num_processes=1  --main_process_port=${master_port} -m lmms_eval \
      --model llava \
      --model_args pretrained=${PRETRAINED},device_map=auto,model_name=dynamic,model_base=checkpoints/dynamic-llava-13b/ \
      --tasks $task \
      --batch_size 1 \
      --output_path results/dynamic/${task}/
}

gpu_ids=(0 1 2 3 4 5 6 7)
for ((i=0; i<${#tasks[@]}; i+=8)); do
   for j in "${!gpu_ids[@]}"; do
      idx=$((j+i))
      if ((idx>=${#tasks[@]}));then
        break
      fi

      gpu_id=${gpu_ids[$j]}
      task=${tasks[$idx]}

      run_eval "$gpu_id" "$task" &
    done
    wait  # Wait for all tuning and evaluation processes to finish
done


#for ((j=0; j<${#tasks[@]}; j+=1)); do
#  echo "${tasks[$j]}"
#  accelerate launch  --num_processes=1 --main_process_port=12342 -m lmms_eval \
#  --model llava \
#  --model_args pretrained=${PRETRAINED},device_map=auto,model_name=dynamic,model_base=checkpoints/dynamic-llava-13b/ \
#  --tasks ${tasks[$j]} \
#  --batch_size 1 \
#  --output_path results/dynamic/
#  wait  # Wait for all tuning and evaluation processes to finish
#done

#export CUDA_LAUNCH_BLOCKING=1
#export PYTHONFAULTHANDLER=1
#python infer.py
