#!/bin/bash
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/mnt/nas_v2/self-define/zhouyuhua/huggingface/
export MASTER_PORT=23985
export WANDB_MODE=offline

python arank_analysis.py \
    --model-path liuhaotian/llava-v1.5-7b \
    --question-file ../../playground/data/llava_instruct_80k.json \
    --image-folder ../../playground/data/coco/train2017 \
    --answers-file results/gamma_mod/llava-v1.5-7b.jsonl \
    --single-pred-prompt \
    --temperature 0 \
    --conv-mode vicuna_v1