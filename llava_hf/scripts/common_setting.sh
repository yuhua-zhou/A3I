#!/bin/bash
export PYTHONPATH="."

export USE_PATH=/mnt/nas_v2/self-define/zhouyuhua/
export HF_HOME=${USE_PATH}/huggingface

export HF_TOKEN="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"
export HF_HUB_ENABLE_HF_TRANSFER="1"
#export OPENAI_API_KEY="<YOUR_API_KEY>"
#export REKA_API_KEY="<YOUR_API_KEY>"

llava7b=${USE_PATH}/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/6ceb2ed33cb8f107a781c431fe2e61574da69369
layer_cka_path="motivation/llava7b_coco_cka.json&motivation/llava7b_vqa_cka.json"