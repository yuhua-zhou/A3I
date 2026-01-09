#!/bin/bash
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HOME=/mnt/nas_v2/self-define/zhouyuhua/huggingface/
export MASTER_PORT=23981
export WANDB_MODE=offline

RUN_NUM=""

original_model="liuhaotian/llava-v1.5-13b"

deepspeed adallava/train/train.py \
    --deepspeed ../../scripts/zero2.json \
    --lora_enable True \
    --model_name_or_path  ${original_model}\
    --version v1 \
    --data_path ../../playground/data/llava_instruct_150k.json \
    --image_folder ../../playground/data/coco/train2017 \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --freeze_backbone False \
    --bf16 True \
    --num_prefix_layers 16 \
    --token_selecting "none" \
    --scheduler_type "L" \
    --output_dir checkpoints/ada-llava-L-v1.5-13b \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 4 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 40000 \
    --save_total_limit 1 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to none \
    --run_name ada-llava-L-v1.5-13b${RUN_NUM}