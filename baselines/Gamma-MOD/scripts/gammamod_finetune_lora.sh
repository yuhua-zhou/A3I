#!/bin/bash
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=6
export HF_HOME=/mnt/nas_v2/self-define/zhouyuhua/huggingface/
export MASTER_PORT=23985
export WANDB_MODE=offline

deepspeed gamma_mod/train/train.py \
    --lora_enable True \
    --capacity_factor 0.5 \
    --mod_enable True  \
    --mod_mode 'arank_mod' \
    --router_aux_loss_coef 0.01 \
    --deepspeed ../../scripts/zero2.json \
    --model_name_or_path liuhaotian/llava-v1.5-7b \
    --version v1 \
    --data_path  ../../playground/data/llava_instruct_80k.json \
    --image_folder ../../playground/data/coco/train2017 \
    --vision_tower openai/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ./checkpoints/mod-llava-hr-7b\
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 50000 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2496 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --is_multipath_encoder True \
    --freeze_vision False \
    --input_image_size 1024

