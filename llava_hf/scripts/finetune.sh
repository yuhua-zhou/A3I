source scripts/common_setting.sh
export CUDA_VISIBLE_DEVICES=2

base_model=${llava7b}

echo "base_model: ${base_model}"
echo "Lora Config: lora_r=(8),"
current_time=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start tuning on gpu: $CUDA_VISIBLE_DEVICES, $current_time"

#python finetune.py \
#   --base_model ${base_model} \
#   --output_dir tune_log/aaai/ \
#   --lora_r 8 \
#   --cutoff_len 2048 \
#   --num_epochs 2 \
#   --learning_rate 1e-4 \
#   --gradient_accumulation_steps 16 \
#   --batch_size 4 \
#   --layer_cka_path=${layer_cka_path}


accelerate launch --num_processes=1 -m lmms_eval \
  --model llava_hf \
  --model_args "pretrained=${llava7b},device_map=auto,dtype=bfloat16,lora_dir=tune_log/aaai/,layer_cka_path=${layer_cka_path}" \
  --tasks mme,ai2d,mmbench_en_test,pope,vqav2_test,gqa,textvqa,scienceqa,seedbench \
  --batch_size 1 \
  --output_path results/aaai/
#  --tasks mme,textvqa,pope \

