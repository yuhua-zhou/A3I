source llava_hf/scripts/common_setting.sh
export CUDA_VISIBLE_DEVICES=5

tasks=(
"mme"
"ai2d"
"mmbench_en_dev"
"pope"
"vqav2_val"
"gqa"
"textvqa"
"scienceqa"
"seedbench"
)

for ((j=0; j<${#tasks[@]}; j+=1)); do
  accelerate launch  --num_processes=1 --main_process_port=12346 -m lmms_eval \
  --model llava \
  --model_args pretrained="liuhaotian/llava-v1.5-7b,device_map=auto" \
  --tasks ${tasks[$j]} \
  --batch_size 4 \
  --output_path results/llava/
  wait  # Wait for all tuning and evaluation processes to finish
done



#accelerate launch --num_processes=1 -m lmms_eval \
#  --model llava_hf \
#  --model_args pretrained="${llava7b},device_map=auto" \
#  --tasks mme \
#  --batch_size 1 \
#  --output_path results/llava/

#  --tasks mme,ai2d,mmbench_en_dev,pope,vqav2_val,gqa,textvqa,scienceqa,seedbench \