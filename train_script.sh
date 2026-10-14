# 自动挑显存最多的卡
FREE_GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
  | sort -k2 -n | head -1 | cut -d',' -f1 | tr -d ' ')
export CUDA_VISIBLE_DEVICES=$FREE_GPU
echo "using physical GPU $FREE_GPU"

# cifar10
# python train.py \
#   --dataset cifar10 \
#   --data-root ~/ltl/Data/dataset/cifar10 \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 30 \
#   --lr 0.001 \
#   --supplemental-margin 0.005

# cifar100
# python train.py \
#   --dataset cifar100 \
#   --data-root ~/ltl/Data/dataset/cifar100 \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 30 \
#   --lr 0.001 \
#   --supplemental-margin 0.003 \
  # --resume /mnt/nvme0_data/stu006/ltl/greaterIEncoder4clip_AttnresLora/outputs/cifar100_adapter_radio_projection_adapter_SupplementS_pseudoNewTopk/checkpoint_base.pth.tar

# imagenet100
python train.py \
  --dataset imagenet100 \
  --data-root ~/ltl/Data/dataset/imagenet100_cmc \
  --approx-batch-size 128 \
  --seed 24 \
  --model-type adapter_openai \
  --epochs 50 \
  --lr 0.001 \
  --supplemental-margin 0.005

# cub
# python train.py --dataset cub \
#   --data-root ~/ltl/Data/dataset/CUB/CUB_200_2011 \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 70 \
#   --lr 0.001 \
#   --supplemental-margin 0.003
  # --resume ~/ltl/OSSL-Classification/outputs/cub_lbl_50_novel_50_26-09-23_112144/checkpoint_base.pth.tar

# oxfordflowers
# python train.py --dataset oxfordflowers \
#   --data-root ~/ltl/Data/dataset/oxford_flowers \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 20 \
#   --lr 0.001 \
#   --supplemental-margin 0.005

# stanfordcars
# python train.py --dataset stanfordcars \
#   --data-root ~/ltl/Data/dataset/stanford_cars \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 70 \
#   --lr 0.001 \
#   --supplemental-margin 0.003

# dynamic_pseudo_heatmap.py
# python dynamic_pseudo_heatmap.py \
#   --checkpoint ./outputs/cub_adapter_radio_projection_adapter_SupplementS_pseudoNewTopK2/model_best_base.pth.tar \
#   --dataset cifar10 \
#   --data-root ~/ltl/Data/dataset/cifar10 \
#   --output-dir ~/ltl/greaterIEncoder4clip_AttnresLora/outputs/heatmap