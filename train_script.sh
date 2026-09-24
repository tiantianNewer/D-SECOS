# cifar100
# python train.py \
#   --dataset cifar100 \
#   --data-root /home/dell/ltl/Data/dataset/cifar100 \
#   --approx-batch-size 32 \
#   --seed 25 \
#   --epochs 50 \
#   --lr 0.001 \
#   --model-type adapter_radio \


# cub (candidate-routing changed; start a fresh run instead of resuming an old schema)
python train.py --dataset cub \
  --data-root /home/dell/ltl/Data/dataset/CUB/CUB_200_2011 \
  --approx-batch-size 64 \
  --seed 25 \
  --model-type adapter_radio \
  --epochs 70 \
  --lr 0.001 \
  --supplemental-margin 0.005 \
  --pseudo-topk 5
  # --resume /home/dell/ltl/OSSL-Classification/outputs/cub_lbl_50_novel_50_26-09-23_112144/checkpoint_base.pth.tar

# standfordcars
# python train.py --dataset standfordcars \
#   --data-root /home/dell/ltl/Data/dataset/stanford_cars \
#   --approx-batch-size 32 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 70 \
#   --lr 0.001 \

# oxfordflowers
# python train.py --dataset oxfordflowers \
#   --data-root /home/dell/ltl/Data/dataset/oxford_flowers \
#   --approx-batch-size 32 \
#   --seed 25 \
#   --model-type adapter_openai \
#   --epochs 50 \
#   --lr 0.001 \
