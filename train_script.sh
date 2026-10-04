# cifar100
# python train.py \
#   --dataset cifar100 \
#   --data-root /home/dell/ltl/Data/dataset/cifar100 \
#   --approx-batch-size 64 \
#   --seed 24 \
#   --model-type adapter_radio \
#   --epochs 30 \
#   --lr 0.001 \
#   --supplemental-margin 0.005


# cub
python train.py --dataset cub \
  --data-root /home/dell/ltl/Data/dataset/CUB/CUB_200_2011 \
  --approx-batch-size 64 \
  --seed 10 \
  --model-type adapter_radio \
  --epochs 70 \
  --lr 0.001 \
  --supplemental-margin 0.005
  # --resume /home/dell/ltl/OSSL-Classification/outputs/cub_lbl_50_novel_50_26-09-23_112144/checkpoint_base.pth.tar

# oxfordflowers
# python train.py --dataset oxfordflowers \
#   --data-root /home/dell/ltl/Data/dataset/oxford_flowers \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 20 \
#   --lr 0.001 \
#   --supplemental-margin 0.005

# stanfordcars
# python train.py --dataset stanfordcars \
#   --data-root /home/dell/ltl/Data/dataset/stanford_cars \
#   --approx-batch-size 64 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 70 \
#   --lr 0.001 \
#   --supplemental-margin 0.005
