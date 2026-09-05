# cifar100
python train.py \
  --dataset cifar100 \
  --data-root /home/dell/ltl/Data/dataset/cifar100 \
  --batch-size 32 \
  --seed 25 \
  --epochs 50 \
  --lr 0.001 \
  # --model-type adapter_radio \
  # --attnres-block-size 6 \
  # --no-adapter


# cub
# python train.py --dataset cub \
#   --data-root /home/dell/ltl/Data/dataset/CUB/CUB_200_2011 \
#   --batch-size 32 \
#   --seed 25 \
#   --model-type adapter_openai \
#   --epochs 100 \
#   --lr 0.001 \
  # --attnres-block-size 6 \
  # --no-adapter
