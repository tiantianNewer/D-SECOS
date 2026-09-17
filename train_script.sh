# cifar100
# python train.py \
#   --dataset cifar100 \
#   --data-root /home/dell/ltl/Data/dataset/cifar100 \
#   --approx-batch-size 32 \
#   --seed 25 \
#   --epochs 50 \
#   --lr 0.001 \
#   --model-type adapter_radio \


# cub
# python train.py --dataset cub \
#   --data-root /home/dell/ltl/Data/dataset/CUB/CUB_200_2011 \
#   --approx-batch-size 32 \
#   --seed 25 \
#   --model-type adapter_openai \
#   --epochs 100 \
#   --lr 0.001 \

# standfordcars
# python train.py --dataset standfordcars \
#   --data-root /home/dell/ltl/Data/dataset/stanford_cars \
#   --approx-batch-size 32 \
#   --seed 25 \
#   --model-type adapter_radio \
#   --epochs 70 \
#   --lr 0.001 \

# oxfordflowers
python train.py --dataset oxfordflowers \
  --data-root /home/dell/ltl/Data/dataset/oxford_flowers \
  --approx-batch-size 32 \
  --seed 25 \
  --model-type adapter_radio \
  --epochs 50 \
  --lr 0.001 \