################################
# multi gpu
################################

torchrun --nproc_per_node=8 -m open_clip_train.main \
  --train-data "data/coco/annotations/coco_train.tsv" \
  --train-num-samples 590000 \
  --dataset-type csv \
  --csv-img-key filepath \
  --csv-caption-key text \
  --workers 8 \
  --batch-size 128 \
  --precision amp \
  --epochs 10 \
  --model ViT-B-32 \
  --name coco_B32_8gpu \
  --warmup 500 \
  --lr 4e-3 \
  --wd 0.2 \
  --save-frequency 1 \
  --logs "log_coco_$(date +%Y%m%d_%H%M%S)" \
  --report-to tensorboard
  # --imagenet-val ./data/imagenet/ILSVRC2012_img_val


################################
# single gpu
################################

# python -m  open_clip_train.main \
#   --train-data "data/coco/annotations/coco_train.tsv" \
#   --train-num-samples 590000 \
#   --val-data "data/coco/annotations/coco_val.tsv" \
#   --val-num-samples 25000 \
#   --dataset-type csv \
#   --csv-img-key filepath \
#   --csv-caption-key text \
#   --workers 8 \
#   --batch-size 256 \
#   --precision amp \
#   --epochs 5 \
#   --model ViT-B-32 \
#   --name coco_B32 \
#   --warmup 500 \
#   --lr 5e-4 \
#   --wd 0.2 \
#   --save-frequency 1 \
#   --logs "log_coco_$(date +%Y%m%d_%H%M%S)" \
#   --report-to tensorboard  #--imagenet-val ./data/imagenet/ILSVRC2012_img_val
