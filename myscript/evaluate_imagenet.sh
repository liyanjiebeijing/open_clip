torchrun --nproc_per_node=8 -m open_clip_train.main \
    --imagenet-val ./data/imagenet/ILSVRC2012_img_val \
    --model ViT-B-32 \
    --pretrained log_coco_20250929_102231/coco_B32_8gpu/checkpoints/epoch_10.pt