#!/bin/bash
# ===========================================
# DR Classification - Training Script
# Ubuntu 22.04 + RTX 4090×2
# ===========================================

# Default values
MODE="distributed"  # single or distributed
EPOCHS=30
BATCH_SIZE=32
IMAGE_SIZE=384
BACKBONE="efficientnet_b3"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

echo "=============================================="
echo "DR Classification Training"
echo "=============================================="
echo "Mode: $MODE"
echo "Epochs: $EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "Image Size: $IMAGE_SIZE"
echo "Backbone: $BACKBONE"
echo "=============================================="

if [ "$MODE" == "distributed" ]; then
    # Distributed training with 2 GPUs
    echo "Starting distributed training on 2 GPUs..."
    torchrun --nproc_per_node=2 \
        train.py \
        --mode distributed \
        --epochs $EPOCHS \
        --batch-size $BATCH_SIZE \
        --image-size $IMAGE_SIZE \
        --backbone $BACKBONE \
        --no-interactive
else
    # Single GPU training
    echo "Starting single GPU training..."
    python train.py \
        --mode single \
        --epochs $EPOCHS \
        --batch-size $BATCH_SIZE \
        --image-size $IMAGE_SIZE \
        --backbone $BACKBONE
fi
