#!/bin/bash
# ===========================================
# DR Classification - Environment Setup
# Ubuntu 22.04 + RTX 4090×2 + Python 3.12
# ===========================================

set -e

echo "=============================================="
echo "DR Classification Environment Setup"
echo "=============================================="

# Check Python version
echo "Checking Python version..."
python --version

# Check if CUDA is available
echo ""
echo "Checking NVIDIA GPU..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    echo "Warning: nvidia-smi not found. Make sure NVIDIA drivers are installed."
fi

# Install PyTorch with CUDA 12.1 (for RTX 4090)
echo ""
echo "Installing PyTorch with CUDA 12.1..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
echo ""
echo "Installing other dependencies..."
pip install numpy pandas pillow scikit-learn
pip install matplotlib seaborn tqdm
pip install timm albumentations opencv-python

# Verify installation
echo ""
echo "=============================================="
echo "Verifying installation..."
echo "=============================================="

python -c "
import torch
import torchvision
import numpy as np

print(f'PyTorch version: {torch.__version__}')
print(f'Torchvision version: {torchvision.__version__}')
print(f'NumPy version: {np.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')

if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'    Memory: {props.total_memory / 1024**3:.1f} GB')
else:
    print('Warning: CUDA not available!')
"

echo ""
echo "=============================================="
echo "Setup complete!"
echo "=============================================="
echo ""
echo "To train with single GPU:"
echo "  python train.py"
echo ""
echo "To train with 2x RTX 4090 (distributed):"
echo "  torchrun --nproc_per_node=2 train.py --mode distributed"
echo ""
echo "To test:"
echo "  python test.py"
