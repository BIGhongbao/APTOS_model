"""
DR Classification Training Script
训练脚本 - 保存模型权重
Supports: Single GPU (AMSF-Net) / Multi-GPU (DDP)
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from src.data.split import DataSplitter
from src.data.dataset import DRDataset
from src.models.amsf_net import get_amsf_model
from src.augmentation import ClassBalancedSampler, ProgressiveAugmentation
from src.utils.metrics import quadratic_weighted_kappa


def parse_args():
    parser = argparse.ArgumentParser(description='DR Classification Training')
    
    # Mode
    parser.add_argument('--mode', type=str, default='single', 
                       choices=['single', 'distributed'])
    
    # Data
    parser.add_argument('--image-dir', type=str, default=None,
                       help='Path to image directory')
    parser.add_argument('--train-csv', type=str, default=None,
                       help='Path to training CSV file')
    parser.add_argument('--test-size', type=float, default=0.2)
    
    # Model
    parser.add_argument('--backbone', type=str, default='efficientnet_b3')
    parser.add_argument('--image-size', type=int, default=384)
    
    # Training
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--num-workers', type=int, default=4)
    
    # Output
    parser.add_argument('--save-dir', type=str, default='checkpoints')
    
    # Interactive mode
    parser.add_argument('--no-interactive', action='store_true',
                       help='Disable interactive prompts')
    
    return parser.parse_args()


def get_user_input(prompt, default=None):
    """Get user input with optional default value."""
    if default:
        user_input = input(f"{prompt} [{default}]: ").strip()
        return user_input if user_input else default
    else:
        while True:
            user_input = input(f"{prompt}: ").strip()
            if user_input:
                return user_input
            print("This field is required. Please enter a value.")


def validate_path(path, path_type='file'):
    """Validate if path exists."""
    if path_type == 'file':
        return os.path.isfile(path)
    elif path_type == 'dir':
        return os.path.isdir(path)
    return False


def interactive_setup(args):
    """Interactive setup for data paths."""
    print("\n" + "=" * 60)
    print("DR Classification Training - Interactive Setup")
    print("=" * 60)
    
    # Get image directory
    if args.image_dir is None:
        while True:
            args.image_dir = get_user_input(
                "请输入图片文件夹路径 (Image directory path)",
                default='data/image'
            )
            if validate_path(args.image_dir, 'dir'):
                print(f"✓ 图片目录有效: {args.image_dir}")
                break
            else:
                print(f"✗ 目录不存在: {args.image_dir}")
                retry = input("是否重新输入? (y/n) [y]: ").strip().lower()
                if retry == 'n':
                    print("使用指定路径，请确保训练前目录存在。")
                    break
    
    # Get training CSV
    if args.train_csv is None:
        while True:
            args.train_csv = get_user_input(
                "请输入训练CSV文件路径 (Training CSV path)",
                default='data/train.csv'
            )
            if validate_path(args.train_csv, 'file'):
                print(f"✓ CSV文件有效: {args.train_csv}")
                break
            else:
                print(f"✗ 文件不存在: {args.train_csv}")
                retry = input("是否重新输入? (y/n) [y]: ").strip().lower()
                if retry == 'n':
                    print("使用指定路径，请确保训练前文件存在。")
                    break
    
    # Get save directory
    args.save_dir = get_user_input(
        "请输入模型保存目录 (Model save directory)",
        default=args.save_dir
    )
    
    print("\n" + "-" * 40)
    print("配置确认 (Configuration):")
    print(f"  图片目录: {args.image_dir}")
    print(f"  训练CSV: {args.train_csv}")
    print(f"  保存目录: {args.save_dir}")
    print("-" * 40)
    
    confirm = input("\n确认开始训练? (y/n) [y]: ").strip().lower()
    if confirm == 'n':
        print("训练已取消。")
        sys.exit(0)
    
    return args


# ============== Distributed Training Utils ==============
def setup_distributed():
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    else:
        rank, world_size, local_rank = 0, 1, 0
    return rank, world_size, local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


# ============== Loss Function ==============
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss
        return focal_loss.mean()


# ============== Training Functions ==============
def train_epoch(model, loader, criterion, optimizer, scaler, device, rank=0):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    pbar = tqdm(loader, desc='Training', disable=(rank != 0))
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            elif isinstance(outputs, tuple):
                outputs = outputs[0]  # class_logits
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if rank == 0:
            pbar.set_postfix(loss=f'{loss.item():.4f}', acc=f'{correct/total:.4f}')
    
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device, rank=0):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    
    pbar = tqdm(loader, desc='Validating', disable=(rank != 0))
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            elif isinstance(outputs, tuple):
                outputs = outputs[0]  # class_logits
            loss = criterion(outputs, labels)
        
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    kappa = quadratic_weighted_kappa(all_labels, all_preds)
    
    return total_loss / len(all_labels), accuracy, kappa


def main():
    args = parse_args()
    
    # Setup
    if args.mode == 'distributed':
        rank, world_size, local_rank = setup_distributed()
        device = torch.device(f'cuda:{local_rank}')
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Interactive setup (only on rank 0)
    if rank == 0 and not args.no_interactive:
        args = interactive_setup(args)
    
    # Broadcast args in distributed mode
    if world_size > 1:
        dist.barrier()
    
    if rank == 0:
        print("\n" + "=" * 60)
        print("DR Classification Training")
        print("=" * 60)
        print(f"Mode: {args.mode}")
        print(f"Device: {device}")
        print(f"GPUs: {world_size}")
        print(f"Batch Size: {args.batch_size} x {world_size} = {args.batch_size * world_size}")
        print("=" * 60)
    
    # Data - use directory of train_csv for split files
    data_dir = os.path.dirname(args.train_csv)
    train_split_csv = os.path.join(data_dir, 'train_split.csv')
    test_split_csv = os.path.join(data_dir, 'test_split.csv')
    
    if not os.path.exists(train_split_csv):
        if rank == 0:
            splitter = DataSplitter(args.train_csv, test_size=args.test_size)
            splitter.split()
            splitter.save_splits(train_split_csv, test_split_csv)
        if world_size > 1:
            dist.barrier()
    
    train_df = pd.read_csv(train_split_csv)
    val_df = pd.read_csv(test_split_csv)
    
    # Augmentation
    prog_aug = ProgressiveAugmentation(
        image_size=args.image_size,
        max_epochs=args.epochs
    )
    
    train_dataset = DRDataset(train_df, args.image_dir, prog_aug.get_transform(True))
    val_dataset = DRDataset(val_df, args.image_dir, prog_aug.get_transform(False))
    
    # Sampler
    if args.mode == 'distributed':
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        train_labels = train_df['diagnosis'].values
        train_sampler = ClassBalancedSampler(train_dataset, train_labels)
        val_sampler = None
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=train_sampler, num_workers=args.num_workers,
        pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        sampler=val_sampler, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    
    if rank == 0:
        print(f"Train: {len(train_dataset)} | Validation: {len(val_dataset)}")
    
    # Model
    model = get_amsf_model(
        num_classes=5, backbone=args.backbone,
        pretrained=True, device=str(device)
    )
    
    if args.mode == 'distributed':
        model = DDP(model, device_ids=[local_rank])
    
    if rank == 0:
        params = sum(p.numel() for p in model.parameters())
        print(f"Model: AMSF-Net ({params:,} params)")
    
    # Loss & Optimizer
    class_counts = train_df['diagnosis'].value_counts().sort_index().values
    weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
    weights = (weights / weights.sum() * 5).to(device)
    
    criterion = FocalLoss(alpha=weights, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda')
    
    # Training
    os.makedirs(args.save_dir, exist_ok=True)
    best_kappa = 0
    
    for epoch in range(1, args.epochs + 1):
        if hasattr(train_sampler, 'set_epoch'):
            train_sampler.set_epoch(epoch)
        
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, rank
        )
        val_loss, val_acc, kappa = validate(
            model, val_loader, criterion, device, rank
        )
        scheduler.step()
        
        if rank == 0:
            print(f"\nEpoch {epoch}/{args.epochs}")
            print(f"Train: loss={train_loss:.4f}, acc={train_acc:.4f}")
            print(f"Val: loss={val_loss:.4f}, acc={val_acc:.4f}, kappa={kappa:.4f}")
            
            # Save latest model
            save_model = model.module if hasattr(model, 'module') else model
            torch.save({
                'epoch': epoch,
                'model_state_dict': save_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'kappa': kappa,
                'args': vars(args),
            }, os.path.join(args.save_dir, 'latest_model.pth'))
            
            # Save best model
            if kappa > best_kappa:
                best_kappa = kappa
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': save_model.state_dict(),
                    'kappa': kappa,
                    'args': vars(args),
                }, os.path.join(args.save_dir, 'best_model.pth'))
                print(f"✓ Best model saved! Kappa: {kappa:.4f}")
    
    if rank == 0:
        print(f"\n{'='*60}")
        print(f"Training Complete! Best Kappa: {best_kappa:.4f}")
        print(f"Model saved to: {args.save_dir}/best_model.pth")
        print(f"{'='*60}")
    
    if args.mode == 'distributed':
        cleanup_distributed()


if __name__ == '__main__':
    main()
