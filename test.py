"""
DR Classification Test Script
测试脚本 - 加载权重进行评估
"""
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import DRDataset
from src.models.amsf_net import get_amsf_model
from src.augmentation import ProgressiveAugmentation
from src.utils.metrics import (
    calculate_metrics, quadratic_weighted_kappa,
    print_classification_report, plot_confusion_matrix
)


def parse_args():
    parser = argparse.ArgumentParser(description='DR Classification Testing')
    
    # Data
    parser.add_argument('--image-dir', type=str, default=None,
                       help='Path to image directory')
    parser.add_argument('--test-csv', type=str, default=None,
                       help='Path to test CSV file')
    
    # Model
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--backbone', type=str, default='efficientnet_b3')
    parser.add_argument('--image-size', type=int, default=384)
    
    # Testing
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    
    # Output
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--save-predictions', action='store_true',
                       help='Save predictions to CSV file')
    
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
    print("DR Classification Testing - Interactive Setup")
    print("=" * 60)
    
    # Get checkpoint path
    if args.checkpoint is None:
        while True:
            args.checkpoint = get_user_input(
                "请输入模型权重文件路径 (Checkpoint path)",
                default='checkpoints/best_model.pth'
            )
            if validate_path(args.checkpoint, 'file'):
                print(f"✓ 权重文件有效: {args.checkpoint}")
                break
            else:
                print(f"✗ 文件不存在: {args.checkpoint}")
                retry = input("是否重新输入? (y/n) [y]: ").strip().lower()
                if retry == 'n':
                    print("错误: 权重文件必须存在才能进行测试。")
                    sys.exit(1)
    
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
                    print("使用指定路径，请确保测试前目录存在。")
                    break
    
    # Get test CSV
    if args.test_csv is None:
        while True:
            args.test_csv = get_user_input(
                "请输入测试CSV文件路径 (Test CSV path)",
                default='data/test_split.csv'
            )
            if validate_path(args.test_csv, 'file'):
                print(f"✓ CSV文件有效: {args.test_csv}")
                break
            else:
                print(f"✗ 文件不存在: {args.test_csv}")
                retry = input("是否重新输入? (y/n) [y]: ").strip().lower()
                if retry == 'n':
                    print("使用指定路径，请确保测试前文件存在。")
                    break
    
    # Get output directory
    args.output_dir = get_user_input(
        "请输入结果保存目录 (Output directory)",
        default=args.output_dir
    )
    
    # Ask about saving predictions
    save_pred = input("是否保存预测结果到CSV? (y/n) [n]: ").strip().lower()
    args.save_predictions = (save_pred == 'y')
    
    print("\n" + "-" * 40)
    print("配置确认 (Configuration):")
    print(f"  权重文件: {args.checkpoint}")
    print(f"  图片目录: {args.image_dir}")
    print(f"  测试CSV: {args.test_csv}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  保存预测: {'是' if args.save_predictions else '否'}")
    print("-" * 40)
    
    confirm = input("\n确认开始测试? (y/n) [y]: ").strip().lower()
    if confirm == 'n':
        print("测试已取消。")
        sys.exit(0)
    
    return args


@torch.no_grad()
def test(model, loader, device):
    """Run inference on test set."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_ids = []
    
    pbar = tqdm(loader, desc='Testing')
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        
        with torch.amp.autocast('cuda'):
            outputs = model(images)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            elif isinstance(outputs, tuple):
                outputs = outputs[0]  # class_logits
        
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.append(probs.cpu().numpy())
    
    all_probs = np.concatenate(all_probs, axis=0)
    
    return np.array(all_labels), np.array(all_preds), all_probs


def main():
    args = parse_args()
    
    # Interactive setup
    if not args.no_interactive:
        args = interactive_setup(args)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("\n" + "=" * 60)
    print("DR Classification Testing")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print("=" * 60)
    
    # Check checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        return
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Get model config from checkpoint if available
    if 'args' in checkpoint:
        saved_args = checkpoint['args']
        backbone = saved_args.get('backbone', args.backbone)
        image_size = saved_args.get('image_size', args.image_size)
        print(f"Using saved config: backbone={backbone}, image_size={image_size}")
    else:
        backbone = args.backbone
        image_size = args.image_size
    
    # Create model
    model = get_amsf_model(
        num_classes=5, backbone=backbone,
        pretrained=False, device=str(device)
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded successfully!")
    if 'epoch' in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    if 'kappa' in checkpoint:
        print(f"Checkpoint kappa: {checkpoint['kappa']:.4f}")
    
    # Data
    test_csv = args.test_csv
    
    if not os.path.exists(test_csv):
        print(f"Error: Test CSV not found at {test_csv}")
        return
    
    test_df = pd.read_csv(test_csv)
    print(f"\nTest samples: {len(test_df)}")
    
    # Transform
    prog_aug = ProgressiveAugmentation(image_size=image_size, max_epochs=1)
    test_transform = prog_aug.get_transform(is_train=False)
    
    test_dataset = DRDataset(test_df, args.image_dir, test_transform)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Run inference
    print("\nRunning inference...")
    labels, preds, probs = test(model, test_loader, device)
    
    # Calculate metrics
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    
    metrics = calculate_metrics(labels, preds)
    kappa = quadratic_weighted_kappa(labels, preds)
    
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['precision_macro']:.4f}")
    print(f"Macro Recall: {metrics['recall_macro']:.4f}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    print(f"Quadratic Weighted Kappa: {kappa:.4f}")
    
    # Print detailed report
    print_classification_report(labels, preds)
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save confusion matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(labels, preds, cm_path)
    
    # Save predictions if requested
    if args.save_predictions:
        results_df = test_df.copy()
        results_df['prediction'] = preds
        results_df['correct'] = (labels == preds).astype(int)
        
        # Add probability columns
        for i in range(5):
            results_df[f'prob_class_{i}'] = probs[:, i]
        
        pred_path = os.path.join(args.output_dir, 'predictions.csv')
        results_df.to_csv(pred_path, index=False)
        print(f"\nPredictions saved to {pred_path}")
    
    # Save metrics summary
    metrics_summary = {
        'accuracy': metrics['accuracy'],
        'precision_macro': metrics['precision_macro'],
        'recall_macro': metrics['recall_macro'],
        'f1_macro': metrics['f1_macro'],
        'kappa': kappa,
        'checkpoint': args.checkpoint,
        'test_samples': len(test_df)
    }
    
    metrics_path = os.path.join(args.output_dir, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write("DR Classification Test Results\n")
        f.write("=" * 40 + "\n\n")
        for key, value in metrics_summary.items():
            if isinstance(value, float):
                f.write(f"{key}: {value:.4f}\n")
            else:
                f.write(f"{key}: {value}\n")
    print(f"Metrics saved to {metrics_path}")
    
    print(f"\n{'='*60}")
    print("Testing Complete!")
    print(f"Results saved to: {args.output_dir}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
