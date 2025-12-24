"""Innovative trainer with all advanced training strategies."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from typing import Dict, Tuple, List, Optional
import os
import numpy as np

from src.losses import CombinedLoss
from src.augmentation import ClassAwareMixup
from src.utils.ema import EMA
from src.utils.uncertainty import UncertaintyEstimator, compute_ece
from src.utils.metrics import (
    calculate_metrics, quadratic_weighted_kappa, 
    print_classification_report, plot_confusion_matrix
)


class CosineAnnealingWarmRestarts:
    """Cosine annealing with warm restarts and warmup."""
    
    def __init__(
        self,
        optimizer,
        T_0: int = 10,
        T_mult: int = 2,
        eta_min: float = 1e-6,
        warmup_epochs: int = 3,
        warmup_lr: float = 1e-6
    ):
        self.optimizer = optimizer
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_epochs = warmup_epochs
        self.warmup_lr = warmup_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        
        self.T_cur = 0
        self.T_i = T_0
        self.epoch = 0
    
    def step(self) -> float:
        """Update learning rate and return current lr."""
        self.epoch += 1
        
        if self.epoch <= self.warmup_epochs:
            # Linear warmup
            lr = self.warmup_lr + (self.base_lr - self.warmup_lr) * (self.epoch / self.warmup_epochs)
        else:
            # Cosine annealing
            self.T_cur += 1
            if self.T_cur >= self.T_i:
                self.T_cur = 0
                self.T_i = int(self.T_i * self.T_mult)
            
            lr = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
                1 + np.cos(np.pi * self.T_cur / self.T_i)
            )
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    def get_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']


class EarlyStopping:
    """Early stopping based on validation metric."""
    
    def __init__(self, patience: int = 5, mode: str = 'max', min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        """Check if training should stop.
        
        Args:
            score: Current validation score
            
        Returns:
            True if should stop, False otherwise
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


class InnovativeTrainer:
    """Advanced trainer with all innovative training strategies."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: str = 'cuda',
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        # Loss weights
        ce_weight: float = 0.5,
        coral_weight: float = 0.3,
        attention_weight: float = 0.2,
        # Training strategies
        use_mixup: bool = True,
        use_ema: bool = True,
        use_amp: bool = True,
        gradient_accumulation: int = 1,
        # Scheduler
        warmup_epochs: int = 3,
        T_0: int = 10,
        T_mult: int = 2,
        # Early stopping
        patience: int = 5,
        # Class counts for mixup
        class_counts: Optional[np.ndarray] = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.gradient_accumulation = gradient_accumulation
        self.use_amp = use_amp and device == 'cuda'
        
        # Loss function
        self.criterion = CombinedLoss(
            num_classes=5,
            ce_weight=ce_weight,
            coral_weight=coral_weight,
            attention_weight=attention_weight
        )
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=T_0,
            T_mult=T_mult,
            warmup_epochs=warmup_epochs
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(patience=patience, mode='max')
        
        # Mixup
        self.use_mixup = use_mixup
        if use_mixup:
            self.mixup = ClassAwareMixup(
                num_classes=5,
                class_counts=class_counts,
                ordinal_constraint=True
            )
        
        # EMA
        self.use_ema = use_ema
        if use_ema:
            self.ema = EMA(model, decay=0.999, device=device)
        
        # Mixed precision
        if self.use_amp:
            self.scaler = GradScaler()
        
        # History
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [], 'kappa': [],
            'lr': [], 'ece': []
        }
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} Training')
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Apply mixup
            if self.use_mixup and np.random.random() > 0.5:
                images, labels_a, labels_b, lam = self.mixup(images, labels)
                use_mixup_loss = True
            else:
                use_mixup_loss = False
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    class_logits, ordinal_logits, attention = self.model(images)
                    
                    if use_mixup_loss:
                        loss1, _ = self.criterion(class_logits, ordinal_logits, labels_a)
                        loss2, _ = self.criterion(class_logits, ordinal_logits, labels_b)
                        loss = lam * loss1 + (1 - lam) * loss2
                    else:
                        loss, _ = self.criterion(class_logits, ordinal_logits, labels)
                    
                    loss = loss / self.gradient_accumulation
                
                self.scaler.scale(loss).backward()
                
                if (batch_idx + 1) % self.gradient_accumulation == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    
                    if self.use_ema:
                        self.ema.update()
            else:
                class_logits, ordinal_logits, attention = self.model(images)
                
                if use_mixup_loss:
                    loss1, _ = self.criterion(class_logits, ordinal_logits, labels_a)
                    loss2, _ = self.criterion(class_logits, ordinal_logits, labels_b)
                    loss = lam * loss1 + (1 - lam) * loss2
                else:
                    loss, _ = self.criterion(class_logits, ordinal_logits, labels)
                
                loss = loss / self.gradient_accumulation
                loss.backward()
                
                if (batch_idx + 1) % self.gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    
                    if self.use_ema:
                        self.ema.update()
            
            total_loss += loss.item() * self.gradient_accumulation * images.size(0)
            
            # Compute accuracy (use original labels for mixup)
            _, predicted = class_logits.max(1)
            total += labels.size(0)
            if use_mixup_loss:
                correct += (lam * predicted.eq(labels_a).sum().item() + 
                           (1 - lam) * predicted.eq(labels_b).sum().item())
            else:
                correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': loss.item() * self.gradient_accumulation,
                'acc': correct / total,
                'lr': self.scheduler.get_lr()
            })
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def evaluate(self, use_ema: bool = True) -> Tuple[Dict, List, List, np.ndarray]:
        """Evaluate on test set."""
        model = self.ema.get_model() if (use_ema and self.use_ema) else self.model
        model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        for images, labels in tqdm(self.test_loader, desc='Evaluating'):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            class_logits, ordinal_logits, _ = model(images, return_attention=False)
            loss, _ = self.criterion(class_logits, ordinal_logits, labels)
            
            total_loss += loss.item() * images.size(0)
            
            # Use ordinal head for predictions
            predicted = model.ordinal_head.predict(ordinal_logits)
            probs = model.ordinal_head.get_class_probabilities(ordinal_logits)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
        
        all_probs = np.concatenate(all_probs, axis=0)
        
        avg_loss = total_loss / len(self.test_loader.dataset)
        metrics = calculate_metrics(all_labels, all_preds)
        metrics['loss'] = avg_loss
        metrics['kappa'] = quadratic_weighted_kappa(all_labels, all_preds)
        metrics['ece'] = compute_ece(all_probs, np.array(all_labels))
        
        return metrics, all_labels, all_preds, all_probs
    
    def fit(self, epochs: int, save_dir: str = 'checkpoints') -> Tuple[List, List]:
        """Complete training loop."""
        os.makedirs(save_dir, exist_ok=True)
        best_kappa = -1
        
        print(f"\n{'='*60}")
        print("Starting Innovative Training")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"EMA: {self.use_ema}")
        print(f"Mixup: {self.use_mixup}")
        print(f"Gradient Accumulation: {self.gradient_accumulation}")
        
        for epoch in range(epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*50}")
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Update scheduler
            lr = self.scheduler.step()
            self.history['lr'].append(lr)
            
            # Evaluate
            metrics, all_labels, all_preds, all_probs = self.evaluate()
            self.history['val_loss'].append(metrics['loss'])
            self.history['val_acc'].append(metrics['accuracy'])
            self.history['kappa'].append(metrics['kappa'])
            self.history['ece'].append(metrics['ece'])
            
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {metrics['loss']:.4f} | Val Acc: {metrics['accuracy']:.4f}")
            print(f"Kappa: {metrics['kappa']:.4f} | ECE: {metrics['ece']:.4f}")
            print(f"Learning Rate: {lr:.6f}")
            
            # Save best model
            if metrics['kappa'] > best_kappa:
                best_kappa = metrics['kappa']
                self.save_model(os.path.join(save_dir, 'best_model.pth'))
                print(f"New best model saved! Kappa: {best_kappa:.4f}")
            
            # Early stopping
            if self.early_stopping(metrics['kappa']):
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        # Final evaluation
        print("\n" + "="*50)
        print("Final Evaluation on Test Set")
        print("="*50)
        metrics, all_labels, all_preds, _ = self.evaluate()
        print_classification_report(all_labels, all_preds)
        
        return all_labels, all_preds
    
    def save_model(self, path: str) -> None:
        """Save model and training state."""
        state = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }
        
        if self.use_ema:
            state['ema_state_dict'] = self.ema.state_dict()
        
        torch.save(state, path)
    
    def load_model(self, path: str) -> None:
        """Load model and training state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        if self.use_ema and 'ema_state_dict' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
