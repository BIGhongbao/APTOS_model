"""Combined loss functions for DR classification with ordinal regression."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from src.models.ordinal import CORALLoss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing for better calibration."""
    
    def __init__(self, num_classes: int = 5, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits [B, num_classes]
            targets: Ground truth labels [B]
        Returns:
            Smoothed cross-entropy loss
        """
        log_probs = F.log_softmax(logits, dim=1)
        
        # Create smoothed targets
        with torch.no_grad():
            smooth_targets = torch.zeros_like(log_probs)
            smooth_targets.fill_(self.smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        # Compute loss
        loss = (-smooth_targets * log_probs).sum(dim=1).mean()
        
        return loss


class AttentionConsistencyLoss(nn.Module):
    """Loss to ensure consistent attention maps across augmented versions."""
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self, 
        attention1: torch.Tensor, 
        attention2: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            attention1: Attention map from original image [B, 1, H, W]
            attention2: Attention map from augmented image [B, 1, H, W]
        Returns:
            Consistency loss (MSE between attention maps)
        """
        # Normalize attention maps
        att1_norm = attention1 / (attention1.sum(dim=(2, 3), keepdim=True) + 1e-8)
        att2_norm = attention2 / (attention2.sum(dim=(2, 3), keepdim=True) + 1e-8)
        
        # MSE loss
        loss = F.mse_loss(att1_norm, att2_norm)
        
        return loss


class CombinedLoss(nn.Module):
    """Combined loss: Cross-Entropy + CORAL Ordinal + Attention Consistency.
    
    L_total = α * L_CE + β * L_CORAL + γ * L_attention
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        ce_weight: float = 0.5,
        coral_weight: float = 0.3,
        attention_weight: float = 0.2,
        label_smoothing: float = 0.1,
        monotonicity_weight: float = 0.1
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.coral_weight = coral_weight
        self.attention_weight = attention_weight
        
        # Normalize weights to sum to 1
        total = ce_weight + coral_weight + attention_weight
        self.ce_weight /= total
        self.coral_weight /= total
        self.attention_weight /= total
        
        # Loss components
        self.ce_loss = LabelSmoothingCrossEntropy(num_classes, label_smoothing)
        self.coral_loss = CORALLoss(num_classes, monotonicity_weight)
        self.attention_loss = AttentionConsistencyLoss()
    
    def forward(
        self,
        class_logits: torch.Tensor,
        ordinal_logits: torch.Tensor,
        targets: torch.Tensor,
        attention_map1: Optional[torch.Tensor] = None,
        attention_map2: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            class_logits: Classification logits [B, num_classes]
            ordinal_logits: Ordinal regression logits [B, num_classes-1]
            targets: Ground truth labels [B]
            attention_map1: Attention map from original (optional)
            attention_map2: Attention map from augmented (optional)
            
        Returns:
            Tuple of (total_loss, loss_dict with individual components)
        """
        # Cross-entropy loss
        ce = self.ce_loss(class_logits, targets)
        
        # CORAL ordinal loss
        coral = self.coral_loss(ordinal_logits, targets)
        
        # Attention consistency loss (if both maps provided)
        if attention_map1 is not None and attention_map2 is not None:
            att = self.attention_loss(attention_map1, attention_map2)
        else:
            att = torch.tensor(0.0, device=class_logits.device)
        
        # Combined loss
        total = self.ce_weight * ce + self.coral_weight * coral + self.attention_weight * att
        
        loss_dict = {
            'total': total.item(),
            'ce': ce.item(),
            'coral': coral.item(),
            'attention': att.item() if isinstance(att, torch.Tensor) else att
        }
        
        return total, loss_dict
