"""Class-aware Mixup augmentation for handling class imbalance."""
import torch
import numpy as np
from typing import Tuple, Optional


class ClassAwareMixup:
    """Class-aware Mixup that preferentially mixes minority class samples.
    
    Features:
    - Adaptive Beta distribution parameters based on class rarity
    - Optional ordinal adjacency constraint (only mix adjacent classes)
    - Class-balanced sampling for mixup pairs
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        alpha_base: float = 0.4,
        class_counts: Optional[np.ndarray] = None,
        ordinal_constraint: bool = True
    ):
        self.num_classes = num_classes
        self.alpha_base = alpha_base
        self.ordinal_constraint = ordinal_constraint
        
        # Compute class weights (inverse frequency)
        if class_counts is not None:
            self.class_weights = 1.0 / (class_counts + 1e-8)
            self.class_weights /= self.class_weights.sum()
        else:
            self.class_weights = np.ones(num_classes) / num_classes
        
        # Adaptive alpha per class (higher alpha for minority classes)
        self.alpha_per_class = self._compute_adaptive_alpha()
    
    def _compute_adaptive_alpha(self) -> np.ndarray:
        """Compute adaptive Beta distribution alpha for each class."""
        # More mixing (higher alpha) for minority classes
        max_weight = self.class_weights.max()
        alphas = self.alpha_base * (1 + self.class_weights / max_weight)
        return alphas
    
    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Apply class-aware mixup.
        
        Args:
            images: Batch of images [B, C, H, W]
            labels: Batch of labels [B]
            
        Returns:
            Tuple of (mixed_images, labels_a, labels_b, lambda)
        """
        batch_size = images.size(0)
        device = images.device
        
        # Get class-specific alpha for this batch
        labels_np = labels.cpu().numpy()
        alphas = self.alpha_per_class[labels_np]
        avg_alpha = alphas.mean()
        
        # Sample lambda from Beta distribution
        lam = np.random.beta(avg_alpha, avg_alpha)
        
        # Generate shuffled indices
        if self.ordinal_constraint:
            # Only mix with adjacent classes
            indices = self._get_ordinal_constrained_indices(labels_np, batch_size)
        else:
            indices = torch.randperm(batch_size, device=device)
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[indices]
        
        return mixed_images, labels, labels[indices], lam
    
    def _get_ordinal_constrained_indices(
        self, 
        labels: np.ndarray, 
        batch_size: int
    ) -> torch.Tensor:
        """Get indices that respect ordinal adjacency constraint.
        
        Only allows mixing between samples with |label_a - label_b| <= 1
        """
        indices = np.arange(batch_size)
        
        for i in range(batch_size):
            # Find samples with adjacent labels
            current_label = labels[i]
            valid_mask = np.abs(labels - current_label) <= 1
            valid_indices = np.where(valid_mask)[0]
            
            if len(valid_indices) > 1:
                # Exclude self
                valid_indices = valid_indices[valid_indices != i]
                if len(valid_indices) > 0:
                    indices[i] = np.random.choice(valid_indices)
        
        return torch.tensor(indices, dtype=torch.long)
    
    def mixup_criterion(
        self,
        criterion,
        pred: torch.Tensor,
        labels_a: torch.Tensor,
        labels_b: torch.Tensor,
        lam: float
    ) -> torch.Tensor:
        """Compute mixup loss.
        
        Args:
            criterion: Loss function
            pred: Model predictions
            labels_a, labels_b: Original and shuffled labels
            lam: Mixing coefficient
            
        Returns:
            Mixed loss
        """
        return lam * criterion(pred, labels_a) + (1 - lam) * criterion(pred, labels_b)
