"""Test-Time Augmentation for improved predictions."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from typing import List, Tuple, Optional
import numpy as np


class TTAPredictor:
    """Test-Time Augmentation predictor.
    
    Applies multiple augmentations at test time and averages predictions.
    """
    
    def __init__(
        self,
        model: nn.Module,
        use_ordinal: bool = True,
        augmentations: Optional[List[str]] = None
    ):
        self.model = model
        self.use_ordinal = use_ordinal
        
        # Default augmentations
        self.augmentations = augmentations or [
            'original',
            'hflip',
            'vflip',
            'rotate90',
            'rotate180',
            'rotate270'
        ]
    
    def _apply_augmentation(
        self, 
        x: torch.Tensor, 
        aug_type: str
    ) -> torch.Tensor:
        """Apply a single augmentation.
        
        Args:
            x: Input tensor [B, C, H, W]
            aug_type: Type of augmentation
            
        Returns:
            Augmented tensor
        """
        if aug_type == 'original':
            return x
        elif aug_type == 'hflip':
            return torch.flip(x, dims=[3])
        elif aug_type == 'vflip':
            return torch.flip(x, dims=[2])
        elif aug_type == 'rotate90':
            return torch.rot90(x, k=1, dims=[2, 3])
        elif aug_type == 'rotate180':
            return torch.rot90(x, k=2, dims=[2, 3])
        elif aug_type == 'rotate270':
            return torch.rot90(x, k=3, dims=[2, 3])
        else:
            return x
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make TTA predictions.
        
        Args:
            x: Input images [B, C, H, W]
            
        Returns:
            Tuple of (predictions, averaged_probabilities)
        """
        self.model.eval()
        all_probs = []
        
        for aug_type in self.augmentations:
            aug_x = self._apply_augmentation(x, aug_type)
            probs = self.model.get_class_probabilities(aug_x, use_ordinal=self.use_ordinal)
            all_probs.append(probs)
        
        # Average probabilities
        avg_probs = torch.stack(all_probs, dim=0).mean(dim=0)
        predictions = avg_probs.argmax(dim=1)
        
        return predictions, avg_probs


class EnsemblePredictor:
    """Ensemble predictor combining multiple models.
    
    Supports weighted averaging based on validation performance.
    """
    
    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        use_ordinal: bool = True,
        use_tta: bool = True
    ):
        self.models = models
        self.use_ordinal = use_ordinal
        self.use_tta = use_tta
        
        # Normalize weights
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        else:
            total = sum(weights)
            weights = [w / total for w in weights]
        self.weights = weights
        
        # Create TTA predictors if needed
        if use_tta:
            self.tta_predictors = [TTAPredictor(m, use_ordinal) for m in models]
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make ensemble predictions.
        
        Args:
            x: Input images [B, C, H, W]
            
        Returns:
            Tuple of (predictions, averaged_probabilities)
        """
        all_probs = []
        
        for i, model in enumerate(self.models):
            if self.use_tta:
                _, probs = self.tta_predictors[i].predict(x)
            else:
                model.eval()
                probs = model.get_class_probabilities(x, use_ordinal=self.use_ordinal)
            
            all_probs.append(probs * self.weights[i])
        
        # Weighted average
        avg_probs = sum(all_probs)
        predictions = avg_probs.argmax(dim=1)
        
        return predictions, avg_probs
    
    def predict_with_rank_aggregation(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make predictions using rank aggregation for ordinal outputs.
        
        Args:
            x: Input images [B, C, H, W]
            
        Returns:
            Tuple of (predictions, averaged_probabilities)
        """
        all_ordinal_preds = []
        all_probs = []
        
        for i, model in enumerate(self.models):
            model.eval()
            
            # Get ordinal predictions
            _, ordinal_logits, _ = model(x, return_attention=False)
            ordinal_pred = model.ordinal_head.predict(ordinal_logits)
            all_ordinal_preds.append(ordinal_pred.float() * self.weights[i])
            
            # Get probabilities
            probs = model.get_class_probabilities(x, use_ordinal=True)
            all_probs.append(probs * self.weights[i])
        
        # Rank aggregation: weighted average of ordinal predictions
        avg_ordinal = sum(all_ordinal_preds)
        predictions = torch.round(avg_ordinal).long()
        
        # Clamp to valid range
        predictions = torch.clamp(predictions, 0, 4)
        
        # Also return averaged probabilities
        avg_probs = sum(all_probs)
        
        return predictions, avg_probs
