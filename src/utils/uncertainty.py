"""Uncertainty estimation using MC Dropout."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List
from dataclasses import dataclass


@dataclass
class PredictionResult:
    """Result of uncertainty-aware prediction."""
    predicted_class: int
    class_probabilities: np.ndarray
    uncertainty_score: float
    requires_review: bool
    ordinal_prediction: int


class UncertaintyEstimator:
    """Uncertainty estimation using Monte Carlo Dropout.
    
    Performs multiple forward passes with dropout enabled to estimate
    prediction uncertainty via entropy of averaged predictions.
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_samples: int = 10,
        uncertainty_threshold: float = 0.5
    ):
        self.model = model
        self.num_samples = num_samples
        self.uncertainty_threshold = uncertainty_threshold
    
    def _enable_dropout(self) -> None:
        """Enable dropout layers for MC Dropout."""
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.train()
    
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        use_ordinal: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Make predictions with uncertainty estimation.
        
        Args:
            x: Input images [B, C, H, W]
            use_ordinal: Whether to use ordinal head
            
        Returns:
            Tuple of:
                - Mean predictions [B]
                - Mean probabilities [B, num_classes]
                - Uncertainty scores [B]
        """
        self.model.eval()
        self._enable_dropout()
        
        all_probs = []
        
        with torch.no_grad():
            for _ in range(self.num_samples):
                probs = self.model.get_class_probabilities(x, use_ordinal=use_ordinal)
                all_probs.append(probs)
        
        # Stack and average
        all_probs = torch.stack(all_probs, dim=0)  # [N, B, C]
        mean_probs = all_probs.mean(dim=0)  # [B, C]
        
        # Compute entropy as uncertainty
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8), dim=1)
        
        # Normalize entropy to [0, 1] range
        max_entropy = np.log(mean_probs.size(1))  # log(num_classes)
        uncertainty = entropy / max_entropy
        
        # Get predictions
        predictions = mean_probs.argmax(dim=1)
        
        return predictions, mean_probs, uncertainty
    
    def get_prediction_results(
        self,
        x: torch.Tensor,
        use_ordinal: bool = True
    ) -> List[PredictionResult]:
        """Get detailed prediction results with uncertainty.
        
        Args:
            x: Input images [B, C, H, W]
            use_ordinal: Whether to use ordinal head
            
        Returns:
            List of PredictionResult for each sample
        """
        predictions, probs, uncertainty = self.predict_with_uncertainty(x, use_ordinal)
        
        # Also get ordinal predictions
        self.model.eval()
        with torch.no_grad():
            _, ordinal_logits, _ = self.model(x, return_attention=False)
            ordinal_preds = self.model.ordinal_head.predict(ordinal_logits)
        
        results = []
        for i in range(x.size(0)):
            result = PredictionResult(
                predicted_class=predictions[i].item(),
                class_probabilities=probs[i].cpu().numpy(),
                uncertainty_score=uncertainty[i].item(),
                requires_review=uncertainty[i].item() > self.uncertainty_threshold,
                ordinal_prediction=ordinal_preds[i].item()
            )
            results.append(result)
        
        return results


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 10
) -> float:
    """Compute Expected Calibration Error.
    
    Args:
        probs: Predicted probabilities [N, C]
        labels: True labels [N]
        num_bins: Number of bins for calibration
        
    Returns:
        ECE score
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    ece = 0.0
    
    for i in range(num_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin
    
    return ece
