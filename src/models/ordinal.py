"""Ordinal regression module for DR classification - CORAL implementation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class OrdinalHead(nn.Module):
    """CORAL (Consistent Rank Logits) ordinal regression head.
    
    Implements K-1 binary classifiers for K ordinal classes.
    Each classifier predicts P(Y > k) for k = 0, 1, ..., K-2
    """
    
    def __init__(self, in_features: int, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.num_binary = num_classes - 1  # K-1 binary classifiers
        
        # Shared feature transformation - using LayerNorm to handle batch_size=1
        self.fc = nn.Linear(in_features, in_features // 2)
        self.ln = nn.LayerNorm(in_features // 2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        
        # K-1 binary classifiers (shared weights, different biases for CORAL)
        self.classifier = nn.Linear(in_features // 2, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(self.num_binary))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, in_features]
        Returns:
            Ordinal logits [B, K-1] where each column is logit for P(Y > k)
        """
        # Shared feature transformation
        x = self.fc(x)
        x = self.ln(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Get shared logit
        shared_logit = self.classifier(x)  # [B, 1]
        
        # Add different biases for each threshold
        logits = shared_logit + self.biases  # [B, K-1]
        
        return logits
    
    def predict(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert ordinal logits to class predictions.
        
        Args:
            logits: Ordinal logits [B, K-1]
        Returns:
            Predicted classes [B]
        """
        # Convert to cumulative probabilities
        probs = torch.sigmoid(logits)  # P(Y > k) for each k
        
        # Predicted class = number of thresholds exceeded
        # If P(Y > k) > 0.5, then Y > k
        predictions = (probs > 0.5).sum(dim=1)
        
        return predictions
    
    def get_class_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert ordinal logits to class probabilities.
        
        Args:
            logits: Ordinal logits [B, K-1]
        Returns:
            Class probabilities [B, K]
        """
        # Cumulative probabilities P(Y > k)
        cum_probs = torch.sigmoid(logits)  # [B, K-1]
        
        # P(Y = k) = P(Y > k-1) - P(Y > k)
        # P(Y = 0) = 1 - P(Y > 0)
        # P(Y = K-1) = P(Y > K-2)
        
        ones = torch.ones(cum_probs.size(0), 1, device=cum_probs.device)
        zeros = torch.zeros(cum_probs.size(0), 1, device=cum_probs.device)
        
        # Prepend 1 and append 0 to cumulative probs
        extended = torch.cat([ones, cum_probs, zeros], dim=1)  # [B, K+1]
        
        # Class probabilities
        class_probs = extended[:, :-1] - extended[:, 1:]  # [B, K]
        
        # Ensure non-negative (numerical stability)
        class_probs = F.relu(class_probs)
        
        # Normalize to sum to 1
        class_probs = class_probs / (class_probs.sum(dim=1, keepdim=True) + 1e-8)
        
        return class_probs


class CORALLoss(nn.Module):
    """CORAL (Consistent Rank Logits) loss for ordinal regression.
    
    Binary cross-entropy loss for each threshold with optional monotonicity penalty.
    """
    
    def __init__(self, num_classes: int = 5, monotonicity_weight: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.num_binary = num_classes - 1
        self.monotonicity_weight = monotonicity_weight
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Ordinal logits [B, K-1]
            targets: Class labels [B] with values in {0, 1, ..., K-1}
        Returns:
            CORAL loss scalar
        """
        batch_size = logits.size(0)
        
        # Create binary targets for each threshold
        # For target y, binary_target[k] = 1 if y > k, else 0
        levels = torch.arange(self.num_binary, device=logits.device).unsqueeze(0)  # [1, K-1]
        targets_expanded = targets.unsqueeze(1)  # [B, 1]
        binary_targets = (targets_expanded > levels).float()  # [B, K-1]
        
        # Binary cross-entropy loss
        bce_loss = F.binary_cross_entropy_with_logits(logits, binary_targets, reduction='mean')
        
        # Monotonicity penalty: cumulative probs should be non-increasing
        if self.monotonicity_weight > 0:
            probs = torch.sigmoid(logits)
            # Penalty when P(Y > k) < P(Y > k+1)
            violations = F.relu(probs[:, 1:] - probs[:, :-1])
            monotonicity_loss = violations.mean()
            
            total_loss = bce_loss + self.monotonicity_weight * monotonicity_loss
        else:
            total_loss = bce_loss
        
        return total_loss
