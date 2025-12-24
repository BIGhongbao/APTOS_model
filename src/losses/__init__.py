"""Loss functions for DR classification."""
from .combined_loss import CombinedLoss, LabelSmoothingCrossEntropy, AttentionConsistencyLoss

__all__ = ['CombinedLoss', 'LabelSmoothingCrossEntropy', 'AttentionConsistencyLoss']
