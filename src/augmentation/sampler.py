"""Class-balanced sampling for handling imbalanced datasets."""
import torch
from torch.utils.data import Sampler, Dataset
import numpy as np
from typing import Iterator, List, Optional
from collections import Counter


class ClassBalancedSampler(Sampler):
    """Sampler that ensures class-balanced batches through oversampling.
    
    Each class has equal probability of being sampled, regardless of
    the original class distribution.
    """
    
    def __init__(
        self,
        dataset: Dataset,
        labels: np.ndarray,
        num_samples: Optional[int] = None,
        replacement: bool = True
    ):
        """
        Args:
            dataset: The dataset to sample from
            labels: Array of labels for each sample
            num_samples: Number of samples to draw (default: len(dataset))
            replacement: Whether to sample with replacement
        """
        self.dataset = dataset
        self.labels = np.array(labels)
        self.num_samples = num_samples or len(dataset)
        self.replacement = replacement
        
        # Compute class indices
        self.class_indices = self._get_class_indices()
        self.num_classes = len(self.class_indices)
        
        # Compute sampling weights
        self.weights = self._compute_weights()
    
    def _get_class_indices(self) -> dict:
        """Get indices for each class."""
        class_indices = {}
        for idx, label in enumerate(self.labels):
            if label not in class_indices:
                class_indices[label] = []
            class_indices[label].append(idx)
        return class_indices
    
    def _compute_weights(self) -> torch.Tensor:
        """Compute sampling weights for each sample."""
        # Weight = 1 / class_count
        class_counts = Counter(self.labels)
        weights = np.zeros(len(self.labels))
        
        for idx, label in enumerate(self.labels):
            weights[idx] = 1.0 / class_counts[label]
        
        # Normalize
        weights /= weights.sum()
        
        return torch.tensor(weights, dtype=torch.float64)
    
    def __iter__(self) -> Iterator[int]:
        """Generate indices for one epoch."""
        indices = torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=self.replacement
        )
        return iter(indices.tolist())
    
    def __len__(self) -> int:
        return self.num_samples
    
    def get_class_distribution(self, indices: List[int]) -> dict:
        """Get class distribution for given indices."""
        labels = self.labels[indices]
        return dict(Counter(labels))


def create_balanced_sampler(
    labels: np.ndarray,
    num_samples: Optional[int] = None
) -> ClassBalancedSampler:
    """Create a class-balanced sampler.
    
    Args:
        labels: Array of labels
        num_samples: Number of samples per epoch
        
    Returns:
        ClassBalancedSampler instance
    """
    # Create a dummy dataset (sampler only needs length)
    class DummyDataset:
        def __init__(self, n):
            self.n = n
        def __len__(self):
            return self.n
    
    dataset = DummyDataset(len(labels))
    return ClassBalancedSampler(dataset, labels, num_samples)
