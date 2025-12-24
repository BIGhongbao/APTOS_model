"""Progressive augmentation that increases intensity during training."""
import torch
from torchvision import transforms
from typing import Callable, Optional
import math


class ProgressiveAugmentation:
    """Augmentation that progressively increases in intensity during training.
    
    Starts with mild augmentation and gradually increases to full strength.
    """
    
    def __init__(
        self,
        image_size: int = 384,
        max_epochs: int = 30,
        warmup_epochs: int = 5
    ):
        self.image_size = image_size
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
    
    def get_intensity(self) -> float:
        """Get current augmentation intensity (0 to 1)."""
        if self.current_epoch < self.warmup_epochs:
            # Linear warmup
            return self.current_epoch / self.warmup_epochs
        else:
            # Full intensity after warmup
            return 1.0
    
    def set_epoch(self, epoch: int) -> None:
        """Set current epoch for intensity calculation."""
        self.current_epoch = epoch
    
    def get_transform(self, is_training: bool = True) -> transforms.Compose:
        """Get transforms with current intensity.
        
        Args:
            is_training: Whether to apply training augmentation
            
        Returns:
            Composed transforms
        """
        if not is_training:
            return self._get_eval_transform()
        
        intensity = self.get_intensity()
        return self._get_train_transform(intensity)
    
    def _get_train_transform(self, intensity: float) -> transforms.Compose:
        """Get training transforms with given intensity."""
        # Scale augmentation parameters by intensity
        rotation = int(20 * intensity)
        brightness = 0.2 * intensity
        contrast = 0.2 * intensity
        saturation = 0.1 * intensity
        hue = 0.05 * intensity
        
        transform_list = [
            transforms.Resize((self.image_size, self.image_size)),
        ]
        
        # Add augmentations based on intensity
        if intensity > 0.1:
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            transform_list.append(transforms.RandomVerticalFlip(p=0.5))
        
        if intensity > 0.3:
            transform_list.append(transforms.RandomRotation(degrees=rotation))
        
        if intensity > 0.5:
            transform_list.append(
                transforms.ColorJitter(
                    brightness=brightness,
                    contrast=contrast,
                    saturation=saturation,
                    hue=hue
                )
            )
        
        if intensity > 0.7:
            transform_list.append(transforms.RandomAffine(
                degrees=0,
                translate=(0.1 * intensity, 0.1 * intensity),
                scale=(1 - 0.1 * intensity, 1 + 0.1 * intensity)
            ))
        
        # Always apply normalization
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        return transforms.Compose(transform_list)
    
    def _get_eval_transform(self) -> transforms.Compose:
        """Get evaluation transforms (no augmentation)."""
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
