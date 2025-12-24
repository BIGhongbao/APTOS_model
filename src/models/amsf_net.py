"""AMSF-Net: Adaptive Multi-Scale Feature Fusion Network for DR Classification."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple, Optional

from .attention import CBAM, MultiScaleDilatedConv
from .ordinal import OrdinalHead


class AMSFNet(nn.Module):
    """Adaptive Multi-Scale Feature Fusion Network.
    
    Original architecture combining:
    - EfficientNet backbone for feature extraction
    - Multi-scale dilated convolutions for context
    - CBAM attention for feature refinement
    - Dual heads: classification + ordinal regression
    """
    
    def __init__(
        self,
        num_classes: int = 5,
        backbone: str = 'efficientnet_b3',
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Load backbone
        if backbone == 'efficientnet_b3':
            weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b3(weights=weights)
            backbone_channels = 1536  # EfficientNet-B3 output channels
        elif backbone == 'efficientnet_b0':
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            backbone_channels = 1280
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Remove original classifier
        self.backbone.classifier = nn.Identity()
        
        # Multi-scale dilated convolution module
        self.multi_scale = MultiScaleDilatedConv(
            in_channels=backbone_channels,
            out_channels=512,
            dilation_rates=[1, 2, 4, 8]
        )
        
        # CBAM attention module
        self.cbam = CBAM(channels=512, reduction=16)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)
        
        # Classification head (softmax) - using LayerNorm instead of BatchNorm to handle batch_size=1
        self.classification_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        # Ordinal regression head (CORAL)
        self.ordinal_head = OrdinalHead(in_features=512, num_classes=num_classes)
    
    def forward(
        self, 
        x: torch.Tensor,
        return_attention: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input images [B, 3, H, W]
            return_attention: Whether to return attention maps
            
        Returns:
            Tuple of:
                - Classification logits [B, num_classes]
                - Ordinal logits [B, num_classes-1]
                - Attention maps [B, 1, H', W'] (if return_attention=True)
        """
        # Extract backbone features
        features = self.backbone.features(x)  # [B, C, H', W']
        
        # Multi-scale feature extraction
        multi_scale_features = self.multi_scale(features)  # [B, 512, H', W']
        
        # Apply CBAM attention
        refined_features, attention_map = self.cbam(multi_scale_features)
        
        # Global pooling
        pooled = self.global_pool(refined_features)  # [B, 512, 1, 1]
        pooled = pooled.flatten(1)  # [B, 512]
        pooled = self.dropout(pooled)
        
        # Classification head
        class_logits = self.classification_head(pooled)  # [B, num_classes]
        
        # Ordinal regression head
        ordinal_logits = self.ordinal_head(pooled)  # [B, num_classes-1]
        
        if return_attention:
            return class_logits, ordinal_logits, attention_map
        else:
            return class_logits, ordinal_logits, None
    
    def predict(self, x: torch.Tensor, use_ordinal: bool = True) -> torch.Tensor:
        """Make predictions.
        
        Args:
            x: Input images [B, 3, H, W]
            use_ordinal: Whether to use ordinal head for prediction
            
        Returns:
            Predicted classes [B]
        """
        class_logits, ordinal_logits, _ = self.forward(x, return_attention=False)
        
        if use_ordinal:
            return self.ordinal_head.predict(ordinal_logits)
        else:
            return class_logits.argmax(dim=1)
    
    def get_class_probabilities(
        self, 
        x: torch.Tensor, 
        use_ordinal: bool = True
    ) -> torch.Tensor:
        """Get class probabilities.
        
        Args:
            x: Input images [B, 3, H, W]
            use_ordinal: Whether to use ordinal head
            
        Returns:
            Class probabilities [B, num_classes]
        """
        class_logits, ordinal_logits, _ = self.forward(x, return_attention=False)
        
        if use_ordinal:
            return self.ordinal_head.get_class_probabilities(ordinal_logits)
        else:
            return F.softmax(class_logits, dim=1)
    
    def freeze_backbone(self) -> None:
        """Freeze backbone for transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def enable_dropout(self) -> None:
        """Enable dropout for MC Dropout uncertainty estimation."""
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()


def get_amsf_model(
    num_classes: int = 5,
    backbone: str = 'efficientnet_b3',
    pretrained: bool = True,
    device: str = 'cuda'
) -> AMSFNet:
    """Create and return AMSF-Net model."""
    model = AMSFNet(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained
    )
    model = model.to(device)
    return model
