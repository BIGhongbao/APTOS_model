"""Attention modules for DR classification - CBAM and Multi-Scale Attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ChannelAttention(nn.Module):
    """Channel Attention Module using global pooling and shared MLP."""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            Channel attention weights [B, C, 1, 1]
        """
        b, c, _, _ = x.size()
        
        # Global average pooling
        avg_out = self.avg_pool(x).view(b, c)
        avg_out = self.mlp(avg_out)
        
        # Global max pooling
        max_out = self.max_pool(x).view(b, c)
        max_out = self.mlp(max_out)
        
        # Combine and apply sigmoid
        attention = torch.sigmoid(avg_out + max_out)
        return attention.view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """Spatial Attention Module using channel pooling and convolution."""
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            Tuple of (refined features, spatial attention map)
        """
        # Channel-wise pooling
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate and convolve
        concat = torch.cat([avg_out, max_out], dim=1)
        attention = torch.sigmoid(self.conv(concat))
        
        return attention


class CBAM(nn.Module):
    """Convolutional Block Attention Module - Sequential Channel + Spatial Attention."""
    
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            Tuple of (refined features, spatial attention map)
        """
        # Apply channel attention first
        ca_weights = self.channel_attention(x)
        x = x * ca_weights
        
        # Then apply spatial attention
        sa_weights = self.spatial_attention(x)
        x = x * sa_weights
        
        return x, sa_weights


class MultiScaleDilatedConv(nn.Module):
    """Multi-scale feature extraction using dilated convolutions with adaptive fusion."""
    
    def __init__(self, in_channels: int, out_channels: int, dilation_rates: list = [1, 2, 4, 8]):
        super().__init__()
        self.dilation_rates = dilation_rates
        self.num_scales = len(dilation_rates)
        
        # Create dilated convolution branches
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                         padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for d in dilation_rates
        ])
        
        # Learnable attention weights for adaptive fusion
        self.attention_weights = nn.Parameter(torch.ones(self.num_scales) / self.num_scales)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, C, H, W]
        Returns:
            Fused multi-scale features [B, out_channels, H, W]
        """
        # Extract features at each scale
        branch_outputs = [branch(x) for branch in self.branches]
        
        # Normalize attention weights using softmax
        weights = F.softmax(self.attention_weights, dim=0)
        
        # Weighted fusion
        fused = sum(w * out for w, out in zip(weights, branch_outputs))
        
        return fused
    
    def get_attention_weights(self) -> torch.Tensor:
        """Return normalized attention weights."""
        return F.softmax(self.attention_weights, dim=0)
