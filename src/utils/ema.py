"""Exponential Moving Average for model weights."""
import torch
import torch.nn as nn
from copy import deepcopy
from typing import Optional


class EMA:
    """Exponential Moving Average of model weights.
    
    Maintains a shadow copy of model weights that is updated as:
    θ_ema = decay * θ_ema + (1 - decay) * θ_model
    """
    
    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
        device: Optional[str] = None
    ):
        self.model = model
        self.decay = decay
        self.device = device
        
        # Create shadow model
        self.shadow = deepcopy(model)
        self.shadow.eval()
        
        # Disable gradients for shadow model
        for param in self.shadow.parameters():
            param.requires_grad = False
        
        if device:
            self.shadow = self.shadow.to(device)
    
    @torch.no_grad()
    def update(self) -> None:
        """Update shadow weights with current model weights."""
        for shadow_param, model_param in zip(
            self.shadow.parameters(), 
            self.model.parameters()
        ):
            shadow_param.data = (
                self.decay * shadow_param.data + 
                (1 - self.decay) * model_param.data
            )
        
        # Also update buffers (e.g., BatchNorm running stats)
        for shadow_buffer, model_buffer in zip(
            self.shadow.buffers(),
            self.model.buffers()
        ):
            shadow_buffer.data = model_buffer.data.clone()
    
    def get_model(self) -> nn.Module:
        """Get the EMA model for evaluation."""
        return self.shadow
    
    def state_dict(self) -> dict:
        """Get state dict for saving."""
        return {
            'shadow': self.shadow.state_dict(),
            'decay': self.decay
        }
    
    def load_state_dict(self, state_dict: dict) -> None:
        """Load state dict."""
        self.shadow.load_state_dict(state_dict['shadow'])
        self.decay = state_dict['decay']
