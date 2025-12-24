"""Dataset module for DR classification."""
import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from typing import Tuple, Optional


class DRDataset(Dataset):
    """PyTorch Dataset for Diabetic Retinopathy images."""
    
    def __init__(self, df: pd.DataFrame, image_dir: str, transform: Optional[transforms.Compose] = None):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform or self.get_default_transform()
        
    @staticmethod
    def get_default_transform(image_size: int = 224) -> transforms.Compose:
        """Get default image transforms."""
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet stats
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    @staticmethod
    def get_train_transform(image_size: int = 224) -> transforms.Compose:
        """Get training transforms with augmentation."""
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        image_id = str(row['id_code'])
        label = int(row['diagnosis'])
        
        image_path = os.path.join(self.image_dir, f"{image_id}.png")
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def create_dataloaders(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    image_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Create train and test dataloaders."""
    train_dataset = DRDataset(
        train_df, image_dir,
        transform=DRDataset.get_train_transform(image_size)
    )
    test_dataset = DRDataset(
        test_df, image_dir,
        transform=DRDataset.get_default_transform(image_size)
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, test_loader
