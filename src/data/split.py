"""Data splitting module for DR classification."""
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple


class DataSplitter:
    """Handles stratified train/test splitting of the dataset."""
    
    def __init__(self, csv_path: str, test_size: float = 0.2, random_state: int = 42):
        self.csv_path = csv_path
        self.test_size = test_size
        self.random_state = random_state
        self.df = None
        self.train_df = None
        self.test_df = None
        
    def load_data(self) -> pd.DataFrame:
        """Load the CSV file."""
        self.df = pd.read_csv(self.csv_path, dtype={'id_code': str})
        # Filter out invalid id_codes (scientific notation from Excel)
        self.df = self.df[~self.df['id_code'].str.contains('E', case=False, na=False)]
        return self.df
    
    def split(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Perform stratified train/test split."""
        if self.df is None:
            self.load_data()
        
        self.train_df, self.test_df = train_test_split(
            self.df,
            test_size=self.test_size,
            stratify=self.df['diagnosis'],
            random_state=self.random_state
        )
        return self.train_df, self.test_df
    
    def save_splits(self, train_path: str, test_path: str) -> None:
        """Save the split datasets to CSV files."""
        if self.train_df is None or self.test_df is None:
            self.split()
        self.train_df.to_csv(train_path, index=False)
        self.test_df.to_csv(test_path, index=False)
        print(f"Saved training set to {train_path} ({len(self.train_df)} samples)")
        print(f"Saved test set to {test_path} ({len(self.test_df)} samples)")
    
    def print_distribution(self) -> None:
        """Print label distribution for train and test sets."""
        if self.train_df is None or self.test_df is None:
            self.split()
        
        print("\n=== Label Distribution ===")
        print("\nTraining Set:")
        train_dist = self.train_df['diagnosis'].value_counts().sort_index()
        for label, count in train_dist.items():
            pct = count / len(self.train_df) * 100
            print(f"  Class {label}: {count} ({pct:.1f}%)")
        
        print("\nTest Set:")
        test_dist = self.test_df['diagnosis'].value_counts().sort_index()
        for label, count in test_dist.items():
            pct = count / len(self.test_df) * 100
            print(f"  Class {label}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    splitter = DataSplitter("data/train.csv", test_size=0.2)
    splitter.split()
    splitter.print_distribution()
    splitter.save_splits("data/train_split.csv", "data/test_split.csv")
