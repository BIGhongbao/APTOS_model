"""Evaluation metrics for DR classification."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, cohen_kappa_score, classification_report
)
from typing import Dict, List


def calculate_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Calculate classification metrics."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
    }


def quadratic_weighted_kappa(y_true: List[int], y_pred: List[int]) -> float:
    """Calculate Quadratic Weighted Kappa score."""
    return cohen_kappa_score(y_true, y_pred, weights='quadratic')


def print_classification_report(y_true: List[int], y_pred: List[int]) -> None:
    """Print detailed classification report."""
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, 
                                target_names=['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']))
    
    metrics = calculate_metrics(y_true, y_pred)
    kappa = quadratic_weighted_kappa(y_true, y_pred)
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Macro Precision: {metrics['precision_macro']:.4f}")
    print(f"  Macro Recall: {metrics['recall_macro']:.4f}")
    print(f"  Macro F1: {metrics['f1_macro']:.4f}")
    print(f"  Quadratic Weighted Kappa: {kappa:.4f}")


def plot_confusion_matrix(y_true: List[int], y_pred: List[int], save_path: str = None) -> None:
    """Plot and optionally save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    classes = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.close()
