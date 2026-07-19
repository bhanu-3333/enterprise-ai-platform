import numpy as np
from typing import Tuple, Dict, Any
from config import logger

def train_test_split_custom(
    X: np.ndarray, 
    y: np.ndarray, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits datasets into train and test sets using NumPy.
    
    Args:
        X: Feature inputs.
        y: Labels.
        test_size: Ratio of test partition.
        random_state: Seed for random generator.
        
    Returns:
        X_train, X_test, y_train, y_test.
    """
    try:
        logger.info(f"Splitting data with test_size={test_size}")
        np.random.seed(random_state)
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        
        split_idx = int(X.shape[0] * (1.0 - test_size))
        train_idx, test_idx = indices[:split_idx], indices[split_idx:]
        
        return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    except Exception as e:
        logger.error(f"Error in train_test_split_custom: {str(e)}")
        raise

def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculates classification metrics: Accuracy, Precision, Recall, and F1 Score.
    """
    try:
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        
        accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0
        
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        }
    except Exception as e:
        logger.error(f"Error calculating classification metrics: {str(e)}")
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0}

def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Computes a standard 2x2 confusion matrix array: [[TN, FP], [FN, TP]].
    """
    try:
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        
        return np.array([[int(tn), int(fp)], [int(fn), int(tp)]])
    except Exception as e:
        logger.error(f"Error computing confusion matrix: {str(e)}")
        return np.zeros((2, 2), dtype=int)
