import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Dict, Any
from config import logger

class AnomalyDetector:
    """
    Wraps Isolation Forest anomaly detection for unsupervised fraud profiling.
    """
    def __init__(self, contamination: float = 0.01, random_state: int = 42):
        self.detector = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray) -> None:
        """
        Fits the Isolation Forest on standard transaction features.
        """
        try:
            logger.info("Fitting Isolation Forest anomaly detector...")
            self.detector.fit(X)
            self.is_fitted = True
            logger.info("Isolation Forest fitted successfully.")
        except Exception as e:
            logger.error(f"Failed to fit Isolation Forest: {str(e)}")
            self.is_fitted = False

    def predict_anomaly(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predicts whether samples are anomalous.
        
        Returns:
            Dictionary containing:
            - 'is_anomaly': Binary array where 1 indicates anomaly (fraud outlier) and 0 normal.
            - 'anomaly_score': Continuous anomaly scores (lower means more anomalous).
        """
        try:
            if not self.is_fitted:
                raise RuntimeError("AnomalyDetector model is not fitted yet.")
                
            # IsolationForest predict returns -1 for outliers, 1 for inliers
            preds = self.detector.predict(X)
            scores = self.detector.decision_function(X)
            
            # Map outliers (-1) to 1, inliers (1) to 0
            binary_anomalies = np.where(preds == -1, 1.0, 0.0)
            
            return {
                "is_anomaly": binary_anomalies,
                "anomaly_score": scores
            }
        except Exception as e:
            logger.error(f"Anomaly prediction failed: {str(e)}")
            # Fallback
            return {
                "is_anomaly": np.zeros(X.shape[0]),
                "anomaly_score": np.zeros(X.shape[0])
            }

