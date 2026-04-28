from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np

try:
    from utils.metrics import ClassificationMetrics, calculate_metrics
    HAS_METRICS = True
except ImportError:
    HAS_METRICS = False


class BaseDetector(ABC):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_fitted = False
        self._last_detection_result: Optional[pd.DataFrame] = None
        self._metrics: Optional[ClassificationMetrics] = None
    
    @abstractmethod
    def fit(self, data: pd.Series) -> None:
        pass
    
    @abstractmethod
    def detect(self, data: pd.Series) -> pd.DataFrame:
        pass
    
    def fit_detect(self, data: pd.Series) -> pd.DataFrame:
        self.fit(data)
        return self.detect(data)
    
    @abstractmethod
    def get_anomalies(self, data: pd.Series) -> pd.DataFrame:
        pass
    
    def get_predictions(self, data: pd.Series) -> np.ndarray:
        detection_result = self.detect(data)
        self._last_detection_result = detection_result
        
        if 'is_anomaly' in detection_result.columns:
            return detection_result['is_anomaly'].values.astype(int)
        else:
            return np.zeros(len(data), dtype=int)
    
    def evaluate(
        self,
        data: pd.Series,
        ground_truth: np.ndarray,
    ) -> Dict[str, Any]:
        predictions = self.get_predictions(data)
        
        result = {
            "predictions": predictions.tolist(),
            "ground_truth": ground_truth.tolist(),
        }
        
        if HAS_METRICS:
            metrics = calculate_metrics(ground_truth, predictions)
            self._metrics = metrics
            result["metrics"] = metrics.to_dict()
            result["metrics_object"] = metrics
        else:
            y_true = np.asarray(ground_truth).astype(int)
            y_pred = predictions.astype(int)
            
            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            tn = int(np.sum((y_true == 0) & (y_pred == 0)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))
            
            result["metrics"] = {
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
            }
        
        return result
    
    def evaluate_with_dataframe(
        self,
        df: pd.DataFrame,
        value_col: str = "power",
        ground_truth_col: str = "is_anomaly",
    ) -> Dict[str, Any]:
        if value_col not in df.columns:
            raise ValueError(f"Value column '{value_col}' not found in DataFrame")
        if ground_truth_col not in df.columns:
            raise ValueError(f"Ground truth column '{ground_truth_col}' not found in DataFrame")
        
        data = df[value_col]
        ground_truth = df[ground_truth_col].values
        
        return self.evaluate(data, ground_truth)
    
    @property
    def last_metrics(self) -> Optional[ClassificationMetrics]:
        return self._metrics
    
    @property
    def last_detection_result(self) -> Optional[pd.DataFrame]:
        return self._last_detection_result
