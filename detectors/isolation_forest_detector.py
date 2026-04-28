import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from sklearn.ensemble import IsolationForest

from detectors.base_detector import BaseDetector


class IsolationForestDetector(BaseDetector):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        
        self.contamination = self.config.get('contamination', 0.05)
        self.n_estimators = self.config.get('n_estimators', 100)
        self.max_samples = self.config.get('max_samples', 'auto')
        
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=42
        )
    
    def fit(self, data: pd.Series) -> None:
        X = self._prepare_features(data)
        self._model.fit(X)
        self.is_fitted = True
    
    def _prepare_features(self, data: pd.Series) -> np.ndarray:
        X = data.values.reshape(-1, 1)
        return X
    
    def detect(self, data: pd.Series) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("检测器未拟合，请先调用 fit() 方法")
        
        X = self._prepare_features(data)
        
        predictions = self._model.predict(X)
        anomaly_scores = self._model.decision_function(X)
        
        is_anomaly = predictions == -1
        
        result = pd.DataFrame({
            'value': data,
            'anomaly_score': anomaly_scores,
            'is_anomaly': is_anomaly
        }, index=data.index)
        
        return result
    
    def get_anomalies(self, data: pd.Series) -> pd.DataFrame:
        detection_result = self.detect(data)
        anomalies = detection_result[detection_result['is_anomaly']].copy()
        return anomalies
    
    def fit_detect(self, data: pd.Series) -> pd.DataFrame:
        X = self._prepare_features(data)
        predictions = self._model.fit_predict(X)
        anomaly_scores = self._model.decision_function(X)
        self.is_fitted = True
        
        is_anomaly = predictions == -1
        
        result = pd.DataFrame({
            'value': data,
            'anomaly_score': anomaly_scores,
            'is_anomaly': is_anomaly
        }, index=data.index)
        
        return result
