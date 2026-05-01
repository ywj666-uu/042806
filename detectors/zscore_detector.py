import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from scipy import stats

from detectors.base_detector import BaseDetector


class ZScoreDetector(BaseDetector):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        
        self.threshold = self.config.get('threshold', 3.0)
        self.rolling = self.config.get('rolling', True)
        self.window_size = self.config.get('window_size', 50)
        
        self._mean = None
        self._std = None
    
    def fit(self, data: pd.Series) -> None:
        if not self.rolling:
            self._mean = data.mean()
            self._std = data.std(ddof=0)
            if self._std == 0:
                self._std = 1e-8
        self.is_fitted = True
    
    def detect(self, data: pd.Series) -> pd.DataFrame:
        if self.rolling:
            rolling_mean = data.rolling(window=self.window_size, min_periods=1).mean()
            rolling_std = data.rolling(window=self.window_size, min_periods=1).std(ddof=0)
            rolling_std = rolling_std.replace(0, 1e-8)
            
            z_scores = (data - rolling_mean) / rolling_std
        else:
            if not self.is_fitted:
                raise ValueError("检测器未拟合，请先调用 fit() 方法")
            
            z_scores = (data - self._mean) / self._std
        
        is_anomaly = np.abs(z_scores) > self.threshold
        
        result = pd.DataFrame({
            'value': data,
            'z_score': z_scores,
            'is_anomaly': is_anomaly
        }, index=data.index)
        
        return result
    
    def get_anomalies(self, data: pd.Series) -> pd.DataFrame:
        detection_result = self.detect(data)
        anomalies = detection_result[detection_result['is_anomaly']].copy()
        return anomalies
