import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

from detectors.base_detector import BaseDetector


class MovingAverageDetector(BaseDetector):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        
        self.window_size = self.config.get('window_size', 20)
        self.std_multiplier = self.config.get('std_multiplier', 2.0)
        self.min_periods = self.config.get('min_periods', 5)
    
    def fit(self, data: pd.Series) -> None:
        self.is_fitted = True
    
    def detect(self, data: pd.Series) -> pd.DataFrame:
        rolling_mean = data.rolling(
            window=self.window_size,
            min_periods=self.min_periods
        ).mean()
        
        rolling_std = data.rolling(
            window=self.window_size,
            min_periods=self.min_periods
        ).std(ddof=0)
        
        rolling_std = rolling_std.replace(0, 1e-8)
        
        upper_bound = rolling_mean + self.std_multiplier * rolling_std
        lower_bound = rolling_mean - self.std_multiplier * rolling_std
        
        deviation = data - rolling_mean
        
        is_anomaly = (data > upper_bound) | (data < lower_bound)
        
        result = pd.DataFrame({
            'value': data,
            'moving_average': rolling_mean,
            'upper_bound': upper_bound,
            'lower_bound': lower_bound,
            'deviation': deviation,
            'is_anomaly': is_anomaly
        }, index=data.index)
        
        return result
    
    def get_anomalies(self, data: pd.Series) -> pd.DataFrame:
        detection_result = self.detect(data)
        anomalies = detection_result[detection_result['is_anomaly']].copy()
        return anomalies
