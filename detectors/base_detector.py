from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np


class BaseDetector(ABC):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_fitted = False
    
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
