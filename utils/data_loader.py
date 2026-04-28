import pandas as pd
import numpy as np
from typing import Iterator, Optional, Dict, Any
import time
import os

from utils.config import config


class DataLoader:
    def __init__(self, config_path: Optional[str] = None):
        if not config._initialized:
            config.load(config_path)
        
        self.data_config = config.data
        self.csv_path = self.data_config.get('csv_path', 'data/energy_data.csv')
        self.timestamp_col = self.data_config.get('timestamp_col', 'timestamp')
        self.device_col = self.data_config.get('device_col', 'device_id')
        self.power_col = self.data_config.get('power_col', 'power')
        self.time_format = self.data_config.get('time_format', '%Y-%m-%d %H:%M:%S')
        self.stream_interval = self.data_config.get('stream_interval', 5)
        
        self._data: Optional[pd.DataFrame] = None
    
    def load_data(self, csv_path: Optional[str] = None) -> pd.DataFrame:
        path = csv_path or self.csv_path
        
        if not os.path.exists(path):
            raise FileNotFoundError(f"数据文件不存在: {path}")
        
        df = pd.read_csv(path)
        
        df = self._preprocess_data(df)
        
        self._data = df
        return df
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.timestamp_col in df.columns:
            try:
                df[self.timestamp_col] = pd.to_datetime(
                    df[self.timestamp_col],
                    format=self.time_format,
                    errors='coerce'
                )
            except Exception:
                df[self.timestamp_col] = pd.to_datetime(
                    df[self.timestamp_col],
                    errors='coerce'
                )
            
            df = df.dropna(subset=[self.timestamp_col])
            df = df.sort_values(by=self.timestamp_col)
        
        if self.power_col in df.columns:
            df[self.power_col] = pd.to_numeric(df[self.power_col], errors='coerce')
            df = df.dropna(subset=[self.power_col])
        
        return df
    
    def get_device_data(self, device_id: str) -> pd.DataFrame:
        if self._data is None:
            raise ValueError("数据未加载，请先调用 load_data()")
        
        return self._data[self._data[self.device_col] == device_id].copy()
    
    def get_all_devices(self) -> list:
        if self._data is None:
            raise ValueError("数据未加载，请先调用 load_data()")
        
        return self._data[self.device_col].unique().tolist()
    
    def stream_data(self, chunk_size: int = 10, interval: Optional[float] = None) -> Iterator[pd.DataFrame]:
        if self._data is None:
            raise ValueError("数据未加载，请先调用 load_data()")
        
        wait_interval = interval or self.stream_interval
        total_rows = len(self._data)
        
        for start in range(0, total_rows, chunk_size):
            end = min(start + chunk_size, total_rows)
            chunk = self._data.iloc[start:end].copy()
            yield chunk
            
            if end < total_rows:
                time.sleep(wait_interval)
    
    def stream_by_device(self, device_id: str, chunk_size: int = 10, 
                         interval: Optional[float] = None) -> Iterator[pd.DataFrame]:
        device_data = self.get_device_data(device_id)
        
        wait_interval = interval or self.stream_interval
        total_rows = len(device_data)
        
        for start in range(0, total_rows, chunk_size):
            end = min(start + chunk_size, total_rows)
            chunk = device_data.iloc[start:end].copy()
            yield chunk
            
            if end < total_rows:
                time.sleep(wait_interval)
    
    @property
    def data(self) -> Optional[pd.DataFrame]:
        return self._data
