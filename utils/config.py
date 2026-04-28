import yaml
import os
from typing import Dict, Any


class Config:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._config = {}
        self._initialized = True
    
    def load(self, config_path: str = None) -> None:
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "config.yaml"
            )
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self._config = yaml.safe_load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    @property
    def data(self) -> Dict[str, Any]:
        return self._config.get('data', {})
    
    @property
    def anomaly_detection(self) -> Dict[str, Any]:
        return self._config.get('anomaly_detection', {})
    
    @property
    def alert(self) -> Dict[str, Any]:
        return self._config.get('alert', {})


config = Config()
