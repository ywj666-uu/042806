from typing import Dict, Any, Optional, Type
from detectors.base_detector import BaseDetector
from detectors.zscore_detector import ZScoreDetector
from detectors.moving_average_detector import MovingAverageDetector
from detectors.isolation_forest_detector import IsolationForestDetector


DETECTOR_REGISTRY: Dict[str, Type[BaseDetector]] = {
    'zscore': ZScoreDetector,
    'z-score': ZScoreDetector,
    'moving_average': MovingAverageDetector,
    'moving-avarage': MovingAverageDetector,
    'isolation_forest': IsolationForestDetector,
    'isolation-forest': IsolationForestDetector,
}


class DetectorFactory:
    @staticmethod
    def create(method: str, config: Optional[Dict[str, Any]] = None) -> BaseDetector:
        method_lower = method.lower()
        
        if method_lower not in DETECTOR_REGISTRY:
            raise ValueError(
                f"未知的检测方法: {method}。"
                f"可用方法: {list(DETECTOR_REGISTRY.keys())}"
            )
        
        detector_class = DETECTOR_REGISTRY[method_lower]
        return detector_class(config)
    
    @staticmethod
    def get_available_methods() -> list:
        return list(DETECTOR_REGISTRY.keys())
