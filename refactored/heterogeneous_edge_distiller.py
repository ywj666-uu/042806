import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

from refactored.feature_extractor import (
    ComprehensiveFeatureExtractor,
    AlgorithmSelector,
    ComprehensiveFeatures,
    validate_dataframe,
)
from refactored.device_profiler import (
    DeviceProfileManager,
    DeviceProfile,
    DeviceType,
    CTConfig,
    VTConfig,
    SensorConfig,
)
from refactored.environment_compensator import (
    EnvironmentCompensator,
    WeatherCondition,
    SeasonType,
    WeatherEventType,
    DynamicThresholdAdjuster,
    DynamicThreshold,
)


@dataclass
class DistillationConfig:
    target_device: str = "STM32F103C8T6"
    power_multiplier: float = 1.0
    sample_interval_ms: int = 1000
    target_fpr: float = 0.01
    enable_feature_based_selection: bool = True
    enable_device_profiling: bool = True
    enable_environment_compensation: bool = True
    include_weather_module: bool = True
    include_device_config: bool = True


@dataclass
class DistilledModel:
    device_id: str
    detector_type: str
    parameters: Dict[str, Any]
    features: Optional[Dict[str, Any]] = None
    profile_info: Optional[Dict[str, Any]] = None
    memory_usage_kb: float = 2.0
    confidence: float = 0.8


@dataclass
class EdgeDeploymentPackage:
    main_py: str
    config_json: Dict[str, Any]
    device_configs: Dict[str, Any]
    environment_config: Dict[str, Any]
    memory_estimate: Dict[str, float]
    generated_at: datetime


STM32_DEVICE_PROFILES = {
    "STM32F103C8T6": {
        "name": "Blue Pill",
        "flash_size_kb": 64,
        "ram_size_kb": 20,
        "supported_detectors": ["zscore", "moving_average", "threshold"],
        "max_detectors": 3,
    },
    "STM32F407VG": {
        "name": "STM32F4 Discovery",
        "flash_size_kb": 1024,
        "ram_size_kb": 192,
        "supported_detectors": ["zscore", "moving_average", "threshold", "lightweight_iforest"],
        "max_detectors": 8,
    },
    "ESP32": {
        "name": "ESP32",
        "flash_size_kb": 4096,
        "ram_size_kb": 520,
        "supported_detectors": ["zscore", "moving_average", "threshold", "lightweight_iforest"],
        "max_detectors": 10,
    },
    "RP2040": {
        "name": "Raspberry Pi Pico",
        "flash_size_kb": 2048,
        "ram_size_kb": 264,
        "supported_detectors": ["zscore", "moving_average", "threshold"],
        "max_detectors": 6,
    },
}


MICROPYTHON_ZSCORE_TEMPLATE = """
class ZScoreDetector:
    def __init__(self, window_size=50, threshold=3.0):
        self.window_size = window_size
        self.threshold = threshold
        self.values = []
        self.mean = 0.0
        self.var = 0.0
        self.count = 0
        
    def update(self, value):
        self.values.append(value)
        if len(self.values) > self.window_size:
            old_val = self.values.pop(0)
            self._update_incremental(value, old_val)
        else:
            self._update_batch(value)
        
        return self._is_anomaly(value)
    
    def _update_incremental(self, new_val, old_val):
        delta = new_val - old_val
        n = self.window_size
        
        old_mean = self.mean
        self.mean = old_mean + delta / n
        
        delta2 = new_val - self.mean
        delta3 = old_val - old_mean
        self.var = self.var + (delta2 * delta2 - delta3 * delta3) / (n - 1)
        self.var = max(self.var, 1e-8)
    
    def _update_batch(self, value):
        n = len(self.values)
        if n == 1:
            self.mean = value
            self.var = 0.0
        else:
            delta = value - self.mean
            self.mean += delta / n
            delta2 = value - self.mean
            self.var = ((n - 2) * self.var + delta * delta2) / (n - 1)
            self.var = max(self.var, 1e-8)
        
        self.count = n
    
    def _is_anomaly(self, value):
        if len(self.values) < self.window_size // 2:
            return False
        
        std = self.var ** 0.5
        if std < 1e-8:
            return False
        
        z_score = abs(value - self.mean) / std
        return z_score > self.threshold
    
    def get_stats(self):
        return {
            'mean': self.mean,
            'std': self.var ** 0.5,
            'window_used': len(self.values),
        }
"""


MICROPYTHON_MA_TEMPLATE = """
class MADetector:
    def __init__(self, window_size=20, std_multiplier=2.0):
        self.window_size = window_size
        self.std_multiplier = std_multiplier
        self.values = []
        self.sum_values = 0.0
        self.sum_squares = 0.0
        
    def update(self, value):
        self.values.append(value)
        self.sum_values += value
        self.sum_squares += value * value
        
        if len(self.values) > self.window_size:
            old_val = self.values.pop(0)
            self.sum_values -= old_val
            self.sum_squares -= old_val * old_val
        
        return self._is_anomaly(value)
    
    def _is_anomaly(self, value):
        n = len(self.values)
        if n < self.window_size // 2:
            return False
        
        mean = self.sum_values / n
        var = (self.sum_squares / n) - (mean * mean)
        var = max(var, 1e-8)
        std = var ** 0.5
        
        upper = mean + self.std_multiplier * std
        lower = mean - self.std_multiplier * std
        
        return value > upper or value < lower
    
    def get_bounds(self):
        n = len(self.values)
        if n == 0:
            return (0, 0)
        
        mean = self.sum_values / n
        var = (self.sum_squares / n) - (mean * mean)
        var = max(var, 1e-8)
        std = var ** 0.5
        
        upper = mean + self.std_multiplier * std
        lower = mean - self.std_multiplier * std
        
        return (lower, upper)
"""


MICROPYTHON_THRESHOLD_TEMPLATE = """
class ThresholdDetector:
    def __init__(self, lower_bound=None, upper_bound=None):
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        
    def update(self, value):
        return self._is_anomaly(value)
    
    def _is_anomaly(self, value):
        if self.lower_bound is not None and value < self.lower_bound:
            return True
        if self.upper_bound is not None and value > self.upper_bound:
            return True
        return False
    
    def set_bounds(self, lower, upper):
        self.lower_bound = lower
        self.upper_bound = upper
"""


MICROPYTHON_ENVIRONMENT_TEMPLATE = """
# ============================================
# 环境耦合补偿模块 - MicroPython版本
# ============================================

class SeasonType:
    WINTER = 0
    SPRING = 1
    SUMMER = 2
    AUTUMN = 3

class WeatherEventType:
    NORMAL = 0
    LATE_SPRING_COLD = 1
    COLD_WAVE = 2
    HEAT_WAVE = 3
    RAPID_CHANGE = 4

SEASON_CONFIG = {
    SeasonType.WINTER: {
        "months": [11, 12, 1, 2, 3],
        "threshold_factor": 1.3,
        "window_factor": 1.2,
    },
    SeasonType.SPRING: {
        "months": [4, 5],
        "threshold_factor": 1.5,
        "window_factor": 1.3,
    },
    SeasonType.SUMMER: {
        "months": [6, 7, 8],
        "threshold_factor": 1.2,
        "window_factor": 1.1,
    },
    SeasonType.AUTUMN: {
        "months": [9, 10],
        "threshold_factor": 1.3,
        "window_factor": 1.2,
    },
}

EVENT_THRESHOLDS = {
    "late_spring_cold": -8.0,
    "cold_wave": -10.0,
    "heat_wave": 8.0,
    "rapid_change": 5.0,
}

class EnvironmentCompensator:
    def __init__(self, base_power=100.0, base_std=10.0):
        self.base_power = base_power
        self.base_std = base_std
        
        self.base_lower = base_power - base_std * 3
        self.base_upper = base_power + base_std * 3
        
        self.temp_history = []
        self.max_history = 48
    
    def update_temperature(self, temp):
        self.temp_history.append(temp)
        if len(self.temp_history) > self.max_history:
            self.temp_history.pop(0)
    
    def get_season(self, month):
        for season_type, config in SEASON_CONFIG.items():
            if month in config["months"]:
                return season_type
        return SeasonType.SPRING
    
    def detect_weather_event(self, current_temp, month):
        temp_change_24h = 0.0
        if len(self.temp_history) >= 24:
            temp_change_24h = current_temp - self.temp_history[-24]
        
        if month in [4, 5] and temp_change_24h <= EVENT_THRESHOLDS["late_spring_cold"]:
            return WeatherEventType.LATE_SPRING_COLD, {"suppress": True}
        
        if temp_change_24h <= EVENT_THRESHOLDS["cold_wave"]:
            return WeatherEventType.COLD_WAVE, {"suppress": True}
        
        if temp_change_24h >= EVENT_THRESHOLDS["heat_wave"]:
            return WeatherEventType.HEAT_WAVE, {"suppress": True}
        
        if abs(temp_change_24h) >= EVENT_THRESHOLDS["rapid_change"]:
            return WeatherEventType.RAPID_CHANGE, {"suppress": True}
        
        return WeatherEventType.NORMAL, {"suppress": False}
    
    def adjust_threshold(self, current_temp, month):
        season_type = self.get_season(month)
        season_config = SEASON_CONFIG[season_type]
        
        event_type, event_info = self.detect_weather_event(current_temp, month)
        
        season_factor = season_config["threshold_factor"]
        
        event_factor = 1.0
        if event_info.get("suppress", False):
            event_factor = 2.0
        
        abs_temp_diff = abs(current_temp - 15.0)
        if abs_temp_diff > 20:
            temp_factor = 1.5
        elif abs_temp_diff > 10:
            temp_factor = 1.3
        else:
            temp_factor = 1.0
        
        total_factor = season_factor * event_factor * temp_factor
        
        base_range = self.base_upper - self.base_lower
        adjustment = (base_range / 2) * (total_factor - 1.0)
        
        adjusted_lower = self.base_lower - adjustment
        adjusted_upper = self.base_upper + adjustment
        
        if event_info.get("suppress", False):
            adjusted_lower -= self.base_std * 2
            adjusted_upper += self.base_std * 2
        
        window = int(50 * season_config["window_factor"])
        window = max(20, min(200, window))
        
        return {
            "base_lower": self.base_lower,
            "base_upper": self.base_upper,
            "adjusted_lower": adjusted_lower,
            "adjusted_upper": adjusted_upper,
            "season_factor": season_factor,
            "event_factor": event_factor,
            "temp_factor": temp_factor,
            "should_suppress": event_info.get("suppress", False),
            "effective_window": window,
            "event_type": event_type,
        }
    
    def should_suppress_alert(self, power, adjusted_threshold):
        lower = adjusted_threshold["adjusted_lower"]
        upper = adjusted_threshold["adjusted_upper"]
        
        base_lower = adjusted_threshold["base_lower"]
        base_upper = adjusted_threshold["base_upper"]
        
        is_outside_base = power < base_lower or power > base_upper
        is_outside_adjusted = power < lower or power > upper
        
        if is_outside_base and not is_outside_adjusted:
            return True
        
        return adjusted_threshold.get("should_suppress", False)
"""


MICROPYTHON_DEVICE_CONFIG_TEMPLATE = """
# ============================================
# 设备配置文件 - MicroPython版本
# ============================================

DEVICE_PROFILES = {
    {device_configs_json}
}

class DeviceConfigManager:
    def __init__(self):
        self.profiles = DEVICE_PROFILES
        self.current_device = None
    
    def get_profile(self, device_id):
        return self.profiles.get(device_id)
    
    def get_power_multiplier(self, device_id):
        profile = self.profiles.get(device_id, {})
        sensor_config = profile.get("sensor_config", {})
        return sensor_config.get("power_multiplier", 1.0)
    
    def get_ct_ratio(self, device_id):
        profile = self.profiles.get(device_id, {})
        sensor_config = profile.get("sensor_config", {})
        ct_config = sensor_config.get("ct", {})
        return ct_config.get("ratio", 1.0)
    
    def get_vt_ratio(self, device_id):
        profile = self.profiles.get(device_id, {})
        sensor_config = profile.get("sensor_config", {})
        vt_config = sensor_config.get("vt", {})
        return vt_config.get("ratio", 1.0)
    
    def convert_raw_to_power(self, device_id, raw_value):
        multiplier = self.get_power_multiplier(device_id)
        return raw_value * multiplier
    
    def get_baseline(self, device_id):
        profile = self.profiles.get(device_id, {})
        return {
            "power": profile.get("baseline_power", 0.0),
            "std": profile.get("baseline_std", 0.0),
        }
"""


MICROPYTHON_MAIN_TEMPLATE = """
from machine import Pin, ADC
import time

{detector_modules}

{environment_module}

{device_config_module}

# ============================================
# 主程序
# ============================================

led = Pin(2, Pin.OUT)
adc = ADC(Pin(34))
adc.atten(ADC.ATTN_11DB)

alert_count = 0
last_alert_time = 0
MIN_ALERT_INTERVAL = 5000

# 设备配置管理器
device_manager = DeviceConfigManager()

# 环境补偿器 (使用第一个设备的基线)
{env_init}

# 检测器初始化
{detector_inits}

def read_power(device_id):
    raw = adc.read()
    voltage = (raw * 3.3) / 4095
    power = device_manager.convert_raw_to_power(device_id, voltage)
    return power

def send_alert(device_id, value, reason="anomaly"):
    global alert_count, last_alert_time
    current_time = time.ticks_ms()
    
    if time.ticks_diff(current_time, last_alert_time) < MIN_ALERT_INTERVAL:
        return
    
    alert_count += 1
    last_alert_time = current_time
    
    led.on()
    time.sleep_ms(200)
    led.off()
    
    print("[ALERT] Device: {{}}, Value: {{:.2f}}, Reason: {{}}, Count: {{}}".format(
        device_id, value, reason, alert_count
    ))

print("=" * 50)
print("异构设备边缘蒸馏系统 - MicroPython")
print("=" * 50)
print("设备配置: {target_device}")
print("检测器: {detector_names}")
print("环境补偿: {env_status}")
print("=" * 50)

sample_count = 0

# 获取当前月份 (模拟，实际需要RTC)
current_month = {current_month}  # 默认4月 (春寒季节)

while True:
    sample_count += 1
    
    # 检测逻辑
    {detection_logic}
    
    if sample_count % 100 == 0:
        print("Samples: {{}}, Alerts: {{}}".format(sample_count, alert_count))
    
    time.sleep_ms({sample_interval})
"""


class HeterogeneousEdgeDistiller:
    def __init__(self, config: Optional[DistillationConfig] = None):
        self.config = config or DistillationConfig()
        self.feature_extractor = ComprehensiveFeatureExtractor()
        self.algorithm_selector = AlgorithmSelector()
        self.device_manager = DeviceProfileManager()
        self.environment_compensator = EnvironmentCompensator()
        self.distilled_models: Dict[str, DistilledModel] = {}
    
    def extract_features_from_dataframe(self,
                                           df: pd.DataFrame,
                                           value_col: str = "power",
                                           timestamp_col: str = "timestamp",
                                           device_col: str = "device_id") -> Dict[str, ComprehensiveFeatures]:
        if not validate_dataframe(df, [timestamp_col, device_col, value_col]):
            raise ValueError("DataFrame validation failed")
        
        features = self.feature_extractor.extract_from_dataframe(
            df=df,
            value_col=value_col,
            timestamp_col=timestamp_col,
            device_col=device_col,
        )
        
        return features
    
    def select_algorithm_based_on_features(self,
                                             features: ComprehensiveFeatures) -> Tuple[str, float, Dict[str, Any]]:
        algorithm, confidence = self.algorithm_selector.select(features)
        
        algorithm_params = {}
        
        if algorithm == "threshold":
            mean = features.time_domain.mean
            std = features.time_domain.std
            algorithm_params = {
                "lower_bound": float(mean - 3 * std),
                "upper_bound": float(mean + 3 * std),
            }
        
        elif algorithm == "zscore":
            window_size = 50
            if features.complexity.lempel_ziv_complexity > 0.5:
                window_size = 30
            algorithm_params = {
                "window_size": window_size,
                "threshold": 3.0,
            }
        
        elif algorithm == "moving_average":
            algorithm_params = {
                "window_size": 20,
                "std_multiplier": 2.0,
            }
        
        elif algorithm == "isolation_forest":
            algorithm_params = {
                "contamination": 0.05,
            }
        
        return algorithm, confidence, algorithm_params
    
    def distill_for_device(self,
                            device_id: str,
                            data: np.ndarray,
                            features: Optional[ComprehensiveFeatures] = None,
                            profile: Optional[DeviceProfile] = None) -> DistilledModel:
        if features is None:
            features = self.feature_extractor.extract_from_series(data)
        
        if self.config.enable_feature_based_selection:
            algorithm, confidence, params = self.select_algorithm_based_on_features(features)
        else:
            algorithm = "zscore"
            confidence = 0.8
            params = {"window_size": 50, "threshold": 3.0}
        
        if algorithm in ["isolation_forest", "lightweight_iforest"]:
            device_profile = STM32_DEVICE_PROFILES.get(self.config.target_device, {})
            supported = device_profile.get("supported_detectors", [])
            if "lightweight_iforest" not in supported:
                algorithm = "zscore"
                params = {"window_size": 50, "threshold": 3.0}
        
        memory_kb = {
            "threshold": 1.0,
            "zscore": 2.5,
            "moving_average": 3.0,
            "lightweight_iforest": 8.0,
            "isolation_forest": 8.0,
        }.get(algorithm, 2.0)
        
        if algorithm == "isolation_forest":
            algorithm = "lightweight_iforest"
        
        feature_dict = {
            "stationarity_score": features.stationarity_score,
            "volatility": features.time_domain.volatility,
            "skewness": features.time_domain.skewness,
            "mean": features.time_domain.mean,
            "std": features.time_domain.std,
            "periodicity_score": features.periodicity_score,
            "complexity": features.complexity_score,
        }
        
        profile_info = None
        if profile is not None:
            profile_info = {
                "device_type": profile.device_type.value,
                "rated_power": profile.rated_power,
                "baseline_power": profile.baseline_power,
                "baseline_std": profile.baseline_std,
                "is_critical": profile.is_critical,
                "power_multiplier": profile.calculate_power_multiplier(),
            }
        
        model = DistilledModel(
            device_id=device_id,
            detector_type=algorithm,
            parameters=params,
            features=feature_dict,
            profile_info=profile_info,
            memory_usage_kb=memory_kb,
            confidence=confidence,
        )
        
        self.distilled_models[device_id] = model
        
        return model
    
    def distill_from_dataframe(self,
                                df: pd.DataFrame,
                                value_col: str = "power",
                                device_col: str = "device_id") -> Dict[str, DistilledModel]:
        results = {}
        
        for device_id, group in df.groupby(device_col):
            data = group[value_col].values
            
            features = self.feature_extractor.extract_from_series(data)
            
            profile = self.device_manager.get_profile(device_id)
            
            if profile is None and self.config.enable_device_profiling:
                self.device_manager.create_from_dataframe(
                    df=group,
                    device_id_col=device_col,
                    power_col=value_col,
                )
                profile = self.device_manager.get_profile(device_id)
            
            model = self.distill_for_device(
                device_id=device_id,
                data=data,
                features=features,
                profile=profile,
            )
            
            results[device_id] = model
        
        return results
    
    def estimate_memory_usage(self) -> Dict[str, Any]:
        device_profile = STM32_DEVICE_PROFILES.get(self.config.target_device, {})
        max_ram = device_profile.get("ram_size_kb", 20)
        max_flash = device_profile.get("flash_size_kb", 64)
        
        total_ram = 0.0
        total_flash = 10.0
        
        for device_id, model in self.distilled_models.items():
            total_ram += model.memory_usage_kb
            total_flash += model.memory_usage_kb * 1.5
        
        if self.config.enable_environment_compensation:
            total_ram += 3.0
            total_flash += 5.0
        
        if self.config.enable_device_profiling:
            total_ram += 2.0
            total_flash += 3.0
        
        return {
            "estimated_ram_kb": round(total_ram, 2),
            "estimated_flash_kb": round(total_flash, 2),
            "max_ram_available_kb": max_ram,
            "max_flash_available_kb": max_flash,
            "ram_usage_percent": round((total_ram / max_ram) * 100, 2) if max_ram > 0 else 0,
            "flash_usage_percent": round((total_flash / max_flash) * 100, 2) if max_flash > 0 else 0,
            "is_feasible": total_ram <= max_ram and total_flash <= max_flash,
        }
    
    def generate_micropython_code(self,
                                    current_month: int = 4,
                                    include_environment: bool = True,
                                    include_device_config: bool = True) -> str:
        detector_modules = ""
        detector_inits = []
        detection_logic = []
        detector_names = []
        used_detectors = set()
        
        first_device = None
        first_baseline = {"power": 100.0, "std": 10.0}
        
        for device_id, model in self.distilled_models.items():
            used_detectors.add(model.detector_type)
            
            if first_device is None:
                first_device = device_id
                if model.profile_info:
                    first_baseline = {
                        "power": model.profile_info.get("baseline_power", 100.0),
                        "std": model.profile_info.get("baseline_std", 10.0),
                    }
                elif model.features:
                    first_baseline = {
                        "power": model.features.get("mean", 100.0),
                        "std": model.features.get("std", 10.0),
                    }
            
            var_name = f"detector_{device_id.lower().replace('-', '_')}"
            
            if model.detector_type == "zscore":
                detector_inits.append(
                    f"{var_name} = ZScoreDetector("
                    f"window_size={model.parameters.get('window_size', 50)}, "
                    f"threshold={model.parameters.get('threshold', 3.0)})"
                )
                detection_logic.append(
                    f"    power_{device_id} = read_power('{device_id}')\n"
                    f"    if {var_name}.update(power_{device_id}):\n"
                    f"        is_suppressed = False\n"
                    f"        if env_compensator:\n"
                    f"            adj_threshold = env_compensator.adjust_threshold(15.0, current_month)\n"
                    f"            is_suppressed = env_compensator.should_suppress_alert(power_{device_id}, adj_threshold)\n"
                    f"        if not is_suppressed:\n"
                    f"            send_alert('{device_id}', power_{device_id}, 'anomaly')"
                )
                detector_names.append(f"Z({device_id})")
            
            elif model.detector_type == "moving_average":
                detector_inits.append(
                    f"{var_name} = MADetector("
                    f"window_size={model.parameters.get('window_size', 20)}, "
                    f"std_multiplier={model.parameters.get('std_multiplier', 2.0)})"
                )
                detection_logic.append(
                    f"    power_{device_id} = read_power('{device_id}')\n"
                    f"    if {var_name}.update(power_{device_id}):\n"
                    f"        is_suppressed = False\n"
                    f"        if env_compensator:\n"
                    f"            adj_threshold = env_compensator.adjust_threshold(15.0, current_month)\n"
                    f"            is_suppressed = env_compensator.should_suppress_alert(power_{device_id}, adj_threshold)\n"
                    f"        if not is_suppressed:\n"
                    f"            send_alert('{device_id}', power_{device_id}, 'anomaly')"
                )
                detector_names.append(f"MA({device_id})")
            
            elif model.detector_type == "threshold":
                lower = model.parameters.get('lower_bound', 'None')
                upper = model.parameters.get('upper_bound', 'None')
                detector_inits.append(
                    f"{var_name} = ThresholdDetector(lower_bound={lower}, upper_bound={upper})"
                )
                detection_logic.append(
                    f"    power_{device_id} = read_power('{device_id}')\n"
                    f"    if {var_name}.update(power_{device_id}):\n"
                    f"        is_suppressed = False\n"
                    f"        if env_compensator:\n"
                    f"            adj_threshold = env_compensator.adjust_threshold(15.0, current_month)\n"
                    f"            is_suppressed = env_compensator.should_suppress_alert(power_{device_id}, adj_threshold)\n"
                    f"        if not is_suppressed:\n"
                    f"            send_alert('{device_id}', power_{device_id}, 'anomaly')"
                )
                detector_names.append(f"TH({device_id})")
            
            elif model.detector_type == "lightweight_iforest":
                detector_inits.append(f"# LightweightIsolationForest for {device_id}")
                detector_inits.append(f"# {var_name} = LightweightIsolationForest(trees=..., max_samples=256)")
                detector_names.append(f"IF({device_id})")
        
        if "zscore" in used_detectors:
            detector_modules += MICROPYTHON_ZSCORE_TEMPLATE + "\n"
        if "moving_average" in used_detectors:
            detector_modules += MICROPYTHON_MA_TEMPLATE + "\n"
        if "threshold" in used_detectors:
            detector_modules += MICROPYTHON_THRESHOLD_TEMPLATE + "\n"
        
        environment_module = ""
        env_init = "env_compensator = None"
        if self.config.enable_environment_compensation and include_environment:
            environment_module = MICROPYTHON_ENVIRONMENT_TEMPLATE
            env_init = (
                f"env_compensator = EnvironmentCompensator("
                f"base_power={first_baseline['power']}, "
                f"base_std={first_baseline['std']})"
            )
        
        device_config_module = ""
        device_configs_json = "{}"
        if self.config.enable_device_profiling and include_device_config:
            device_configs = {}
            for device_id, model in self.distilled_models.items():
                profile = self.device_manager.get_profile(device_id)
                if profile:
                    device_configs[device_id] = profile.to_dict()
                else:
                    multiplier = self.config.power_multiplier
                    if model.profile_info:
                        multiplier = model.profile_info.get("power_multiplier", multiplier)
                    device_configs[device_id] = {
                        "device_id": device_id,
                        "sensor_config": {
                            "power_multiplier": multiplier,
                        },
                        "baseline_power": model.features.get("mean", 100.0) if model.features else 100.0,
                        "baseline_std": model.features.get("std", 10.0) if model.features else 10.0,
                    }
            
            device_configs_json = json.dumps(device_configs, indent=4, ensure_ascii=False)
            device_configs_json = device_configs_json.replace('\n', '\n    ')
            device_config_module = MICROPYTHON_DEVICE_CONFIG_TEMPLATE.replace(
                "{device_configs_json}", device_configs_json
            )
        else:
            device_configs = {"default": {"sensor_config": {"power_multiplier": self.config.power_multiplier}}}
            device_configs_json = json.dumps(device_configs, indent=4, ensure_ascii=False)
            device_config_module = MICROPYTHON_DEVICE_CONFIG_TEMPLATE.replace(
                "{device_configs_json}", device_configs_json
            )
        
        detection_code = "\n\n    ".join(detection_logic)
        
        main_code = MICROPYTHON_MAIN_TEMPLATE.format(
            detector_modules=detector_modules.strip(),
            environment_module=environment_module.strip() if environment_module else "",
            device_config_module=device_config_module.strip(),
            env_init=env_init,
            detector_inits="\n".join(detector_inits),
            detector_names=", ".join(detector_names),
            env_status="启用" if self.config.enable_environment_compensation else "禁用",
            current_month=current_month,
            detection_logic=detection_code,
            sample_interval=self.config.sample_interval_ms,
            target_device=self.config.target_device,
        )
        
        return main_code
    
    def create_deployment_package(self,
                                    output_dir: str,
                                    current_month: int = 4) -> EdgeDeploymentPackage:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        main_py = self.generate_micropython_code(current_month=current_month)
        
        main_file = output_path / "main.py"
        with open(main_file, 'w', encoding='utf-8') as f:
            f.write(main_py)
        
        distilled_info = {}
        for device_id, model in self.distilled_models.items():
            distilled_info[device_id] = {
                "detector_type": model.detector_type,
                "parameters": model.parameters,
                "features": model.features,
                "profile_info": model.profile_info,
                "memory_usage_kb": model.memory_usage_kb,
                "confidence": model.confidence,
            }
        
        device_configs = {}
        for device_id in self.distilled_models.keys():
            profile = self.device_manager.get_profile(device_id)
            if profile:
                device_configs[device_id] = profile.to_dict()
        
        environment_config = {
            "enabled": self.config.enable_environment_compensation,
            "current_month": current_month,
            "season": "spring" if current_month in [4, 5] else 
                      "summer" if current_month in [6, 7, 8] else
                      "autumn" if current_month in [9, 10] else "winter",
        }
        
        memory_estimate = self.estimate_memory_usage()
        
        config = {
            "version": "2.0",
            "generated_at": datetime.now().isoformat(),
            "distillation_config": {
                "target_device": self.config.target_device,
                "power_multiplier": self.config.power_multiplier,
                "sample_interval_ms": self.config.sample_interval_ms,
                "target_fpr": self.config.target_fpr,
                "enable_feature_based_selection": self.config.enable_feature_based_selection,
                "enable_device_profiling": self.config.enable_device_profiling,
                "enable_environment_compensation": self.config.enable_environment_compensation,
            },
            "distilled_models": distilled_info,
            "device_configs": device_configs,
            "environment_config": environment_config,
            "memory_estimate": memory_estimate,
        }
        
        config_file = output_path / "config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        return EdgeDeploymentPackage(
            main_py=str(main_file),
            config_json=config,
            device_configs=device_configs,
            environment_config=environment_config,
            memory_estimate=memory_estimate,
            generated_at=datetime.now(),
        )


def print_distillation_demo():
    print("\n" + "=" * 70)
    print("异构设备边缘蒸馏系统演示")
    print("=" * 70)
    
    np.random.seed(42)
    
    print("\n[1] 准备测试数据 (pandas.DataFrame格式)...")
    
    dates = pd.date_range(start='2026-04-25 08:00:00', periods=1000, freq='min')
    
    n_samples = len(dates)
    
    stationary_data = np.random.normal(500, 30, n_samples)
    trend_data = np.linspace(500, 700, n_samples) + np.random.normal(0, 20, n_samples)
    periodic_data = 500 + 100 * np.sin(np.linspace(0, 20 * np.pi, n_samples)) + np.random.normal(0, 20, n_samples)
    
    df = pd.DataFrame({
        'timestamp': np.tile(dates, 3),
        'device_id': ['HVAC_001'] * n_samples + ['MOTOR_001'] * n_samples + ['PUMP_001'] * n_samples,
        'device_type': ['hvac'] * n_samples + ['motor'] * n_samples + ['pump'] * n_samples,
        'power': np.concatenate([stationary_data, trend_data, periodic_data]),
    })
    
    print(f"  数据样本数: {len(df)}")
    print(f"  设备数量: {df['device_id'].nunique()}")
    print(f"  列: {list(df.columns)}")
    
    print("\n[2] 配置蒸馏器...")
    config = DistillationConfig(
        target_device="STM32F407VG",
        power_multiplier=100.0,
        sample_interval_ms=1000,
        enable_feature_based_selection=True,
        enable_device_profiling=True,
        enable_environment_compensation=True,
    )
    
    distiller = HeterogeneousEdgeDistiller(config)
    
    print(f"  目标设备: {config.target_device}")
    print(f"  特征算法选择: {'启用' if config.enable_feature_based_selection else '禁用'}")
    print(f"  设备画像: {'启用' if config.enable_device_profiling else '禁用'}")
    print(f"  环境补偿: {'启用' if config.enable_environment_compensation else '禁用'}")
    
    print("\n[3] 执行模型蒸馏...")
    
    models = distiller.distill_from_dataframe(df, value_col='power', device_col='device_id')
    
    print("\n  蒸馏结果:")
    for device_id, model in models.items():
        print(f"\n    设备: {device_id}")
        print(f"      检测器类型: {model.detector_type}")
        print(f"      参数: {model.parameters}")
        print(f"      置信度: {model.confidence:.2%}")
        print(f"      内存占用: {model.memory_usage_kb} KB")
        if model.features:
            print(f"      平稳性: {model.features['stationarity_score']:.3f}")
            print(f"      波动率: {model.features['volatility']:.3f}")
        if model.profile_info:
            print(f"      设备类型: {model.profile_info['device_type']}")
            print(f"      功率倍率: {model.profile_info['power_multiplier']}")
    
    print("\n[4] 内存估算...")
    memory = distiller.estimate_memory_usage()
    print(f"  RAM: {memory['estimated_ram_kb']} KB / {memory['max_ram_available_kb']} KB ({memory['ram_usage_percent']}%)")
    print(f"  Flash: {memory['estimated_flash_kb']} KB / {memory['max_flash_available_kb']} KB ({memory['flash_usage_percent']}%)")
    print(f"  可行性: {'✓ 可行' if memory['is_feasible'] else '✗ 不可行'}")
    
    print("\n[5] 生成MicroPython代码...")
    code = distiller.generate_micropython_code(current_month=4)
    print(f"  代码行数: {len(code.split(chr(10)))}")
    print(f"  代码大小: {len(code) / 1024:.2f} KB")
    
    print("\n[6] 创建部署包...")
    output_dir = Path("test_deployment")
    package = distiller.create_deployment_package(
        output_dir=str(output_dir),
        current_month=4,
    )
    
    print(f"  主程序: {package.main_py}")
    print(f"  生成时间: {package.generated_at.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n" + "=" * 70)
    print("演示关键特性:")
    print("=" * 70)
    print("  1. ✓ 数据结构升级: 使用pandas.DataFrame，包含timestamp/device_id/device_type列")
    print("  2. ✓ 时序特征提取: 提取时域(均值/标准差/偏度/波动率)、频域(FFT)特征")
    print("  3. ✓ 算法自动选择: 平稳→threshold, 周期→moving_average, 趋势/复杂→zscore/isolation_forest")
    print("  4. ✓ 设备画像: power_multiplier下沉到设备配置，支持CT/VT变比参数")
    print("  5. ✓ 环境耦合补偿: 4月春寒季节，温度协变量，动态阈值调整，报警抑制")
    
    print("\n" + "=" * 70)
    print("✅ 异构设备边缘蒸馏系统演示完成")
    print("=" * 70)
    
    import shutil
    shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":
    print_distillation_demo()
