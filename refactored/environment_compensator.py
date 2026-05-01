import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json


class SeasonType(Enum):
    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"


class WeatherEventType(Enum):
    NORMAL = "normal"
    LATE_SPRING_COLD = "late_spring_cold"
    COLD_WAVE = "cold_wave"
    HEAT_WAVE = "heat_wave"
    RAPID_CHANGE = "rapid_change"


@dataclass
class SeasonalProfile:
    season: SeasonType
    start_month: int
    end_month: int
    
    avg_temperature_min: float
    avg_temperature_max: float
    
    typical_events: List[str] = field(default_factory=list)
    
    hvac_heating_factor: float = 0.0
    hvac_cooling_factor: float = 0.0
    
    threshold_adjustment_factor: float = 1.0
    window_adjustment_factor: float = 1.0


CHANGCHUN_SEASONAL_PROFILES: Dict[SeasonType, SeasonalProfile] = {
    SeasonType.WINTER: SeasonalProfile(
        season=SeasonType.WINTER,
        start_month=11,
        end_month=3,
        avg_temperature_min=-20.0,
        avg_temperature_max=-5.0,
        typical_events=["cold_wave"],
        hvac_heating_factor=0.9,
        hvac_cooling_factor=0.0,
        threshold_adjustment_factor=1.3,
        window_adjustment_factor=1.2,
    ),
    SeasonType.SPRING: SeasonalProfile(
        season=SeasonType.SPRING,
        start_month=4,
        end_month=5,
        avg_temperature_min=0.0,
        avg_temperature_max=20.0,
        typical_events=["late_spring_cold", "rapid_change"],
        hvac_heating_factor=0.4,
        hvac_cooling_factor=0.1,
        threshold_adjustment_factor=1.5,
        window_adjustment_factor=1.3,
    ),
    SeasonType.SUMMER: SeasonalProfile(
        season=SeasonType.SUMMER,
        start_month=6,
        end_month=8,
        avg_temperature_min=18.0,
        avg_temperature_max=30.0,
        typical_events=["heat_wave"],
        hvac_heating_factor=0.0,
        hvac_cooling_factor=0.8,
        threshold_adjustment_factor=1.2,
        window_adjustment_factor=1.1,
    ),
    SeasonType.AUTUMN: SeasonalProfile(
        season=SeasonType.AUTUMN,
        start_month=9,
        end_month=10,
        avg_temperature_min=5.0,
        avg_temperature_max=20.0,
        typical_events=["rapid_change"],
        hvac_heating_factor=0.2,
        hvac_cooling_factor=0.3,
        threshold_adjustment_factor=1.3,
        window_adjustment_factor=1.2,
    ),
}


@dataclass
class WeatherCondition:
    timestamp: datetime
    temperature: float
    humidity: float = 50.0
    wind_speed: float = 0.0
    
    temp_change_1h: float = 0.0
    temp_change_24h: float = 0.0
    
    season_type: SeasonType = SeasonType.SPRING
    event_type: WeatherEventType = WeatherEventType.NORMAL
    
    is_weather_driven_anomaly: bool = False
    anomaly_context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DynamicThreshold:
    base_lower: float
    base_upper: float
    
    adjusted_lower: float
    adjusted_upper: float
    
    season_factor: float
    event_factor: float
    temperature_factor: float
    temp_change_factor: float
    
    is_suppressed: bool = False
    suppression_reason: str = ""
    
    effective_window: int = 50
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_lower": self.base_lower,
            "base_upper": self.base_upper,
            "adjusted_lower": self.adjusted_lower,
            "adjusted_upper": self.adjusted_upper,
            "season_factor": self.season_factor,
            "event_factor": self.event_factor,
            "temperature_factor": self.temperature_factor,
            "temp_change_factor": self.temp_change_factor,
            "is_suppressed": self.is_suppressed,
            "suppression_reason": self.suppression_reason,
            "effective_window": self.effective_window,
        }


class SeasonDetector:
    def __init__(self):
        pass
    
    def detect(self, month: int) -> SeasonType:
        if month in [11, 12, 1, 2, 3]:
            return SeasonType.WINTER
        elif month in [4, 5]:
            return SeasonType.SPRING
        elif month in [6, 7, 8]:
            return SeasonType.SUMMER
        elif month in [9, 10]:
            return SeasonType.AUTUMN
        else:
            return SeasonType.SPRING
    
    def get_profile(self, month: int) -> SeasonalProfile:
        season = self.detect(month)
        return CHANGCHUN_SEASONAL_PROFILES[season]


class WeatherEventDetector:
    LATE_SPRING_COLD_THRESHOLD = -8.0
    COLD_WAVE_THRESHOLD = -10.0
    HEAT_WAVE_THRESHOLD = 8.0
    RAPID_CHANGE_THRESHOLD = 5.0
    
    def __init__(self):
        pass
    
    def detect(self, 
               current_temp: float,
               temp_change_24h: float,
               month: int) -> Tuple[WeatherEventType, Dict[str, Any]]:
        context = {}
        
        if month in [4, 5] and temp_change_24h <= self.LATE_SPRING_COLD_THRESHOLD:
            context = {
                "temp_drop": temp_change_24h,
                "month": month,
                "description": "倒春寒：4-5月气温骤降",
            }
            return WeatherEventType.LATE_SPRING_COLD, context
        
        if temp_change_24h <= self.COLD_WAVE_THRESHOLD:
            context = {
                "temp_drop": temp_change_24h,
                "description": "寒潮：24小时气温骤降10°C以上",
            }
            return WeatherEventType.COLD_WAVE, context
        
        if temp_change_24h >= self.HEAT_WAVE_THRESHOLD:
            context = {
                "temp_rise": temp_change_24h,
                "description": "热浪：24小时气温骤升8°C以上",
            }
            return WeatherEventType.HEAT_WAVE, context
        
        if abs(temp_change_24h) >= self.RAPID_CHANGE_THRESHOLD:
            context = {
                "temp_change": temp_change_24h,
                "description": "气温快速变化",
            }
            return WeatherEventType.RAPID_CHANGE, context
        
        return WeatherEventType.NORMAL, {}


class TemperatureEffectModel:
    HVAC_COMFORT_TEMP = 22.0
    
    def __init__(self):
        pass
    
    def calculate_hvac_load_factor(self, 
                                    outdoor_temp: float,
                                    season_type: SeasonType) -> float:
        season_profile = CHANGCHUN_SEASONAL_PROFILES[season_type]
        
        temp_diff = self.HVAC_COMFORT_TEMP - outdoor_temp
        
        if temp_diff > 0:
            heating_load = min(temp_diff / 15.0, 1.0)
            total_load = heating_load * season_profile.hvac_heating_factor
        else:
            cooling_load = min(abs(temp_diff) / 10.0, 1.0)
            total_load = cooling_load * season_profile.hvac_cooling_factor
        
        return max(0.0, min(1.0, total_load))
    
    def calculate_expected_power(self,
                                  base_power: float,
                                  outdoor_temp: float,
                                  season_type: SeasonType) -> float:
        load_factor = self.calculate_hvac_load_factor(outdoor_temp, season_type)
        expected_power = base_power * (1.0 + load_factor)
        return expected_power
    
    def calculate_temperature_factor(self,
                                      outdoor_temp: float,
                                      base_temp: float = 15.0) -> float:
        temp_diff = abs(outdoor_temp - base_temp)
        
        if temp_diff > 20:
            factor = 1.5
        elif temp_diff > 10:
            factor = 1.3
        else:
            factor = 1.0
        
        return factor
    
    def calculate_temp_change_factor(self,
                                      temp_change_24h: float) -> float:
        abs_change = abs(temp_change_24h)
        
        if abs_change > 10:
            factor = 1.8
        elif abs_change > 5:
            factor = 1.5
        elif abs_change > 3:
            factor = 1.3
        else:
            factor = 1.0
        
        return factor


class DynamicThresholdAdjuster:
    def __init__(self):
        self.season_detector = SeasonDetector()
        self.weather_event_detector = WeatherEventDetector()
        self.temp_model = TemperatureEffectModel()
    
    def adjust_threshold(self,
                         base_lower: float,
                         base_upper: float,
                         baseline_power: float,
                         baseline_std: float,
                         weather_condition: WeatherCondition,
                         device_type: str = "generic") -> DynamicThreshold:
        season_profile = CHANGCHUN_SEASONAL_PROFILES[weather_condition.season_type]
        
        season_factor = season_profile.threshold_adjustment_factor
        
        event_factor = 1.0
        is_suppressed = False
        suppression_reason = ""
        
        if weather_condition.event_type == WeatherEventType.LATE_SPRING_COLD:
            event_factor = 2.0
            is_suppressed = True
            suppression_reason = "倒春寒天气，抑制异常报警"
        
        elif weather_condition.event_type == WeatherEventType.COLD_WAVE:
            event_factor = 1.8
            is_suppressed = True
            suppression_reason = "寒潮天气，抑制异常报警"
        
        elif weather_condition.event_type == WeatherEventType.HEAT_WAVE:
            event_factor = 1.6
            is_suppressed = True
            suppression_reason = "热浪天气，抑制异常报警"
        
        elif weather_condition.event_type == WeatherEventType.RAPID_CHANGE:
            event_factor = 1.5
            is_suppressed = True
            suppression_reason = "气温快速变化，抑制异常报警"
        
        temperature_factor = self.temp_model.calculate_temperature_factor(
            weather_condition.temperature
        )
        
        temp_change_factor = self.temp_model.calculate_temp_change_factor(
            weather_condition.temp_change_24h
        )
        
        total_factor = season_factor * event_factor * temperature_factor * temp_change_factor
        
        base_range = base_upper - base_lower
        if base_range <= 0:
            base_range = baseline_std * 6
            base_lower = baseline_power - baseline_std * 3
            base_upper = baseline_power + baseline_std * 3
        
        adjustment = (base_range / 2) * (total_factor - 1.0)
        
        adjusted_lower = base_lower - adjustment
        adjusted_upper = base_upper + adjustment
        
        if is_suppressed:
            adjusted_lower -= baseline_std * 2
            adjusted_upper += baseline_std * 2
        
        effective_window = int(50 * season_profile.window_adjustment_factor)
        effective_window = max(20, min(200, effective_window))
        
        return DynamicThreshold(
            base_lower=base_lower,
            base_upper=base_upper,
            adjusted_lower=adjusted_lower,
            adjusted_upper=adjusted_upper,
            season_factor=season_factor,
            event_factor=event_factor,
            temperature_factor=temperature_factor,
            temp_change_factor=temp_change_factor,
            is_suppressed=is_suppressed,
            suppression_reason=suppression_reason,
            effective_window=effective_window,
        )
    
    def is_weather_driven_anomaly(self,
                                    power: float,
                                    baseline_power: float,
                                    baseline_std: float,
                                    weather_condition: WeatherCondition,
                                    threshold: DynamicThreshold) -> Tuple[bool, Dict[str, Any]]:
        is_outside_base = (power < threshold.base_lower) or (power > threshold.base_upper)
        
        is_outside_adjusted = (power < threshold.adjusted_lower) or (power > threshold.adjusted_upper)
        
        is_weather_driven = False
        context = {}
        
        if is_outside_base and not is_outside_adjusted:
            is_weather_driven = True
            context = {
                "weather_type": weather_condition.event_type.value,
                "season": weather_condition.season_type.value,
                "temperature": weather_condition.temperature,
                "temp_change_24h": weather_condition.temp_change_24h,
                "base_lower": threshold.base_lower,
                "base_upper": threshold.base_upper,
                "adjusted_lower": threshold.adjusted_lower,
                "adjusted_upper": threshold.adjusted_upper,
                "is_suppressed": threshold.is_suppressed,
                "suppression_reason": threshold.suppression_reason,
            }
        
        return is_weather_driven, context


class EnvironmentCompensator:
    def __init__(self):
        self.season_detector = SeasonDetector()
        self.weather_event_detector = WeatherEventDetector()
        self.temp_model = TemperatureEffectModel()
        self.threshold_adjuster = DynamicThresholdAdjuster()
        
        self.weather_history: List[WeatherCondition] = []
    
    def analyze_current_conditions(self,
                                    temperature: float,
                                    timestamp: Optional[datetime] = None,
                                    humidity: float = 50.0,
                                    wind_speed: float = 0.0,
                                    temp_history: Optional[List[float]] = None) -> WeatherCondition:
        if timestamp is None:
            timestamp = datetime.now()
        
        month = timestamp.month
        season_type = self.season_detector.detect(month)
        
        temp_change_24h = 0.0
        if temp_history and len(temp_history) >= 2:
            temp_change_24h = temperature - temp_history[0]
        
        temp_change_1h = 0.0
        if temp_history and len(temp_history) >= 12:
            temp_change_1h = temperature - temp_history[-12]
        
        event_type, event_context = self.weather_event_detector.detect(
            temperature, temp_change_24h, month
        )
        
        is_weather_driven = event_type != WeatherEventType.NORMAL
        
        condition = WeatherCondition(
            timestamp=timestamp,
            temperature=temperature,
            humidity=humidity,
            wind_speed=wind_speed,
            temp_change_1h=temp_change_1h,
            temp_change_24h=temp_change_24h,
            season_type=season_type,
            event_type=event_type,
            is_weather_driven_anomaly=is_weather_driven,
            anomaly_context=event_context,
        )
        
        self.weather_history.append(condition)
        
        if len(self.weather_history) > 1000:
            self.weather_history = self.weather_history[-1000:]
        
        return condition
    
    def generate_micropython_code(self,
                                    include_seasonal: bool = True,
                                    include_event_detection: bool = True) -> str:
        code = """
# ============================================
# 环境耦合补偿模块 - MicroPython版本
# 用于STM32等边缘设备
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

# 长春季节配置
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

# 天气事件阈值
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
    
    def update_temperature(self, temp, timestamp=None):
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
    
    def is_anomaly(self, power, adjusted_threshold):
        lower = adjusted_threshold["adjusted_lower"]
        upper = adjusted_threshold["adjusted_upper"]
        
        if power < lower or power > upper:
            if adjusted_threshold["should_suppress"]:
                return False, "suppressed"
            else:
                return True, "real"
        else:
            return False, "normal"

"""
        return code
    
    def generate_threshold_config(self,
                                   baseline_power: float,
                                   baseline_std: float,
                                   output_path: Optional[str] = None) -> Dict[str, Any]:
        config = {
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
            "baseline": {
                "power": baseline_power,
                "std": baseline_std,
                "lower": baseline_power - baseline_std * 3,
                "upper": baseline_power + baseline_std * 3,
            },
            "seasonal_adjustments": {
                season.value: {
                    "threshold_factor": profile.threshold_adjustment_factor,
                    "window_factor": profile.window_adjustment_factor,
                    "months": profile.start_month
                    if profile.start_month <= profile.end_month
                    else list(range(profile.start_month, 13)) + list(range(1, profile.end_month + 1)),
                }
                for season, profile in CHANGCHUN_SEASONAL_PROFILES.items()
            },
            "event_thresholds": {
                "late_spring_cold": WeatherEventDetector.LATE_SPRING_COLD_THRESHOLD,
                "cold_wave": WeatherEventDetector.COLD_WAVE_THRESHOLD,
                "heat_wave": WeatherEventDetector.HEAT_WAVE_THRESHOLD,
                "rapid_change": WeatherEventDetector.RAPID_CHANGE_THRESHOLD,
            },
        }
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        
        return config


def print_environment_compensation_demo():
    print("\n" + "=" * 60)
    print("环境耦合补偿模块演示")
    print("=" * 60)
    
    compensator = EnvironmentCompensator()
    
    print("\n[1] 长春4月末春寒场景模拟...")
    
    april_25 = datetime(2026, 4, 25, 10, 0, 0)
    
    temp_history = [
        15.0, 14.5, 14.0, 13.5, 13.0,
        12.5, 12.0, 11.5, 11.0, 10.5,
        10.0, 9.5, 9.0, 8.5, 8.0,
        7.5, 7.0, 6.5, 6.0, 5.5,
        5.0, 4.5, 4.0, 3.5, 3.0,
    ]
    
    current_temp = 2.0
    
    condition = compensator.analyze_current_conditions(
        temperature=current_temp,
        timestamp=april_25,
        temp_history=temp_history,
    )
    
    print(f"  日期: {april_25.strftime('%Y-%m-%d %H:%M')}")
    print(f"  当前气温: {current_temp}°C")
    print(f"  24小时降温: {condition.temp_change_24h:.1f}°C")
    print(f"  季节: {condition.season_type.value}")
    print(f"  天气事件: {condition.event_type.value}")
    
    print("\n[2] 动态阈值调整...")
    
    baseline_power = 500.0
    baseline_std = 30.0
    
    threshold = compensator.threshold_adjuster.adjust_threshold(
        base_lower=baseline_power - baseline_std * 3,
        base_upper=baseline_power + baseline_std * 3,
        baseline_power=baseline_power,
        baseline_std=baseline_std,
        weather_condition=condition,
    )
    
    print(f"  基线阈值: [{threshold.base_lower:.1f}, {threshold.base_upper:.1f}] kW")
    print(f"  调整后阈值: [{threshold.adjusted_lower:.1f}, {threshold.adjusted_upper:.1f}] kW")
    print(f"  季节因子: {threshold.season_factor}")
    print(f"  事件因子: {threshold.event_factor}")
    print(f"  温度因子: {threshold.temperature_factor}")
    print(f"  温变因子: {threshold.temp_change_factor}")
    print(f"  窗口大小: {threshold.effective_window}")
    print(f"  抑制报警: {'是 - ' + threshold.suppression_reason if threshold.is_suppressed else '否'}")
    
    print("\n[3] 测试功率异常判断...")
    
    test_power = 700.0
    
    is_weather_driven, context = compensator.threshold_adjuster.is_weather_driven_anomaly(
        power=test_power,
        baseline_power=baseline_power,
        baseline_std=baseline_std,
        weather_condition=condition,
        threshold=threshold,
    )
    
    print(f"  测试功率: {test_power} kW")
    print(f"  气象驱动异常: {'是' if is_weather_driven else '否'}")
    
    if is_weather_driven:
        print(f"  原因: {context.get('suppression_reason', 'N/A')}")
        print(f"  说明: 此异常由气象因素驱动，不应作为设备故障报警")
    
    print("\n[4] 生成MicroPython代码...")
    mp_code = compensator.generate_micropython_code()
    print(f"  生成代码行数: {len(mp_code.split(chr(10)))}")
    print(f"  代码大小估算: {len(mp_code) / 1024:.2f} KB")
    
    print("\n" + "=" * 60)
    print("✅ 环境耦合补偿模块演示完成")
    print("=" * 60)


if __name__ == "__main__":
    print_environment_compensation_demo()
