import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json


class EnvironmentalEventType(Enum):
    NORMAL = "normal"
    RAPID_TEMPERATURE_DROP = "rapid_temp_drop"
    RAPID_TEMPERATURE_RISE = "rapid_temp_rise"
    STRONG_WIND = "strong_wind"
    HIGH_HUMIDITY = "high_humidity"
    LATE_SPRING_COLD = "late_spring_cold"


class DeviceThermalInertiaType(Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class EnvironmentalCovariates:
    timestamp: datetime
    
    current_temperature: float
    temperature_1h_change: float
    temperature_3h_change: float
    temperature_12h_change: float
    temperature_24h_change: float
    
    daily_temp_range: float
    daily_max_temp: float
    daily_min_temp: float
    
    wind_speed: float
    wind_gust: float
    wind_direction: float
    
    humidity: float
    pressure: float
    
    solar_irradiance: float = 0.0
    
    event_type: EnvironmentalEventType = EnvironmentalEventType.NORMAL
    event_severity: float = 0.0
    
    def get_temp_change_rate(self, hours: int = 1) -> float:
        if hours == 1:
            return self.temperature_1h_change
        elif hours == 3:
            return self.temperature_3h_change
        elif hours == 12:
            return self.temperature_12h_change
        elif hours == 24:
            return self.temperature_24h_change
        else:
            return self.temperature_1h_change * (hours / 1.0)
    
    def is_rapid_temp_change(self, threshold: float = 5.0) -> bool:
        return abs(self.temperature_1h_change) >= threshold
    
    def is_large_daily_range(self, threshold: float = 10.0) -> bool:
        return self.daily_temp_range >= threshold


@dataclass
class DeviceThermalInertiaConfig:
    device_type: str
    
    thermal_inertia_type: DeviceThermalInertiaType
    
    thermal_time_constant: float
    temperature_sensitivity: float
    
    warm_up_duration_minutes: float
    cool_down_duration_minutes: float
    
    base_power: float
    power_temp_coefficient: float
    
    min_response_delay_minutes: float
    max_response_delay_minutes: float


@dataclass
class PredictionInterval:
    lower_bound: float
    upper_bound: float
    expected_value: float
    
    confidence_level: float
    std_deviation: float
    
    dynamic_z_score: float
    
    adjusted_by_environment: bool
    environment_adjustment_factor: float
    
    adjusted_by_thermal_inertia: bool
    thermal_inertia_adjustment_factor: float
    
    valid_at: datetime = field(default_factory=datetime.now)
    
    def is_within_bounds(self, value: float) -> bool:
        return self.lower_bound <= value <= self.upper_bound
    
    def get_deviation_score(self, value: float) -> float:
        if self.std_deviation == 0:
            return 0.0
        
        centered = value - self.expected_value
        return abs(centered) / self.std_deviation
    
    def get_margin_ratio(self, value: float) -> float:
        if value > self.expected_value:
            if self.upper_bound == self.expected_value:
                return 1.0
            return (value - self.expected_value) / (self.upper_bound - self.expected_value)
        else:
            if self.lower_bound == self.expected_value:
                return 1.0
            return (self.expected_value - value) / (self.expected_value - self.lower_bound)


CHANGCHUN_DEVICE_THERMAL_INERTIA_CONFIGS = {
    "hvac": DeviceThermalInertiaConfig(
        device_type="hvac",
        thermal_inertia_type=DeviceThermalInertiaType.MEDIUM,
        thermal_time_constant=30.0,
        temperature_sensitivity=0.85,
        warm_up_duration_minutes=15.0,
        cool_down_duration_minutes=20.0,
        base_power=500.0,
        power_temp_coefficient=20.0,
        min_response_delay_minutes=2.0,
        max_response_delay_minutes=8.0,
    ),
    "pump": DeviceThermalInertiaConfig(
        device_type="pump",
        thermal_inertia_type=DeviceThermalInertiaType.LOW,
        thermal_time_constant=10.0,
        temperature_sensitivity=0.3,
        warm_up_duration_minutes=3.0,
        cool_down_duration_minutes=5.0,
        base_power=300.0,
        power_temp_coefficient=5.0,
        min_response_delay_minutes=0.5,
        max_response_delay_minutes=2.0,
    ),
    "compressor": DeviceThermalInertiaConfig(
        device_type="compressor",
        thermal_inertia_type=DeviceThermalInertiaType.HIGH,
        thermal_time_constant=60.0,
        temperature_sensitivity=0.95,
        warm_up_duration_minutes=30.0,
        cool_down_duration_minutes=45.0,
        base_power=800.0,
        power_temp_coefficient=30.0,
        min_response_delay_minutes=5.0,
        max_response_delay_minutes=15.0,
    ),
    "motor": DeviceThermalInertiaConfig(
        device_type="motor",
        thermal_inertia_type=DeviceThermalInertiaType.MEDIUM,
        thermal_time_constant=20.0,
        temperature_sensitivity=0.5,
        warm_up_duration_minutes=10.0,
        cool_down_duration_minutes=15.0,
        base_power=400.0,
        power_temp_coefficient=10.0,
        min_response_delay_minutes=1.0,
        max_response_delay_minutes=5.0,
    ),
    "fan": DeviceThermalInertiaConfig(
        device_type="fan",
        thermal_inertia_type=DeviceThermalInertiaType.LOW,
        thermal_time_constant=5.0,
        temperature_sensitivity=0.2,
        warm_up_duration_minutes=1.0,
        cool_down_duration_minutes=2.0,
        base_power=100.0,
        power_temp_coefficient=2.0,
        min_response_delay_minutes=0.2,
        max_response_delay_minutes=1.0,
    ),
    "lighting": DeviceThermalInertiaConfig(
        device_type="lighting",
        thermal_inertia_type=DeviceThermalInertiaType.LOW,
        thermal_time_constant=2.0,
        temperature_sensitivity=0.1,
        warm_up_duration_minutes=0.5,
        cool_down_duration_minutes=1.0,
        base_power=150.0,
        power_temp_coefficient=1.0,
        min_response_delay_minutes=0.1,
        max_response_delay_minutes=0.5,
    ),
}


class ChangchunEnvironmentalModel:
    CHANGCHUN_BASE_TEMP = 10.0
    SPRING_AVG_TEMP = 12.0
    SPRING_TEMP_VOLATILITY = 8.0
    
    RAPID_DROP_THRESHOLD = 5.0
    LARGE_RANGE_THRESHOLD = 10.0
    EXTREME_RANGE_THRESHOLD = 15.0
    
    STRONG_WIND_THRESHOLD = 10.0
    HIGH_HUMIDITY_THRESHOLD = 80.0
    
    LATE_SPRING_START_MONTH = 4
    LATE_SPRING_END_MONTH = 5
    
    @staticmethod
    def classify_environmental_event(
        covariates: EnvironmentalCovariates
    ) -> Tuple[EnvironmentalEventType, float]:
        
        current_month = covariates.timestamp.month
        is_late_spring = ChangchunEnvironmentalModel.LATE_SPRING_START_MONTH <= current_month <= ChangchunEnvironmentalModel.LATE_SPRING_END_MONTH
        
        severity = 0.0
        event_type = EnvironmentalEventType.NORMAL
        
        if is_late_spring and covariates.temperature_24h_change < -8.0:
            event_type = EnvironmentalEventType.LATE_SPRING_COLD
            severity = min(1.0, abs(covariates.temperature_24h_change) / 15.0)
            return event_type, severity
        
        if covariates.temperature_1h_change < -ChangchunEnvironmentalModel.RAPID_DROP_THRESHOLD:
            event_type = EnvironmentalEventType.RAPID_TEMPERATURE_DROP
            severity = min(1.0, abs(covariates.temperature_1h_change) / 10.0)
        elif covariates.temperature_1h_change > ChangchunEnvironmentalModel.RAPID_DROP_THRESHOLD:
            event_type = EnvironmentalEventType.RAPID_TEMPERATURE_RISE
            severity = min(1.0, abs(covariates.temperature_1h_change) / 10.0)
        
        if covariates.wind_speed >= ChangchunEnvironmentalModel.STRONG_WIND_THRESHOLD:
            wind_severity = min(1.0, covariates.wind_speed / 20.0)
            if wind_severity > severity:
                event_type = EnvironmentalEventType.STRONG_WIND
                severity = wind_severity
        
        if covariates.humidity >= ChangchunEnvironmentalModel.HIGH_HUMIDITY_THRESHOLD:
            humidity_severity = min(1.0, covariates.humidity / 90.0)
            if humidity_severity > severity:
                event_type = EnvironmentalEventType.HIGH_HUMIDITY
                severity = humidity_severity
        
        return event_type, severity
    
    @staticmethod
    def calculate_environment_adjustment_factor(
        covariates: EnvironmentalCovariates,
        device_type: str
    ) -> float:
        
        base_factor = 1.0
        
        temp_change_factor = 1.0
        if abs(covariates.temperature_1h_change) >= 3.0:
            temp_change_factor = 1.0 + (abs(covariates.temperature_1h_change) / 10.0) * 0.5
        
        daily_range_factor = 1.0
        if covariates.daily_temp_range >= ChangchunEnvironmentalModel.LARGE_RANGE_THRESHOLD:
            daily_range_factor = 1.0 + (covariates.daily_temp_range / 20.0) * 0.4
        
        wind_factor = 1.0
        if covariates.wind_speed >= 6.0:
            wind_factor = 1.0 + (covariates.wind_speed / 15.0) * 0.3
        
        humidity_factor = 1.0
        if covariates.humidity >= 70.0:
            humidity_factor = 1.0 + (covariates.humidity / 100.0) * 0.2
        
        event_factor = 1.0
        if covariates.event_type != EnvironmentalEventType.NORMAL:
            if covariates.event_type == EnvironmentalEventType.LATE_SPRING_COLD:
                event_factor = 1.5 + covariates.event_severity * 0.5
            elif covariates.event_type == EnvironmentalEventType.RAPID_TEMPERATURE_DROP:
                event_factor = 1.3 + covariates.event_severity * 0.4
            elif covariates.event_type == EnvironmentalEventType.RAPID_TEMPERATURE_RISE:
                event_factor = 1.2 + covariates.event_severity * 0.3
            elif covariates.event_type == EnvironmentalEventType.STRONG_WIND:
                event_factor = 1.25 + covariates.event_severity * 0.25
        
        device_type_factor = 1.0
        if device_type in ["hvac", "compressor"]:
            device_type_factor = 1.2
        elif device_type in ["pump", "fan"]:
            device_type_factor = 1.1
        
        combined_factor = (
            base_factor *
            temp_change_factor *
            daily_range_factor *
            wind_factor *
            humidity_factor *
            event_factor *
            device_type_factor
        )
        
        return min(3.0, combined_factor)
    
    @staticmethod
    def calculate_dynamic_z_score(
        covariates: EnvironmentalCovariates,
        base_z_score: float = 3.0,
        max_z_score: float = 7.0
    ) -> float:
        
        if covariates.event_type == EnvironmentalEventType.LATE_SPRING_COLD:
            adjustment = 2.0 * covariates.event_severity
        elif covariates.event_type == EnvironmentalEventType.RAPID_TEMPERATURE_DROP:
            adjustment = 1.5 * covariates.event_severity
        elif covariates.event_type == EnvironmentalEventType.RAPID_TEMPERATURE_RISE:
            adjustment = 1.0 * covariates.event_severity
        elif covariates.event_type == EnvironmentalEventType.STRONG_WIND:
            adjustment = 1.0 * covariates.event_severity
        else:
            adjustment = 0.0
        
        if covariates.daily_temp_range >= ChangchunEnvironmentalModel.LARGE_RANGE_THRESHOLD:
            adjustment += 0.5
        
        if abs(covariates.temperature_1h_change) >= 3.0:
            adjustment += 0.3
        
        dynamic_z = base_z_score + adjustment
        
        return min(max_z_score, dynamic_z)
    
    @staticmethod
    def calculate_response_delay_window(
        covariates: EnvironmentalCovariates,
        device_config: DeviceThermalInertiaConfig
    ) -> Tuple[float, float]:
        
        base_min = device_config.min_response_delay_minutes
        base_max = device_config.max_response_delay_minutes
        
        temp_change_factor = 1.0
        if abs(covariates.temperature_1h_change) >= 5.0:
            temp_change_factor = 1.5
        
        event_factor = 1.0
        if covariates.event_type != EnvironmentalEventType.NORMAL:
            event_factor = 1.0 + covariates.event_severity
        
        inertia_factor = 1.0
        if device_config.thermal_inertia_type == DeviceThermalInertiaType.HIGH:
            inertia_factor = 1.5
        elif device_config.thermal_inertia_type == DeviceThermalInertiaType.MEDIUM:
            inertia_factor = 1.2
        
        adjustment_factor = temp_change_factor * event_factor * inertia_factor
        
        adjusted_min = base_min * adjustment_factor
        adjusted_max = base_max * adjustment_factor
        
        return float(adjusted_min), float(adjusted_max)


class DynamicThresholdEngine:
    def __init__(self,
                 base_confidence: float = 0.95,
                 base_z_score: float = 3.0):
        
        self.base_confidence = base_confidence
        self.base_z_score = base_z_score
        
        self.environmental_model = ChangchunEnvironmentalModel()
        
        self.thermal_inertia_configs = CHANGCHUN_DEVICE_THERMAL_INERTIA_CONFIGS.copy()
        
        self.prediction_interval_history: Dict[str, List[PredictionInterval]] = {}
    
    def get_device_thermal_config(self, device_type: str) -> DeviceThermalInertiaConfig:
        normalized_type = device_type.lower()
        
        if normalized_type in self.thermal_inertia_configs:
            return self.thermal_inertia_configs[normalized_type]
        
        for key, config in self.thermal_inertia_configs.items():
            if key in normalized_type or normalized_type in key:
                return config
        
        return DeviceThermalInertiaConfig(
            device_type=device_type,
            thermal_inertia_type=DeviceThermalInertiaType.MEDIUM,
            thermal_time_constant=20.0,
            temperature_sensitivity=0.5,
            warm_up_duration_minutes=10.0,
            cool_down_duration_minutes=15.0,
            base_power=300.0,
            power_temp_coefficient=10.0,
            min_response_delay_minutes=1.0,
            max_response_delay_minutes=5.0,
        )
    
    def prepare_environmental_covariates(
        self,
        current_temp: float,
        timestamp: Optional[datetime] = None,
        temp_1h: float = 0.0,
        temp_3h: float = 0.0,
        temp_12h: float = 0.0,
        temp_24h: float = 0.0,
        daily_max: Optional[float] = None,
        daily_min: Optional[float] = None,
        wind_speed: float = 0.0,
        wind_gust: float = 0.0,
        humidity: float = 50.0,
        pressure: float = 1013.25,
        solar_irradiance: float = 0.0,
    ) -> EnvironmentalCovariates:
        
        if timestamp is None:
            timestamp = datetime.now()
        
        if daily_max is None:
            daily_max = current_temp + 5.0
        if daily_min is None:
            daily_min = current_temp - 5.0
        
        daily_range = daily_max - daily_min
        
        covariates = EnvironmentalCovariates(
            timestamp=timestamp,
            current_temperature=current_temp,
            temperature_1h_change=temp_1h,
            temperature_3h_change=temp_3h,
            temperature_12h_change=temp_12h,
            temperature_24h_change=temp_24h,
            daily_temp_range=daily_range,
            daily_max_temp=daily_max,
            daily_min_temp=daily_min,
            wind_speed=wind_speed,
            wind_gust=wind_gust,
            wind_direction=0.0,
            humidity=humidity,
            pressure=pressure,
            solar_irradiance=solar_irradiance,
        )
        
        event_type, event_severity = self.environmental_model.classify_environmental_event(covariates)
        covariates.event_type = event_type
        covariates.event_severity = event_severity
        
        return covariates
    
    def calculate_prediction_interval(
        self,
        historical_power: List[float],
        device_type: str,
        covariates: EnvironmentalCovariates,
    ) -> PredictionInterval:
        
        if len(historical_power) < 5:
            if historical_power:
                expected = np.mean(historical_power)
                std = max(1.0, expected * 0.1)
            else:
                config = self.get_device_thermal_config(device_type)
                expected = config.base_power
                std = max(1.0, expected * 0.1)
            
            return PredictionInterval(
                lower_bound=expected - self.base_z_score * std,
                upper_bound=expected + self.base_z_score * std,
                expected_value=expected,
                confidence_level=self.base_confidence,
                std_deviation=std,
                dynamic_z_score=self.base_z_score,
                adjusted_by_environment=False,
                environment_adjustment_factor=1.0,
                adjusted_by_thermal_inertia=False,
                thermal_inertia_adjustment_factor=1.0,
            )
        
        historical = np.array(historical_power)
        expected = float(np.mean(historical))
        std = float(np.std(historical))
        
        if std == 0:
            std = max(1.0, expected * 0.1)
        
        dynamic_z = self.environmental_model.calculate_dynamic_z_score(
            covariates, self.base_z_score
        )
        
        env_factor = self.environmental_model.calculate_environment_adjustment_factor(
            covariates, device_type
        )
        
        device_config = self.get_device_thermal_config(device_type)
        
        if device_config.thermal_inertia_type == DeviceThermalInertiaType.HIGH:
            thermal_factor = 1.3
        elif device_config.thermal_inertia_type == DeviceThermalInertiaType.MEDIUM:
            thermal_factor = 1.15
        else:
            thermal_factor = 1.0
        
        temp_sensitivity = device_config.temperature_sensitivity
        temp_change = covariates.temperature_1h_change
        if abs(temp_change) > 2.0:
            temp_adjustment = 1.0 + (abs(temp_change) / 10.0) * temp_sensitivity * 0.5
        else:
            temp_adjustment = 1.0
        
        total_adjustment = env_factor * thermal_factor * temp_adjustment
        
        adjusted_std = std * total_adjustment
        
        lower_bound = expected - dynamic_z * adjusted_std
        upper_bound = expected + dynamic_z * adjusted_std
        
        return PredictionInterval(
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            expected_value=expected,
            confidence_level=self.base_confidence,
            std_deviation=adjusted_std,
            dynamic_z_score=dynamic_z,
            adjusted_by_environment=True,
            environment_adjustment_factor=env_factor,
            adjusted_by_thermal_inertia=True,
            thermal_inertia_adjustment_factor=thermal_factor,
            valid_at=covariates.timestamp,
        )
    
    def validate_power_anomaly(
        self,
        current_power: float,
        historical_power: List[float],
        device_type: str,
        covariates: EnvironmentalCovariates,
    ) -> Tuple[bool, float, PredictionInterval]:
        
        pi = self.calculate_prediction_interval(
            historical_power, device_type, covariates
        )
        
        is_anomaly = not pi.is_within_bounds(current_power)
        
        if is_anomaly:
            deviation_score = pi.get_deviation_score(current_power)
            
            dynamic_z = pi.dynamic_z_score
            if deviation_score > dynamic_z + 2.0:
                confidence = 0.95
            elif deviation_score > dynamic_z + 1.0:
                confidence = 0.85
            elif deviation_score > dynamic_z:
                confidence = 0.7
            else:
                confidence = 0.5
        else:
            confidence = 0.0
        
        return is_anomaly, confidence, pi
    
    def get_dynamic_response_window(
        self,
        device_type: str,
        covariates: EnvironmentalCovariates,
    ) -> Tuple[float, float]:
        
        device_config = self.get_device_thermal_config(device_type)
        
        min_delay, max_delay = self.environmental_model.calculate_response_delay_window(
            covariates, device_config
        )
        
        return min_delay, max_delay
    
    def analyze_validation_context(
        self,
        current_power: float,
        historical_power: List[float],
        device_type: str,
        covariates: EnvironmentalCovariates,
    ) -> Dict[str, Any]:
        
        is_anomaly, confidence, pi = self.validate_power_anomaly(
            current_power, historical_power, device_type, covariates
        )
        
        min_delay, max_delay = self.get_dynamic_response_window(device_type, covariates)
        
        return {
            "is_anomaly": is_anomaly,
            "anomaly_confidence": confidence,
            "prediction_interval": {
                "lower_bound": pi.lower_bound,
                "upper_bound": pi.upper_bound,
                "expected_value": pi.expected_value,
                "std_deviation": pi.std_deviation,
                "dynamic_z_score": pi.dynamic_z_score,
            },
            "environmental_context": {
                "current_temperature": covariates.current_temperature,
                "temp_1h_change": covariates.temperature_1h_change,
                "daily_temp_range": covariates.daily_temp_range,
                "wind_speed": covariates.wind_speed,
                "humidity": covariates.humidity,
                "event_type": covariates.event_type.value,
                "event_severity": covariates.event_severity,
            },
            "adjustment_factors": {
                "environment": pi.environment_adjustment_factor,
                "thermal_inertia": pi.thermal_inertia_adjustment_factor,
            },
            "response_window": {
                "min_delay_minutes": min_delay,
                "max_delay_minutes": max_delay,
            },
            "deviation": {
                "z_score": pi.get_deviation_score(current_power),
                "margin_ratio": pi.get_margin_ratio(current_power),
            },
        }
    
    def should_suppress_false_positive(
        self,
        current_power: float,
        historical_power: List[float],
        device_type: str,
        covariates: EnvironmentalCovariates,
    ) -> Tuple[bool, float, str]:
        
        if covariates.event_type == EnvironmentalEventType.NORMAL:
            return False, 0.0, "normal_environment"
        
        is_anomaly, confidence, pi = self.validate_power_anomaly(
            current_power, historical_power, device_type, covariates
        )
        
        if not is_anomaly:
            return False, 0.0, "within_prediction_interval"
        
        env_factor = pi.environment_adjustment_factor
        
        if covariates.event_type == EnvironmentalEventType.LATE_SPRING_COLD:
            if env_factor > 1.5:
                suppression_probability = min(0.95, 0.6 + covariates.event_severity * 0.3)
                return True, suppression_probability, "late_spring_cold_event"
        
        if covariates.event_type == EnvironmentalEventType.RAPID_TEMPERATURE_DROP:
            if env_factor > 1.3:
                suppression_probability = min(0.85, 0.5 + covariates.event_severity * 0.3)
                return True, suppression_probability, "rapid_temperature_drop"
        
        if covariates.event_type == EnvironmentalEventType.STRONG_WIND:
            if env_factor > 1.2:
                suppression_probability = min(0.75, 0.4 + covariates.event_severity * 0.25)
                return True, suppression_probability, "strong_wind_event"
        
        if covariates.daily_temp_range >= ChangchunEnvironmentalModel.EXTREME_RANGE_THRESHOLD:
            suppression_probability = 0.65
            return True, suppression_probability, "extreme_daily_temp_range"
        
        return False, 0.0, "no_suppression_applicable"


def print_dynamic_threshold_demo():
    print("\n" + "=" * 75)
    print("基于环境协变量的动态阈值引擎演示")
    print("Environmental Covariate Based Dynamic Threshold Engine")
    print("=" * 75)
    
    print("\n[1] 初始化动态阈值引擎...")
    engine = DynamicThresholdEngine(base_confidence=0.95, base_z_score=3.0)
    
    print(f"  基础置信度: {engine.base_confidence}")
    print(f"  基础Z-score阈值: {engine.base_z_score}")
    print(f"  支持设备类型: {list(engine.thermal_inertia_configs.keys())}")
    
    print("\n[2] 测试场景1: 长春4月倒春寒 - 气温骤降12°C...")
    print("  日期: 4月28日 (倒春寒季节)")
    
    covariates_cold = engine.prepare_environmental_covariates(
        current_temp=8.0,
        temp_1h=-3.0,
        temp_3h=-7.0,
        temp_12h=-10.0,
        temp_24h=-12.0,
        daily_max=20.0,
        daily_min=5.0,
        wind_speed=8.0,
        humidity=75.0,
        timestamp=datetime(2026, 4, 28, 10, 30),
    )
    
    print(f"\n  环境协变量:")
    print(f"    当前气温: {covariates_cold.current_temperature}°C")
    print(f"    1小时变化: {covariates_cold.temperature_1h_change:+.1f}°C")
    print(f"    24小时变化: {covariates_cold.temperature_24h_change:+.1f}°C")
    print(f"    日温差: {covariates_cold.daily_temp_range:.1f}°C")
    print(f"    风速: {covariates_cold.wind_speed:.1f} m/s")
    print(f"    湿度: {covariates_cold.humidity:.0f}%")
    print(f"    事件类型: {covariates_cold.event_type.value}")
    print(f"    事件严重程度: {covariates_cold.event_severity:.0%}")
    
    print("\n[3] 测试HVAC设备在倒春寒场景下的动态阈值...")
    
    historical_hvac = list(np.random.normal(500.0, 30.0, 20))
    current_hvac_power = 700.0
    
    print(f"  历史功率均值: {np.mean(historical_hvac):.1f} kW")
    print(f"  历史功率标准差: {np.std(historical_hvac):.1f} kW")
    print(f"  当前功率: {current_hvac_power} kW")
    
    analysis = engine.analyze_validation_context(
        current_power=current_hvac_power,
        historical_power=historical_hvac,
        device_type="hvac",
        covariates=covariates_cold,
    )
    
    print(f"\n  动态阈值分析结果:")
    print(f"    预期功率: {analysis['prediction_interval']['expected_value']:.1f} kW")
    print(f"    预测区间下限: {analysis['prediction_interval']['lower_bound']:.1f} kW")
    print(f"    预测区间上限: {analysis['prediction_interval']['upper_bound']:.1f} kW")
    print(f"    调整后标准差: {analysis['prediction_interval']['std_deviation']:.1f} kW")
    print(f"    动态Z-score阈值: {analysis['prediction_interval']['dynamic_z_score']:.1f}")
    
    print(f"\n  调整因子:")
    print(f"    环境因子: {analysis['adjustment_factors']['environment']:.2f}x")
    print(f"    热惯性因子: {analysis['adjustment_factors']['thermal_inertia']:.2f}x")
    
    print(f"\n  偏差分析:")
    print(f"    Z-score偏差: {analysis['deviation']['z_score']:.2f}")
    print(f"    是否异常: {'是' if analysis['is_anomaly'] else '否'}")
    print(f"    异常置信度: {analysis['anomaly_confidence']:.0%}")
    
    print("\n[4] 测试误报抑制判断...")
    should_suppress, suppression_prob, reason = engine.should_suppress_false_positive(
        current_power=current_hvac_power,
        historical_power=historical_hvac,
        device_type="hvac",
        covariates=covariates_cold,
    )
    
    print(f"  是否抑制误报: {'是' if should_suppress else '否'}")
    print(f"  抑制概率: {suppression_prob:.0%}")
    print(f"  抑制原因: {reason}")
    
    print("\n[5] 对比场景: 正常环境下的相同功率...")
    
    covariates_normal = engine.prepare_environmental_covariates(
        current_temp=15.0,
        temp_1h=0.5,
        temp_3h=1.0,
        temp_12h=2.0,
        temp_24h=3.0,
        daily_max=18.0,
        daily_min=10.0,
        wind_speed=3.0,
        humidity=50.0,
        timestamp=datetime(2026, 4, 28, 14, 0),
    )
    
    print(f"  事件类型: {covariates_normal.event_type.value}")
    
    analysis_normal = engine.analyze_validation_context(
        current_power=current_hvac_power,
        historical_power=historical_hvac,
        device_type="hvac",
        covariates=covariates_normal,
    )
    
    print(f"\n  正常环境下的分析:")
    print(f"    预测区间上限: {analysis_normal['prediction_interval']['upper_bound']:.1f} kW")
    print(f"    动态Z-score阈值: {analysis_normal['prediction_interval']['dynamic_z_score']:.1f}")
    print(f"    环境因子: {analysis_normal['adjustment_factors']['environment']:.2f}x")
    print(f"    是否异常: {'是' if analysis_normal['is_anomaly'] else '否'}")
    
    print("\n[6] 对比不同设备类型的热惯性响应...")
    
    device_types = ["hvac", "pump", "compressor", "motor", "fan", "lighting"]
    
    print(f"\n  {'设备类型':<15} {'热惯性类型':<10} {'最小延迟':<12} {'最大延迟':<12}")
    print("-" * 55)
    
    for dt in device_types:
        min_delay, max_delay = engine.get_dynamic_response_window(dt, covariates_cold)
        config = engine.get_device_thermal_config(dt)
        print(f"  {dt:<15} {config.thermal_inertia_type.value:<10} "
              f"{min_delay:.1f}分钟{'':<6} {max_delay:.1f}分钟")
    
    print("\n[7] 测试静态阈值vs动态阈值的对比...")
    
    static_z = 3.0
    static_std = np.std(historical_hvac)
    static_mean = np.mean(historical_hvac)
    static_upper = static_mean + static_z * static_std
    
    dynamic_z = analysis['prediction_interval']['dynamic_z_score']
    dynamic_upper = analysis['prediction_interval']['upper_bound']
    
    print(f"\n  静态阈值 (固定Z=3.0):")
    print(f"    上限: {static_upper:.1f} kW")
    print(f"    当前功率: {current_hvac_power} kW")
    print(f"    静态判断: {'异常' if current_hvac_power > static_upper else '正常'}")
    
    print(f"\n  动态阈值 (环境感知):")
    print(f"    上限: {dynamic_upper:.1f} kW")
    print(f"    Z-score阈值: {dynamic_z:.1f}")
    print(f"    动态判断: {'异常' if analysis['is_anomaly'] else '正常'}")
    
    print(f"\n  阈值放宽程度:")
    print(f"    上限放宽: {(dynamic_upper - static_upper):.1f} kW ({(dynamic_upper/static_upper - 1)*100:.0f}%)")
    print(f"    Z-score放宽: {(dynamic_z - static_z):.1f} ({(dynamic_z/static_z - 1)*100:.0f}%)")
    
    print("\n" + "=" * 75)
    print("关键特性:")
    print("=" * 75)
    print("  1. ✓ 环境协变量感知: 气温变化率、日温差、风力、湿度")
    print("  2. ✓ 动态Z-score阈值: 倒春寒时从3.0提升至5.0+")
    print("  3. ✓ 预期能耗带计算: 基于历史数据+环境因子动态调整")
    print("  4. ✓ 设备热惯性模型: 不同设备类型的热时间常数、响应延迟")
    print("  5. ✓ 误报抑制机制: 区分环境压力波动vs真正设备故障")
    print("  6. ✓ 长春本地化: 4-5月倒春寒特殊处理")
    
    print("\n" + "=" * 75)
    print("核心优势:")
    print("=" * 75)
    print("  - 不再使用固定的z_score=3.0或相关系数阈值")
    print("  - 当长春气温骤降(24h降温>8°C)时，自动放宽功率波动容忍度")
    print("  - 根据设备热惯性模型，动态调整响应延迟窗口")
    print("  - 将外部环境因子内化为验证参数")
    print("  - 能区分'由环境压力引起的正常波动'与'真正的设备故障'")
    print("  - 保持边缘计算轻量化，大幅提升复杂气候下的验证鲁棒性")
    
    print("\n" + "=" * 75)
    print("✅ 基于环境协变量的动态阈值引擎演示完成")
    print("=" * 75)


if __name__ == "__main__":
    print_dynamic_threshold_demo()
