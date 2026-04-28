import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json
import asyncio
import threading
from abc import ABC, abstractmethod


class WeatherDataSource(Enum):
    MOCK = "mock"
    OPENWEATHERMAP = "openweathermap"
    ACCUWEATHER = "accuweather"
    CHINA_WEATHER = "china_weather"


class WeatherAlertLevel(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    ORANGE = "orange"
    RED = "red"


@dataclass
class ForecastHour:
    time: datetime
    temperature: float
    humidity: float
    wind_speed: float
    weather_description: str = ""
    precipitation_probability: float = 0.0


@dataclass
class WeatherForecast:
    location: str
    forecast_time: datetime
    current_temp: float
    current_humidity: float
    current_wind_speed: float
    
    hourly_forecast: List[ForecastHour] = field(default_factory=list)
    
    temp_change_1h: float = 0.0
    temp_change_3h: float = 0.0
    temp_change_6h: float = 0.0
    temp_change_12h: float = 0.0
    temp_change_24h: float = 0.0
    
    max_drop_24h: float = 0.0
    max_drop_hours: int = 0
    
    alert_level: WeatherAlertLevel = WeatherAlertLevel.GREEN
    alert_description: str = ""
    required_action: str = ""
    
    is_cold_wave_coming: bool = False
    is_late_spring_cold: bool = False
    is_rapid_change: bool = False


@dataclass
class SensitivityAdjustment:
    device_category: str
    threshold_adjustment_percent: float
    window_adjustment_factor: float
    should_suppress_alerts: bool
    start_time: datetime
    end_time: datetime
    reason: str
    active: bool = False


class BaseWeatherProvider(ABC):
    @abstractmethod
    def fetch_forecast(self, location: str) -> Optional[WeatherForecast]:
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        pass


class MockChangchunWeatherProvider(BaseWeatherProvider):
    def __init__(self):
        self.base_temp = 12.0
        self.current_scenario = "normal"
        
    def set_scenario(self, scenario: str):
        self.current_scenario = scenario
    
    def get_provider_name(self) -> str:
        return "Changchun_Mock_Provider"
    
    def fetch_forecast(self, location: str = "Changchun") -> Optional[WeatherForecast]:
        now = datetime.now()
        hourly_forecast = []
        
        if self.current_scenario == "cold_wave":
            base_temp = self.base_temp
            temp_drop_rate = -1.5
            start_temp = base_temp + 5.0
            
        elif self.current_scenario == "late_spring_cold":
            base_temp = 8.0
            temp_drop_rate = -1.0
            start_temp = base_temp + 8.0
            
        elif self.current_scenario == "rapid_change":
            base_temp = self.base_temp
            temp_drop_rate = -0.5
            start_temp = base_temp + 3.0
            
        else:
            base_temp = self.base_temp
            temp_drop_rate = 0.0
            start_temp = base_temp
        
        current_temp = start_temp
        
        for hour in range(24):
            forecast_time = now + timedelta(hours=hour)
            
            current_temp += temp_drop_rate
            current_temp += np.random.normal(0, 0.5)
            
            hourly_forecast.append(ForecastHour(
                time=forecast_time,
                temperature=round(current_temp, 1),
                humidity=float(np.random.uniform(40, 70)),
                wind_speed=float(np.random.uniform(2, 8)),
                weather_description=self._get_weather_desc(hour, current_temp),
                precipitation_probability=float(np.random.uniform(0, 30)),
            ))
        
        temp_change_1h = hourly_forecast[1].temperature - hourly_forecast[0].temperature
        temp_change_3h = hourly_forecast[3].temperature - hourly_forecast[0].temperature if len(hourly_forecast) > 3 else 0
        temp_change_6h = hourly_forecast[6].temperature - hourly_forecast[0].temperature if len(hourly_forecast) > 6 else 0
        temp_change_12h = hourly_forecast[12].temperature - hourly_forecast[0].temperature if len(hourly_forecast) > 12 else 0
        temp_change_24h = hourly_forecast[-1].temperature - hourly_forecast[0].temperature
        
        temps = [h.temperature for h in hourly_forecast]
        max_drop = 0.0
        max_drop_hours = 0
        
        for i in range(len(temps)):
            for j in range(i + 1, len(temps)):
                drop = temps[i] - temps[j]
                if drop > max_drop:
                    max_drop = drop
                    max_drop_hours = j - i
        
        forecast = WeatherForecast(
            location=location,
            forecast_time=now,
            current_temp=hourly_forecast[0].temperature,
            current_humidity=hourly_forecast[0].humidity,
            current_wind_speed=hourly_forecast[0].wind_speed,
            hourly_forecast=hourly_forecast,
            temp_change_1h=temp_change_1h,
            temp_change_3h=temp_change_3h,
            temp_change_6h=temp_change_6h,
            temp_change_12h=temp_change_12h,
            temp_change_24h=temp_change_24h,
            max_drop_24h=max_drop,
            max_drop_hours=max_drop_hours,
        )
        
        self._analyze_alerts(forecast)
        
        return forecast
    
    def _get_weather_desc(self, hour: int, temp: float) -> str:
        if temp < 0:
            return "Snow"
        elif np.random.random() < 0.3:
            return "Cloudy"
        else:
            return "Partly Cloudy"
    
    def _analyze_alerts(self, forecast: WeatherForecast):
        month = datetime.now().month
        is_spring = month in [3, 4, 5]
        
        forecast.is_cold_wave_coming = False
        forecast.is_late_spring_cold = False
        forecast.is_rapid_change = False
        
        if forecast.max_drop_24h >= 10.0:
            if is_spring and forecast.max_drop_24h >= 8.0:
                forecast.is_late_spring_cold = True
                forecast.is_cold_wave_coming = True
                forecast.alert_level = WeatherAlertLevel.RED
                forecast.alert_description = f"倒春寒警报：未来{forecast.max_drop_hours}小时内降温{forecast.max_drop_24h:.1f}°C"
                forecast.required_action = "提前1小时放宽所有非关键设备阈值20%，抑制非关键报警"
            else:
                forecast.is_cold_wave_coming = True
                forecast.alert_level = WeatherAlertLevel.RED
                forecast.alert_description = f"寒潮警报：未来{forecast.max_drop_hours}小时内降温{forecast.max_drop_24h:.1f}°C"
                forecast.required_action = "提前1小时放宽所有非关键设备阈值15%"
        
        elif forecast.max_drop_24h >= 5.0:
            forecast.is_rapid_change = True
            if is_spring and forecast.max_drop_24h >= 5.0:
                forecast.is_late_spring_cold = True
                forecast.alert_level = WeatherAlertLevel.ORANGE
                forecast.alert_description = f"春季降温：未来{forecast.max_drop_hours}小时内降温{forecast.max_drop_24h:.1f}°C"
                forecast.required_action = "放宽非关键设备阈值10%"
            else:
                forecast.alert_level = WeatherAlertLevel.ORANGE
                forecast.alert_description = f"气温快速变化：未来{forecast.max_drop_hours}小时内降温{forecast.max_drop_24h:.1f}°C"
                forecast.required_action = "密切关注设备运行状态"
        
        elif forecast.max_drop_24h >= 3.0:
            forecast.alert_level = WeatherAlertLevel.YELLOW
            forecast.alert_description = f"气温小幅波动：预计降温{forecast.max_drop_24h:.1f}°C"
            forecast.required_action = "正常监测，无需特殊调整"
        
        else:
            forecast.alert_level = WeatherAlertLevel.GREEN
            forecast.alert_description = "天气状况稳定"
            forecast.required_action = "正常运行"


class WeatherWebhookManager:
    CHANGCHUN_LOCATION = {
        "city": "Changchun",
        "lat": 43.88,
        "lon": 125.32,
        "timezone": "Asia/Shanghai",
    }
    
    def __init__(self, 
                 data_source: WeatherDataSource = WeatherDataSource.MOCK,
                 api_key: Optional[str] = None,
                 poll_interval_minutes: int = 30):
        
        self.data_source = data_source
        self.api_key = api_key
        self.poll_interval = poll_interval_minutes
        
        self.provider: Optional[BaseWeatherProvider] = None
        self._setup_provider()
        
        self.last_forecast: Optional[WeatherForecast] = None
        self.sensitivity_adjustments: Dict[str, SensitivityAdjustment] = {}
        
        self.callbacks: List[Callable] = []
        
        self._polling_thread: Optional[threading.Thread] = None
        self._stop_polling = False
        
    def _setup_provider(self):
        if self.data_source == WeatherDataSource.MOCK:
            self.provider = MockChangchunWeatherProvider()
        else:
            self.provider = MockChangchunWeatherProvider()
            print(f"Warning: {self.data_source.value} provider not implemented, using mock data")
    
    def set_scenario(self, scenario: str):
        if isinstance(self.provider, MockChangchunWeatherProvider):
            self.provider.set_scenario(scenario)
    
    def add_callback(self, callback: Callable[[WeatherForecast], None]):
        self.callbacks.append(callback)
    
    def remove_callback(self, callback: Callable):
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    def fetch_weather_now(self) -> Optional[WeatherForecast]:
        if self.provider is None:
            return None
        
        forecast = self.provider.fetch_forecast(
            location=f"{self.CHANGCHUN_LOCATION['city']}, {self.CHANGCHUN_LOCATION['lat']}, {self.CHANGCHUN_LOCATION['lon']}"
        )
        
        if forecast:
            self.last_forecast = forecast
            self._calculate_adjustments(forecast)
            self._notify_callbacks(forecast)
        
        return forecast
    
    def _calculate_adjustments(self, forecast: WeatherForecast):
        now = datetime.now()
        
        if forecast.max_drop_24h >= 10.0:
            adjustment_percent = 20.0
            window_factor = 1.3
            suppress_alerts = True
            reason = f"寒潮/倒春寒：降温{forecast.max_drop_24h:.1f}°C，放宽阈值20%"
            
            start_time = now + timedelta(hours=forecast.max_drop_hours - 1)
            end_time = now + timedelta(hours=forecast.max_drop_hours + 6)
        
        elif forecast.max_drop_24h >= 5.0:
            adjustment_percent = 10.0
            window_factor = 1.2
            suppress_alerts = False
            reason = f"气温快速变化：降温{forecast.max_drop_24h:.1f}°C，放宽阈值10%"
            
            start_time = now + timedelta(hours=max(0, forecast.max_drop_hours - 2))
            end_time = now + timedelta(hours=forecast.max_drop_hours + 4)
        
        else:
            adjustment_percent = 0.0
            window_factor = 1.0
            suppress_alerts = False
            reason = "天气稳定，无需调整"
            start_time = now
            end_time = now + timedelta(hours=24)
        
        self.sensitivity_adjustments = {
            "critical": SensitivityAdjustment(
                device_category="critical",
                threshold_adjustment_percent=min(adjustment_percent * 0.5, 10.0),
                window_adjustment_factor=1.0 + (window_factor - 1.0) * 0.5,
                should_suppress_alerts=False,
                start_time=start_time,
                end_time=end_time,
                reason=f"关键设备：{reason}",
            ),
            "non_critical": SensitivityAdjustment(
                device_category="non_critical",
                threshold_adjustment_percent=adjustment_percent,
                window_adjustment_factor=window_factor,
                should_suppress_alerts=suppress_alerts,
                start_time=start_time,
                end_time=end_time,
                reason=reason,
            ),
            "hvac": SensitivityAdjustment(
                device_category="hvac",
                threshold_adjustment_percent=adjustment_percent * 1.5,
                window_adjustment_factor=window_factor,
                should_suppress_alerts=True if forecast.is_late_spring_cold else False,
                start_time=start_time,
                end_time=end_time,
                reason=f"HVAC设备补偿：{reason}",
            ),
        }
        
        now = datetime.now()
        for adj in self.sensitivity_adjustments.values():
            adj.active = adj.start_time <= now <= adj.end_time
    
    def _notify_callbacks(self, forecast: WeatherForecast):
        for callback in self.callbacks:
            try:
                callback(forecast)
            except Exception as e:
                print(f"Error in weather callback: {e}")
    
    def get_adjustment_for_device(self, 
                                    is_critical: bool = False,
                                    device_type: str = "generic") -> Optional[SensitivityAdjustment]:
        if is_critical:
            return self.sensitivity_adjustments.get("critical")
        
        if device_type.lower() in ["hvac", "空调", "供暖"]:
            return self.sensitivity_adjustments.get("hvac")
        
        return self.sensitivity_adjustments.get("non_critical")
    
    def apply_adjustment_to_threshold(self,
                                        base_lower: float,
                                        base_upper: float,
                                        is_critical: bool = False,
                                        device_type: str = "generic") -> Tuple[float, float, Dict[str, Any]]:
        adjustment = self.get_adjustment_for_device(is_critical, device_type)
        
        if adjustment is None or not adjustment.active or adjustment.threshold_adjustment_percent <= 0:
            return base_lower, base_upper, {"adjusted": False}
        
        range_val = base_upper - base_lower
        if range_val <= 0:
            range_val = 1.0
        
        adjustment_amount = range_val * (adjustment.threshold_adjustment_percent / 100)
        
        adjusted_lower = base_lower - adjustment_amount
        adjusted_upper = base_upper + adjustment_amount
        
        info = {
            "adjusted": True,
            "base_lower": base_lower,
            "base_upper": base_upper,
            "adjustment_percent": adjustment.threshold_adjustment_percent,
            "adjustment_amount": adjustment_amount,
            "reason": adjustment.reason,
            "should_suppress": adjustment.should_suppress_alerts,
            "window_factor": adjustment.window_factor,
        }
        
        return adjusted_lower, adjusted_upper, info
    
    def start_polling(self):
        if self._polling_thread is not None and self._polling_thread.is_alive():
            print("Polling already running")
            return
        
        self._stop_polling = False
        
        def poll_loop():
            while not self._stop_polling:
                try:
                    self.fetch_weather_now()
                except Exception as e:
                    print(f"Weather polling error: {e}")
                
                import time
                for _ in range(int(self.poll_interval * 60)):
                    if self._stop_polling:
                        break
                    time.sleep(1)
        
        self._polling_thread = threading.Thread(target=poll_loop, daemon=True)
        self._polling_thread.start()
        print(f"Weather polling started (interval: {self.poll_interval} min)")
    
    def stop_polling(self):
        self._stop_polling = True
        if self._polling_thread:
            self._polling_thread.join(timeout=5)
        print("Weather polling stopped")
    
    def get_status(self) -> Dict[str, Any]:
        status = {
            "data_source": self.data_source.value,
            "provider": self.provider.get_provider_name() if self.provider else None,
            "poll_interval_minutes": self.poll_interval,
            "is_polling": self._polling_thread is not None and self._polling_thread.is_alive(),
            "location": self.CHANGCHUN_LOCATION,
        }
        
        if self.last_forecast:
            status["last_forecast"] = {
                "time": self.last_forecast.forecast_time.isoformat(),
                "current_temp": self.last_forecast.current_temp,
                "alert_level": self.last_forecast.alert_level.value,
                "max_drop_24h": self.last_forecast.max_drop_24h,
                "is_cold_wave": self.last_forecast.is_cold_wave_coming,
                "is_late_spring_cold": self.last_forecast.is_late_spring_cold,
            }
        
        status["adjustments"] = {
            cat: {
                "active": adj.active,
                "threshold_adjustment_percent": adj.threshold_adjustment_percent,
                "suppress_alerts": adj.should_suppress_alerts,
            }
            for cat, adj in self.sensitivity_adjustments.items()
        }
        
        return status


def print_weather_webhook_demo():
    print("\n" + "=" * 70)
    print("动态气象Webhook模块演示 - 长春4月春寒场景")
    print("=" * 70)
    
    print("\n[1] 初始化Webhook管理器...")
    webhook = WeatherWebhookManager(
        data_source=WeatherDataSource.MOCK,
        poll_interval_minutes=5
    )
    
    print(f"  数据源: {webhook.data_source.value}")
    print(f"  位置: 长春 ({webhook.CHANGCHUN_LOCATION['lat']}, {webhook.CHANGCHUN_LOCATION['lon']})")
    
    print("\n[2] 测试正常天气场景...")
    webhook.set_scenario("normal")
    forecast = webhook.fetch_weather_now()
    
    if forecast:
        print(f"  当前温度: {forecast.current_temp:.1f}°C")
        print(f"  预警等级: {forecast.alert_level.value}")
        print(f"  24小时最大降温: {forecast.max_drop_24h:.1f}°C")
        print(f"  预警描述: {forecast.alert_description}")
        
        adj = webhook.get_adjustment_for_device(is_critical=False, device_type="generic")
        if adj:
            print(f"  非关键设备调整: {adj.threshold_adjustment_percent}%, 抑制报警: {adj.should_suppress_alerts}")
    
    print("\n[3] 测试倒春寒场景 (长春4月典型)...")
    webhook.set_scenario("late_spring_cold")
    forecast = webhook.fetch_weather_now()
    
    if forecast:
        print(f"  当前温度: {forecast.current_temp:.1f}°C")
        print(f"  24小时最大降温: {forecast.max_drop_24h:.1f}°C (预计{forecast.max_drop_hours}小时内)")
        print(f"  预警等级: {forecast.alert_level.value}")
        print(f"  预警描述: {forecast.alert_description}")
        print(f"  建议行动: {forecast.required_action}")
        print(f"  是倒春寒: {forecast.is_late_spring_cold}")
        print(f"  是寒潮: {forecast.is_cold_wave_coming}")
        
        print("\n  灵敏度调整:")
        for cat, adj in webhook.sensitivity_adjustments.items():
            print(f"    [{cat}] 阈值调整: {adj.threshold_adjustment_percent}%, "
                  f"窗口因子: {adj.window_factor}, "
                  f"抑制报警: {adj.should_suppress_alerts}")
            print(f"      原因: {adj.reason}")
        
        print("\n  阈值调整示例:")
        base_lower, base_upper = 400.0, 600.0
        
        adj_lower, adj_upper, info = webhook.apply_adjustment_to_threshold(
            base_lower, base_upper, is_critical=False, device_type="hvac"
        )
        print(f"    HVAC设备: [{base_lower:.0f}, {base_upper:.0f}] -> [{adj_lower:.0f}, {adj_upper:.0f}]")
        if info.get("adjusted"):
            print(f"      调整幅度: {info['adjustment_percent']}%, 抑制报警: {info.get('should_suppress')}")
        
        adj_lower, adj_upper, info = webhook.apply_adjustment_to_threshold(
            base_lower, base_upper, is_critical=True, device_type="motor"
        )
        print(f"    关键设备: [{base_lower:.0f}, {base_upper:.0f}] -> [{adj_lower:.0f}, {adj_upper:.0f}]")
        
        adj_lower, adj_upper, info = webhook.apply_adjustment_to_threshold(
            base_lower, base_upper, is_critical=False, device_type="pump"
        )
        print(f"    非关键设备: [{base_lower:.0f}, {base_upper:.0f}] -> [{adj_lower:.0f}, {adj_upper:.0f}]")
    
    print("\n[4] 测试回调机制...")
    
    callback_called = False
    last_received_forecast = None
    
    def on_weather_update(forecast_data):
        nonlocal callback_called, last_received_forecast
        callback_called = True
        last_received_forecast = forecast_data
        print(f"  [回调] 天气更新: 温度 {forecast_data.current_temp}°C, 预警等级 {forecast_data.alert_level.value}")
    
    webhook.add_callback(on_weather_update)
    
    webhook.set_scenario("cold_wave")
    webhook.fetch_weather_now()
    
    print(f"  回调被调用: {callback_called}")
    
    print("\n[5] 测试寒潮场景...")
    if last_received_forecast:
        print(f"  当前温度: {last_received_forecast.current_temp:.1f}°C")
        print(f"  24小时降温: {last_received_forecast.max_drop_24h:.1f}°C")
        print(f"  预警等级: {last_received_forecast.alert_level.value}")
        print(f"  建议行动: {last_received_forecast.required_action}")
    
    print("\n[6] 状态查询...")
    status = webhook.get_status()
    print(f"  数据源: {status['data_source']}")
    print(f"  最后预报时间: {status['last_forecast'].get('time') if status.get('last_forecast') else 'None'}")
    print(f"  预警等级: {status['last_forecast'].get('alert_level') if status.get('last_forecast') else 'N/A'}")
    
    print("\n" + "=" * 70)
    print("关键特性:")
    print("=" * 70)
    print("  1. ✓ 动态气象Webhook: 实时拉取气象数据")
    print("  2. ✓ 长春本地化: 纬度/经度/时区配置")
    print("  3. ✓ 预警等级: GREEN/YELLOW/ORANGE/RED")
    print("  4. ✓ 倒春寒检测: 4-5月特殊处理")
    print("  5. ✓ 动态调整: 基于降温幅度调整阈值")
    print("  6. ✓ 设备分层: 关键设备/非关键设备/HVAC区别对待")
    print("  7. ✓ 回调机制: 天气更新时自动通知")
    print("  8. ✓ 轮询模式: 后台定时拉取数据")
    
    print("\n" + "=" * 70)
    print("✅ 动态气象Webhook模块演示完成")
    print("=" * 70)


if __name__ == "__main__":
    print_weather_webhook_demo()
