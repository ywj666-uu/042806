import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
from pathlib import Path

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


@dataclass
class ChangchunClimateProfile:
    name: str = "Changchun"
    
    avg_monthly_temp: Dict[int, float] = field(default_factory=lambda: {
        1: -15.0,
        2: -10.0,
        3: 0.0,
        4: 10.0,
        5: 18.0,
        6: 22.0,
        7: 24.0,
        8: 22.0,
        9: 15.0,
        10: 5.0,
        11: -5.0,
        12: -12.0,
    })
    
    daily_temp_range: float = 10.0
    extreme_temp_events: List[Dict[str, Any]] = field(default_factory=lambda: [
        {"type": "cold_wave", "months": [2, 3, 11], "probability": 0.15, "temp_drop": 10.0},
        {"type": "heat_wave", "months": [7, 8], "probability": 0.1, "temp_rise": 8.0},
        {"type": "late_spring_cold", "months": [4, 5], "probability": 0.2, "temp_drop": 12.0},
    ])
    
    seasonal_hvac_load: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "heating": {"months": [1, 2, 3, 11, 12], "base_load": 0.8},
        "cooling": {"months": [6, 7, 8], "base_load": 0.6},
        "transition": {"months": [4, 5, 9, 10], "base_load": 0.3},
    })


class WeatherDataFetcher:
    CHANGCHUN_LAT = 43.88
    CHANGCHUN_LON = 125.35
    
    def __init__(self, use_api: bool = False, api_key: Optional[str] = None):
        self.use_api = use_api and HAS_REQUESTS and api_key is not None
        self.api_key = api_key
    
    def fetch_realtime_weather(self) -> Dict[str, Any]:
        if self.use_api:
            return self._fetch_from_api()
        else:
            return self._generate_simulated_weather()
    
    def _fetch_from_api(self) -> Dict[str, Any]:
        if not HAS_REQUESTS:
            return self._generate_simulated_weather()
        
        try:
            url = f"https://api.openweathermap.org/data/2.5/weather"
            params = {
                "lat": self.CHANGCHUN_LAT,
                "lon": self.CHANGCHUN_LON,
                "appid": self.api_key,
                "units": "metric"
            }
            
            response = requests.get(url, params=params, timeout=10)
            data = response.json()
            
            return {
                "temperature": data["main"]["temp"],
                "feels_like": data["main"]["feels_like"],
                "humidity": data["main"]["humidity"],
                "pressure": data["main"]["pressure"],
                "wind_speed": data["wind"]["speed"],
                "description": data["weather"][0]["description"],
                "timestamp": datetime.now().isoformat(),
                "source": "real_api"
            }
        except Exception as e:
            print(f"API fetch failed: {e}, using simulated data")
            return self._generate_simulated_weather()
    
    def _generate_simulated_weather(self) -> Dict[str, Any]:
        now = datetime.now()
        month = now.month
        
        profile = ChangchunClimateProfile()
        base_temp = profile.avg_monthly_temp.get(month, 10.0)
        
        hour = now.hour
        daily_variation = np.sin((hour - 6) * np.pi / 12) * (profile.daily_temp_range / 2)
        
        temp = base_temp + daily_variation + np.random.normal(0, 2.0)
        
        humidity = np.random.uniform(30, 70)
        if month in [7, 8]:
            humidity = np.random.uniform(60, 85)
        
        return {
            "temperature": round(temp, 1),
            "feels_like": round(temp - np.random.uniform(0, 3), 1),
            "humidity": int(humidity),
            "pressure": int(np.random.uniform(1000, 1020)),
            "wind_speed": round(np.random.uniform(1, 10), 1),
            "description": self._get_weather_description(month, temp),
            "timestamp": now.isoformat(),
            "source": "simulated"
        }
    
    def _get_weather_description(self, month: int, temp: float) -> str:
        if month in [11, 12, 1, 2, 3] and temp < 0:
            return np.random.choice(["clear sky", "few clouds", "snow"])
        elif month in [7, 8]:
            return np.random.choice(["clear sky", "few clouds", "rain"])
        else:
            return np.random.choice(["clear sky", "few clouds", "scattered clouds"])


class HVACLoadCalculator:
    COMFORT_TEMP = 22.0
    HEATING_TEMP_THRESHOLD = 18.0
    COOLING_TEMP_THRESHOLD = 26.0
    
    def __init__(self, 
                 heating_efficiency: float = 0.85,
                 cooling_efficiency: float = 0.75,
                 building_insulation: float = 0.8):
        self.heating_efficiency = heating_efficiency
        self.cooling_efficiency = cooling_efficiency
        self.building_insulation = building_insulation
    
    def calculate_load_factor(self, 
                               outdoor_temp: float,
                               humidity: float = 50.0,
                               wind_speed: float = 5.0,
                               building_size: float = 1000.0) -> Dict[str, Any]:
        temp_diff = self.COMFORT_TEMP - outdoor_temp
        
        if temp_diff > 0:
            mode = "heating"
            base_load = min(temp_diff / 15.0, 1.0)
        elif temp_diff < -4:
            mode = "cooling"
            base_load = min(abs(temp_diff) / 10.0, 1.0)
        else:
            mode = "idle"
            base_load = 0.05
        
        wind_factor = 1.0 + (wind_speed / 20.0) * (1 - self.building_insulation)
        
        if mode == "cooling":
            humidity_factor = 1.0 + (humidity - 50) / 100.0
        else:
            humidity_factor = 1.0
        
        load_factor = base_load * wind_factor * humidity_factor
        load_factor = min(max(load_factor, 0.0), 1.0)
        
        power_ratio = load_factor
        if mode == "heating":
            power_ratio /= self.heating_efficiency
        elif mode == "cooling":
            power_ratio /= self.cooling_efficiency
        
        return {
            "mode": mode,
            "outdoor_temp": outdoor_temp,
            "temp_difference": temp_diff,
            "load_factor": round(load_factor, 4),
            "power_ratio": round(power_ratio, 4),
            "wind_factor": round(wind_factor, 4),
            "humidity_factor": round(humidity_factor, 4),
            "is_extreme": self._is_extreme_weather(outdoor_temp, mode),
        }
    
    def _is_extreme_weather(self, temp: float, mode: str) -> bool:
        if mode == "heating" and temp < -20:
            return True
        if mode == "cooling" and temp > 32:
            return True
        return False
    
    def calculate_temperature_stress(self, 
                                      temp_history: List[float],
                                      window_hours: int = 24) -> Dict[str, Any]:
        if len(temp_history) < 2:
            return {
                "temp_change_rate": 0.0,
                "max_temp": 0.0,
                "min_temp": 0.0,
                "temp_range": 0.0,
                "is_stressful": False,
            }
        
        recent_temps = temp_history[-min(len(temp_history), window_hours):]
        
        temp_change_rate = abs(recent_temps[-1] - recent_temps[0]) / max(len(recent_temps) / 24, 1)
        
        max_temp = max(recent_temps)
        min_temp = min(recent_temps)
        temp_range = max_temp - min_temp
        
        is_stressful = temp_change_rate > 5.0 or temp_range > 15.0
        
        return {
            "temp_change_rate": round(temp_change_rate, 2),
            "max_temp": round(max_temp, 1),
            "min_temp": round(min_temp, 1),
            "temp_range": round(temp_range, 1),
            "is_stressful": is_stressful,
            "stress_level": "high" if is_stressful else "normal",
        }


class ChangchunWeatherSimulator:
    def __init__(self, 
                 start_date: Optional[datetime] = None,
                 use_real_api: bool = False,
                 api_key: Optional[str] = None):
        self.climate_profile = ChangchunClimateProfile()
        self.weather_fetcher = WeatherDataFetcher(use_api=use_real_api, api_key=api_key)
        self.hvac_calculator = HVACLoadCalculator()
        
        if start_date is None:
            self.start_date = datetime.now() - timedelta(days=7)
        else:
            self.start_date = start_date
        
        self.weather_history: List[Dict[str, Any]] = []
        self.load_history: List[Dict[str, Any]] = []
    
    def generate_hourly_weather(self, 
                                  n_days: int = 7,
                                  include_extremes: bool = True) -> pd.DataFrame:
        current_date = self.start_date
        weather_records = []
        
        extreme_events = []
        if include_extremes:
            extreme_events = self._generate_extreme_events(n_days, current_date)
        
        for day in range(n_days):
            for hour in range(24):
                timestamp = current_date + timedelta(hours=day * 24 + hour)
                month = timestamp.month
                
                base_temp = self.climate_profile.avg_monthly_temp.get(month, 10.0)
                
                daily_variation = np.sin((hour - 6) * np.pi / 12) * (self.climate_profile.daily_temp_range / 2)
                
                temp = base_temp + daily_variation + np.random.normal(0, 1.5)
                
                event_modifier = 0.0
                event_type = None
                for event in extreme_events:
                    if (event["start_hour"] <= (day * 24 + hour) < 
                        event["start_hour"] + event["duration_hours"]):
                        event_modifier = event["temp_modifier"]
                        event_type = event["type"]
                        break
                
                temp += event_modifier
                
                humidity = np.random.uniform(30, 70)
                if month in [7, 8]:
                    humidity = np.random.uniform(60, 85)
                
                wind_speed = np.random.uniform(2, 12)
                
                weather_record = {
                    "timestamp": timestamp,
                    "hour": hour,
                    "month": month,
                    "day_of_week": timestamp.weekday(),
                    "temperature": round(temp, 1),
                    "humidity": int(humidity),
                    "wind_speed": round(wind_speed, 1),
                    "is_extreme_event": event_type is not None,
                    "extreme_type": event_type,
                    "event_modifier": event_modifier if event_type else 0.0,
                }
                
                weather_records.append(weather_record)
        
        df = pd.DataFrame(weather_records)
        self.weather_history = weather_records
        
        return df
    
    def _generate_extreme_events(self, 
                                   n_days: int,
                                   start_date: datetime) -> List[Dict[str, Any]]:
        events = []
        total_hours = n_days * 24
        
        for event_template in self.climate_profile.extreme_temp_events:
            event_type = event_template["type"]
            months = event_template["months"]
            probability = event_template["probability"]
            temp_change = event_template["temp_drop"] if "temp_drop" in event_template else event_template.get("temp_rise", 8.0)
            
            for day in range(n_days):
                date = start_date + timedelta(days=day)
                month = date.month
                
                if month in months and np.random.random() < probability:
                    start_hour = day * 24 + np.random.randint(0, 12)
                    duration_hours = np.random.randint(6, 24)
                    
                    modifier = -temp_change if "drop" in event_type else temp_change
                    
                    events.append({
                        "type": event_type,
                        "start_hour": start_hour,
                        "duration_hours": duration_hours,
                        "temp_modifier": modifier,
                    })
        
        return events
    
    def calculate_hvac_loads(self, 
                               weather_df: pd.DataFrame,
                               hvac_base_power: float = 500.0) -> pd.DataFrame:
        load_records = []
        
        for _, row in weather_df.iterrows():
            load_info = self.hvac_calculator.calculate_load_factor(
                outdoor_temp=row["temperature"],
                humidity=row["humidity"],
                wind_speed=row["wind_speed"],
            )
            
            power = hvac_base_power * load_info["power_ratio"]
            
            load_record = {
                **row.to_dict(),
                **load_info,
                "hvac_base_power": hvac_base_power,
                "calculated_power": round(power, 2),
                "is_weather_driven_anomaly": load_info.get("is_extreme", False) or row.get("is_extreme_event", False),
            }
            
            load_records.append(load_record)
        
        df = pd.DataFrame(load_records)
        self.load_history = load_records
        
        return df
    
    def generate_weather_coupled_power(self,
                                         n_days: int = 7,
                                         hvac_devices: Optional[List[Dict[str, Any]]] = None,
                                         include_non_hvac: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if hvac_devices is None:
            hvac_devices = [
                {"device_id": "HVAC_001", "base_power": 500.0, "location": "floor_1"},
                {"device_id": "HVAC_002", "base_power": 450.0, "location": "floor_2"},
            ]
        
        weather_df = self.generate_hourly_weather(n_days=n_days)
        
        all_power_records = []
        anomaly_labels = []
        
        for hvac_device in hvac_devices:
            device_id = hvac_device["device_id"]
            base_power = hvac_device["base_power"]
            
            load_df = self.calculate_hvac_loads(weather_df, hvac_base_power=base_power)
            
            for _, row in load_df.iterrows():
                timestamp = row["timestamp"]
                power = row["calculated_power"]
                
                noise = np.random.normal(0, base_power * 0.03)
                final_power = max(power + noise, base_power * 0.05)
                
                is_anomaly = False
                anomaly_type = None
                anomaly_details = {}
                
                if row["is_extreme_event"]:
                    is_anomaly = True
                    anomaly_type = "weather_extreme"
                    anomaly_details = {
                        "extreme_type": row["extreme_type"],
                        "outdoor_temp": row["temperature"],
                        "hvac_mode": row["mode"],
                        "is_weather_driven": True,
                        "should_not_flag_as_fault": True,
                    }
                elif row.get("temp_change_rate", 0) > 5.0:
                    is_anomaly = True
                    anomaly_type = "rapid_temp_change"
                    anomaly_details = {
                        "temp_change_rate": row.get("temp_change_rate"),
                        "is_weather_driven": True,
                        "should_not_flag_as_fault": True,
                    }
                
                power_record = {
                    "timestamp": timestamp,
                    "device_id": device_id,
                    "power": round(final_power, 2),
                    "base_power": base_power,
                    "outdoor_temp": row["temperature"],
                    "hvac_mode": row["mode"],
                    "load_factor": row["load_factor"],
                    "is_anomaly": is_anomaly,
                    "anomaly_type": anomaly_type,
                    "is_weather_driven": anomaly_details.get("is_weather_driven", False),
                    "should_not_flag_as_fault": anomaly_details.get("should_not_flag_as_fault", False),
                }
                
                all_power_records.append(power_record)
                
                if is_anomaly:
                    anomaly_labels.append({
                        "device_id": device_id,
                        "timestamp": timestamp.isoformat(),
                        "anomaly_type": anomaly_type,
                        "details": anomaly_details,
                    })
        
        if include_non_hvac:
            non_hvac_devices = [
                {"device_id": "LIGHTING_001", "base_power": 150.0},
                {"device_id": "MOTOR_001", "base_power": 800.0},
                {"device_id": "PUMP_001", "base_power": 300.0},
            ]
            
            for device in non_hvac_devices:
                device_id = device["device_id"]
                base_power = device["base_power"]
                
                for _, row in weather_df.iterrows():
                    timestamp = row["timestamp"]
                    hour = row["hour"]
                    day_of_week = row["day_of_week"]
                    
                    work_hour_factor = 1.0
                    if 8 <= hour < 18:
                        work_hour_factor = 1.2
                    elif hour < 6 or hour >= 22:
                        work_hour_factor = 0.3
                    
                    if day_of_week >= 5:
                        work_hour_factor *= 0.6
                    
                    noise = np.random.normal(0, base_power * 0.05)
                    power = base_power * work_hour_factor + noise
                    power = max(power, base_power * 0.1)
                    
                    power_record = {
                        "timestamp": timestamp,
                        "device_id": device_id,
                        "power": round(power, 2),
                        "base_power": base_power,
                        "outdoor_temp": row["temperature"],
                        "hvac_mode": "N/A",
                        "load_factor": 0.0,
                        "is_anomaly": False,
                        "anomaly_type": None,
                        "is_weather_driven": False,
                        "should_not_flag_as_fault": False,
                    }
                    
                    all_power_records.append(power_record)
        
        power_df = pd.DataFrame(all_power_records)
        anomaly_df = pd.DataFrame(anomaly_labels) if anomaly_labels else pd.DataFrame()
        
        return power_df, anomaly_df
    
    def get_weather_context_for_detection(self, 
                                            timestamp: datetime,
                                            device_id: str) -> Dict[str, Any]:
        weather_info = {
            "is_weather_driven": False,
            "hvac_mode": "unknown",
            "outdoor_temp": None,
            "recommendation": "normal",
            "context_details": {},
        }
        
        for record in self.weather_history:
            if record["timestamp"].date() == timestamp.date():
                time_diff = abs((record["timestamp"] - timestamp).total_seconds() / 3600)
                if time_diff < 2:
                    weather_info["outdoor_temp"] = record["temperature"]
                    weather_info["is_weather_driven"] = record.get("is_extreme_event", False)
                    
                    if weather_info["is_weather_driven"]:
                        weather_info["recommendation"] = "suppress_alert"
                        weather_info["context_details"]["extreme_type"] = record.get("extreme_type")
                        weather_info["context_details"]["is_weather_related"] = True
                    
                    break
        
        return weather_info


def print_changchun_climate_info():
    profile = ChangchunClimateProfile()
    
    print("=" * 60)
    print("长春气候特征与HVAC负荷配置")
    print("=" * 60)
    
    print("\n【月平均气温】")
    months = ["一月", "二月", "三月", "四月", "五月", "六月", 
              "七月", "八月", "九月", "十月", "十一月", "十二月"]
    for i, month_name in enumerate(months, 1):
        temp = profile.avg_monthly_temp.get(i, 0)
        print(f"  {month_name}: {temp:>6.1f}°C")
    
    print("\n【极端天气事件】")
    for event in profile.extreme_temp_events:
        event_type = event["type"]
        if event_type == "cold_wave":
            desc = "寒潮"
        elif event_type == "heat_wave":
            desc = "热浪"
        elif event_type == "late_spring_cold":
            desc = "倒春寒"
        else:
            desc = event_type
        
        months_str = ",".join([str(m) + "月" for m in event["months"]])
        temp_change = event.get("temp_drop", event.get("temp_rise", 8.0))
        print(f"  {desc}: 发生月份{months_str}, 概率{event['probability']*100:.0f}%, 温度变化{temp_change:.1f}°C")
    
    print("\n【HVAC季节负荷配置】")
    for season, info in profile.seasonal_hvac_load.items():
        season_name = {"heating": "供暖季", "cooling": "制冷季", "transition": "过渡季"}.get(season, season)
        months_str = ",".join([str(m) + "月" for m in info["months"]])
        print(f"  {season_name}: {months_str}, 基础负荷系数{info['base_load']}")
    
    print("\n【气象耦合说明】")
    print("  - 倒春寒(4-5月): 气温骤降10-15°C，HVAC负荷突增")
    print("  - 寒潮(2-3月, 11月): 气温骤降，供暖负荷峰值")
    print("  - 热浪(7-8月): 高温持续，制冷负荷过载")
    print("  - 这些均为气象驱动的正常负荷波动，不应作为故障异常报警")
    print("=" * 60)


if __name__ == "__main__":
    print_changchun_climate_info()
    
    print("\n\n生成模拟示例数据...")
    simulator = ChangchunWeatherSimulator()
    
    power_df, anomaly_df = simulator.generate_weather_coupled_power(n_days=7)
    
    print(f"\n生成数据统计:")
    print(f"  总记录数: {len(power_df)}")
    print(f"  设备数量: {power_df['device_id'].nunique()}")
    print(f"  气象驱动异常数: {power_df['is_anomaly'].sum()}")
    
    if not anomaly_df.empty:
        print(f"\n气象驱动异常详情:")
        print(anomaly_df.groupby("anomaly_type").size())
