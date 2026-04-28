import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta, time
from pathlib import Path
import json

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


@dataclass
class WorkShift:
    name: str
    start_hour: int
    end_hour: int
    load_factor: float = 1.0
    is_active: bool = True
    description: str = ""


@dataclass
class ProductionLine:
    line_id: str
    name: str
    base_power: float
    devices: List[str] = field(default_factory=list)
    shift_pattern: str = "three_shift"
    operation_days: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    peak_hours: List[int] = field(default_factory=lambda: [9, 10, 11, 14, 15, 16])
    startup_duration_minutes: int = 30
    shutdown_duration_minutes: int = 20


STANDARD_SHIFTS = {
    "day": WorkShift(
        name="白班",
        start_hour=8,
        end_hour=17,
        load_factor=1.0,
        description="标准白班 8:00-17:00"
    ),
    "night": WorkShift(
        name="夜班",
        start_hour=20,
        end_hour=5,
        load_factor=0.7,
        description="夜班 20:00-5:00（次日）"
    ),
    "morning": WorkShift(
        name="早班",
        start_hour=6,
        end_hour=14,
        load_factor=0.9,
        description="早班 6:00-14:00"
    ),
    "afternoon": WorkShift(
        name="中班",
        start_hour=14,
        end_hour=22,
        load_factor=0.95,
        description="中班 14:00-22:00"
    ),
}

THREE_SHIFT_SYSTEM = {
    "shift_a": WorkShift(
        name="甲班",
        start_hour=0,
        end_hour=8,
        load_factor=0.7,
        description="夜班 0:00-8:00"
    ),
    "shift_b": WorkShift(
        name="乙班",
        start_hour=8,
        end_hour=16,
        load_factor=1.0,
        description="白班 8:00-16:00"
    ),
    "shift_c": WorkShift(
        name="丙班",
        start_hour=16,
        end_hour=24,
        load_factor=0.85,
        description="晚班 16:00-24:00"
    ),
}


class ScheduleExcelParser:
    REQUIRED_COLUMNS = ["日期", "班次", "生产线", "设备", "状态"]
    
    def __init__(self):
        pass
    
    def parse_file(self, file_path: str) -> pd.DataFrame:
        if not HAS_OPENPYXL:
            raise ImportError("openpyxl is required for Excel parsing. "
                            "Install with: pip install openpyxl")
        
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif file_ext == '.csv':
            df = pd.read_csv(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        return self._validate_and_clean(df)
    
    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.REQUIRED_COLUMNS:
            if col not in df.columns:
                print(f"Warning: Column '{col}' not found in schedule file")
        
        if "日期" in df.columns:
            df["日期"] = pd.to_datetime(df["日期"], errors="coerce")
        
        if "状态" in df.columns:
            df["状态"] = df["状态"].str.strip().str.lower()
        
        return df
    
    def extract_schedule_dict(self, df: pd.DataFrame) -> Dict[str, Any]:
        schedule = {
            "by_date": {},
            "by_line": {},
            "shifts": [],
        }
        
        if df.empty:
            return schedule
        
        if "日期" in df.columns:
            for date, group in df.groupby(df["日期"].dt.date):
                schedule["by_date"][str(date)] = group.to_dict("records")
        
        if "生产线" in df.columns:
            for line, group in df.groupby("生产线"):
                schedule["by_line"][line] = group.to_dict("records")
        
        if "班次" in df.columns:
            schedule["shifts"] = df["班次"].unique().tolist()
        
        return schedule


class TidalEffectSimulator:
    def __init__(self, 
                 startup_ramp: str = "linear",
                 shutdown_ramp: str = "exponential",
                 peak_boost: float = 0.3):
        self.startup_ramp = startup_ramp
        self.shutdown_ramp = shutdown_ramp
        self.peak_boost = peak_boost
    
    def calculate_ramp_factor(self, 
                                current_minute: int,
                                total_duration: int,
                                ramp_type: str) -> float:
        progress = current_minute / total_duration if total_duration > 0 else 1.0
        progress = min(max(progress, 0.0), 1.0)
        
        if ramp_type == "linear":
            return progress
        elif ramp_type == "exponential":
            return 1.0 - np.exp(-3 * progress)
        elif ramp_type == "sigmoid":
            return 1.0 / (1.0 + np.exp(-10 * (progress - 0.5)))
        else:
            return progress
    
    def generate_tidal_pattern(self,
                                 n_minutes: int,
                                 shift_start_minute: int,
                                 shift_end_minute: int,
                                 startup_duration: int = 30,
                                 shutdown_duration: int = 20,
                                 peak_hours_minutes: Optional[List[int]] = None) -> np.ndarray:
        pattern = np.zeros(n_minutes, dtype=float)
        
        day_minutes = 24 * 60
        
        for minute in range(n_minutes):
            day_minute = minute % day_minutes
            
            is_in_shift = self._is_in_shift(day_minute, shift_start_minute, shift_end_minute)
            
            if not is_in_shift:
                pattern[minute] = 0.1
                continue
            
            shift_relative_minute = self._get_shift_relative_minute(
                day_minute, shift_start_minute, shift_end_minute
            )
            shift_duration = self._get_shift_duration(shift_start_minute, shift_end_minute)
            
            factor = 1.0
            
            if shift_relative_minute < startup_duration:
                ramp_progress = shift_relative_minute / startup_duration
                factor = self.calculate_ramp_factor(
                    shift_relative_minute, startup_duration, self.startup_ramp
                )
                factor = 0.1 + 0.9 * factor
            
            elif shift_relative_minute >= shift_duration - shutdown_duration:
                remaining = shift_duration - shift_relative_minute
                factor = self.calculate_ramp_factor(
                    remaining, shutdown_duration, self.shutdown_ramp
                )
                factor = 0.1 + 0.9 * factor
            
            else:
                hour = (day_minute // 60)
                if peak_hours_minutes and hour in peak_hours_minutes:
                    factor = 1.0 + self.peak_boost
                else:
                    factor = 1.0
            
            pattern[minute] = factor
        
        return pattern
    
    def _is_in_shift(self, day_minute: int, start_minute: int, end_minute: int) -> bool:
        if start_minute < end_minute:
            return start_minute <= day_minute < end_minute
        else:
            return day_minute >= start_minute or day_minute < end_minute
    
    def _get_shift_relative_minute(self, day_minute: int, 
                                     start_minute: int, end_minute: int) -> int:
        if start_minute < end_minute:
            return day_minute - start_minute
        else:
            if day_minute >= start_minute:
                return day_minute - start_minute
            else:
                return (24 * 60 - start_minute) + day_minute
    
    def _get_shift_duration(self, start_minute: int, end_minute: int) -> int:
        if start_minute < end_minute:
            return end_minute - start_minute
        else:
            return (24 * 60 - start_minute) + end_minute


class ProductionScheduler:
    CHANGCHUN_AUTO_INDUSTRY_LINES = [
        {
            "line_id": "AUTO_ASSEMBLY_1",
            "name": "总装一号线",
            "base_power": 2500.0,
            "devices": ["ROBOT_001", "ROBOT_002", "CONVEYOR_001", "TESTER_001"],
            "shift_pattern": "three_shift",
        },
        {
            "line_id": "AUTO_WELD_1",
            "name": "焊接一号线",
            "base_power": 3500.0,
            "devices": ["WELD_ROBOT_001", "WELD_ROBOT_002", "FIXTURE_001"],
            "shift_pattern": "three_shift",
        },
        {
            "line_id": "PAINT_1",
            "name": "涂装一号线",
            "base_power": 4000.0,
            "devices": ["PAINT_ROBOT_001", "OVEN_001", "PRETREAT_001"],
            "shift_pattern": "two_shift",
        },
        {
            "line_id": "PRESS_1",
            "name": "冲压一号线",
            "base_power": 5000.0,
            "devices": ["PRESS_001", "PRESS_002", "FEEDER_001"],
            "shift_pattern": "day_shift",
        },
    ]
    
    def __init__(self, 
                 start_date: Optional[datetime] = None,
                 interval_minutes: int = 5):
        self.start_date = start_date or datetime.now() - timedelta(days=7)
        self.interval_minutes = interval_minutes
        
        self.tidal_simulator = TidalEffectSimulator()
        self.excel_parser = ScheduleExcelParser()
        
        self.production_lines: Dict[str, ProductionLine] = {}
        self.custom_schedule: Optional[pd.DataFrame] = None
        
        self._init_default_lines()
    
    def _init_default_lines(self):
        for line_config in self.CHANGCHUN_AUTO_INDUSTRY_LINES:
            line = ProductionLine(
                line_id=line_config["line_id"],
                name=line_config["name"],
                base_power=line_config["base_power"],
                devices=line_config["devices"],
                shift_pattern=line_config["shift_pattern"],
            )
            self.production_lines[line.line_id] = line
    
    def load_schedule_from_excel(self, file_path: str):
        self.custom_schedule = self.excel_parser.parse_file(file_path)
        print(f"Loaded schedule from {file_path}")
        return self.custom_schedule
    
    def get_shift_for_hour(self, 
                            hour: int,
                            shift_pattern: str = "three_shift") -> Tuple[Optional[WorkShift], float]:
        if shift_pattern == "three_shift":
            shifts = THREE_SHIFT_SYSTEM
        elif shift_pattern == "two_shift":
            shifts = {
                "shift_b": THREE_SHIFT_SYSTEM["shift_b"],
                "shift_c": THREE_SHIFT_SYSTEM["shift_c"],
            }
        elif shift_pattern == "day_shift":
            shifts = {
                "day": STANDARD_SHIFTS["day"],
            }
        else:
            shifts = THREE_SHIFT_SYSTEM
        
        for shift_id, shift in shifts.items():
            start_hour = shift.start_hour
            end_hour = shift.end_hour
            
            if start_hour < end_hour:
                if start_hour <= hour < end_hour:
                    return shift, shift.load_factor
            else:
                if hour >= start_hour or hour < end_hour:
                    return shift, shift.load_factor
        
        return None, 0.1
    
    def generate_schedule_based_power(self,
                                        n_days: int = 7,
                                        use_custom_schedule: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        total_minutes = n_days * 24 * 60
        n_intervals = total_minutes // self.interval_minutes
        
        all_power_records = []
        schedule_labels = []
        
        current_date = self.start_date
        
        for interval in range(n_intervals):
            total_minute = interval * self.interval_minutes
            day = total_minute // (24 * 60)
            day_minute = total_minute % (24 * 60)
            hour = day_minute // 60
            minute = day_minute % 60
            
            timestamp = current_date + timedelta(days=day, hours=hour, minutes=minute)
            
            day_of_week = timestamp.weekday()
            
            for line_id, line in self.production_lines.items():
                is_operation_day = day_of_week in line.operation_days
                
                if not is_operation_day:
                    standby_power = line.base_power * 0.05
                    
                    all_power_records.append({
                        "timestamp": timestamp,
                        "line_id": line_id,
                        "line_name": line.name,
                        "device_id": "LINE_TOTAL",
                        "power": standby_power,
                        "base_power": line.base_power,
                        "is_operating": False,
                        "shift": "STANDBY",
                        "load_factor": 0.05,
                        "day_of_week": day_of_week,
                        "is_weekend": day_of_week >= 5,
                        "is_anomaly": False,
                        "is_tidal_effect": False,
                    })
                    continue
                
                shift, base_load = self.get_shift_for_hour(hour, line.shift_pattern)
                
                if shift is None:
                    standby_power = line.base_power * 0.1
                    all_power_records.append({
                        "timestamp": timestamp,
                        "line_id": line_id,
                        "line_name": line.name,
                        "device_id": "LINE_TOTAL",
                        "power": standby_power,
                        "base_power": line.base_power,
                        "is_operating": False,
                        "shift": "OFF_SHIFT",
                        "load_factor": 0.1,
                        "day_of_week": day_of_week,
                        "is_weekend": day_of_week >= 5,
                        "is_anomaly": False,
                        "is_tidal_effect": False,
                    })
                    continue
                
                is_peak_hour = hour in line.peak_hours
                
                tidal_factor = 1.0
                is_tidal_transition = False
                
                shift_start_minute = shift.start_hour * 60
                shift_end_minute = shift.end_hour * 60
                if shift_end_minute == 0:
                    shift_end_minute = 24 * 60
                
                minutes_in_shift = self.tidal_simulator._get_shift_relative_minute(
                    day_minute, shift_start_minute, shift_end_minute
                )
                shift_duration = self.tidal_simulator._get_shift_duration(
                    shift_start_minute, shift_end_minute
                )
                
                if minutes_in_shift < line.startup_duration_minutes:
                    tidal_factor = 0.1 + 0.9 * (minutes_in_shift / line.startup_duration_minutes)
                    is_tidal_transition = True
                elif minutes_in_shift >= shift_duration - line.shutdown_duration_minutes:
                    remaining = shift_duration - minutes_in_shift
                    tidal_factor = 0.1 + 0.9 * (remaining / line.shutdown_duration_minutes)
                    is_tidal_transition = True
                
                peak_factor = 1.3 if is_peak_hour else 1.0
                
                total_load_factor = base_load * tidal_factor * peak_factor
                
                noise = np.random.normal(0, line.base_power * 0.02)
                calculated_power = line.base_power * total_load_factor + noise
                calculated_power = max(calculated_power, line.base_power * 0.05)
                
                is_anomaly = False
                anomaly_type = None
                
                if is_tidal_transition:
                    pass
                
                all_power_records.append({
                    "timestamp": timestamp,
                    "line_id": line_id,
                    "line_name": line.name,
                    "device_id": "LINE_TOTAL",
                    "power": round(calculated_power, 2),
                    "base_power": line.base_power,
                    "is_operating": True,
                    "shift": shift.name,
                    "shift_start_hour": shift.start_hour,
                    "shift_end_hour": shift.end_hour,
                    "load_factor": round(total_load_factor, 4),
                    "tidal_factor": round(tidal_factor, 4),
                    "is_peak_hour": is_peak_hour,
                    "is_tidal_transition": is_tidal_transition,
                    "day_of_week": day_of_week,
                    "is_weekend": day_of_week >= 5,
                    "is_anomaly": is_anomaly,
                    "anomaly_type": anomaly_type,
                    "is_tidal_effect": is_tidal_transition,
                    "should_ignore_in_detection": is_tidal_transition,
                })
                
                if is_tidal_transition:
                    schedule_labels.append({
                        "timestamp": timestamp.isoformat(),
                        "line_id": line_id,
                        "event_type": "tidal_transition",
                        "details": {
                            "shift": shift.name,
                            "phase": "startup" if minutes_in_shift < line.startup_duration_minutes else "shutdown",
                            "tidal_factor": tidal_factor,
                        },
                        "is_normal_operation": True,
                    })
        
        power_df = pd.DataFrame(all_power_records)
        label_df = pd.DataFrame(schedule_labels) if schedule_labels else pd.DataFrame()
        
        return power_df, label_df
    
    def get_baseline_for_detection(self,
                                     timestamp: datetime,
                                     line_id: str) -> Dict[str, Any]:
        baseline_info = {
            "expected_power": None,
            "is_operating_hours": True,
            "is_tidal_transition": False,
            "is_weekend": False,
            "shift": "unknown",
            "recommendation": "normal",
            "context_details": {},
        }
        
        day_of_week = timestamp.weekday()
        hour = timestamp.hour
        
        if day_of_week >= 5:
            baseline_info["is_weekend"] = True
            baseline_info["recommendation"] = "lower_expectation"
        
        if line_id in self.production_lines:
            line = self.production_lines[line_id]
            
            if day_of_week not in line.operation_days:
                baseline_info["is_operating_hours"] = False
                baseline_info["recommendation"] = "standby_mode"
                baseline_info["context_details"]["expected_power"] = line.base_power * 0.05
            
            shift, load_factor = self.get_shift_for_hour(hour, line.shift_pattern)
            
            if shift:
                baseline_info["shift"] = shift.name
                baseline_info["context_details"]["base_load_factor"] = load_factor
                
                minute = timestamp.minute
                hour_minute = hour * 60 + minute
                
                shift_start_minute = shift.start_hour * 60
                shift_end_minute = shift.end_hour * 60
                if shift_end_minute == 0:
                    shift_end_minute = 24 * 60
                
                minutes_in_shift = self.tidal_simulator._get_shift_relative_minute(
                    hour_minute, shift_start_minute, shift_end_minute
                )
                shift_duration = self.tidal_simulator._get_shift_duration(
                    shift_start_minute, shift_end_minute
                )
                
                if minutes_in_shift < line.startup_duration_minutes:
                    baseline_info["is_tidal_transition"] = True
                    baseline_info["context_details"]["transition_phase"] = "startup"
                    baseline_info["recommendation"] = "ramp_up_phase"
                elif minutes_in_shift >= shift_duration - line.shutdown_duration_minutes:
                    baseline_info["is_tidal_transition"] = True
                    baseline_info["context_details"]["transition_phase"] = "shutdown"
                    baseline_info["recommendation"] = "ramp_down_phase"
                
                if baseline_info["is_tidal_transition"]:
                    baseline_info["should_not_flag_as_anomaly"] = True
        
        return baseline_info


def print_schedule_demo():
    print("=" * 60)
    print("工业产线排班引擎 - 长春汽车制造业场景")
    print("=" * 60)
    
    print("\n【典型三班倒工作制】")
    for shift_id, shift in THREE_SHIFT_SYSTEM.items():
        print(f"  {shift.name}: {shift.start_hour:02d}:00 - {shift.end_hour:02d}:00, 负荷系数={shift.load_factor}")
    
    print("\n【长春一汽典型生产线配置】")
    for line_config in ProductionScheduler.CHANGCHUN_AUTO_INDUSTRY_LINES:
        print(f"  {line_config['name']} ({line_config['line_id']}):")
        print(f"    基础功率: {line_config['base_power']:.0f} kW")
        print(f"    设备组成: {', '.join(line_config['devices'])}")
        print(f"    排班模式: {line_config['shift_pattern']}")
    
    print("\n【潮汐效应模拟】")
    print("  - 设备启动: 0-30分钟 功率线性爬升 (0.1 → 1.0)")
    print("  - 峰值时段: 9-11, 14-16 功率提升 30%")
    print("  - 设备停机: 停机前20分钟 功率指数下降")
    print("  - 周末/非工作时段: 待机功率 5-10%")
    
    print("\n【排班表导入格式 (Excel/CSV)】")
    print("  必需列: 日期, 班次, 生产线, 设备, 状态")
    print("  可选列: 计划产量, 实际产量, 负责人, 备注")
    
    print("=" * 60)


if __name__ == "__main__":
    print_schedule_demo()
    
    print("\n\n生成示例排班数据...")
    scheduler = ProductionScheduler()
    
    power_df, label_df = scheduler.generate_schedule_based_power(n_days=7)
    
    print(f"\n生成数据统计:")
    print(f"  总记录数: {len(power_df)}")
    print(f"  生产线数量: {power_df['line_id'].nunique()}")
    
    if not power_df.empty:
        print(f"\n各生产线统计:")
        for line_id, group in power_df.groupby("line_id"):
            operating = group[group["is_operating"]]
            tidal = group[group["is_tidal_transition"]]
            print(f"  {line_id}:")
            print(f"    总记录: {len(group)}, 运行中: {len(operating)}, 潮汐过渡: {len(tidal)}")
