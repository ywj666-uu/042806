import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json


class GridRegion(Enum):
    NORTHEAST = "northeast"
    NORTH = "north"
    EAST = "east"
    CENTRAL = "central"
    NORTHWEST = "northwest"
    SOUTH = "south"
    NATIONAL = "national"


GRID_EMISSION_FACTORS = {
    GridRegion.NORTHEAST: {
        "name": "东北电网",
        "region": "辽宁、吉林、黑龙江",
        "emission_factor_kg_co2_per_kwh": 0.785,
        "source": "中国区域电网平均二氧化碳排放因子（2022年）",
        "coal_ratio": 0.75,
        "renewable_ratio": 0.15,
        "nuclear_ratio": 0.02,
    },
    GridRegion.NATIONAL: {
        "name": "全国电网",
        "region": "全国平均",
        "emission_factor_kg_co2_per_kwh": 0.5839,
        "source": "中国区域电网平均二氧化碳排放因子（2022年）",
        "coal_ratio": 0.60,
        "renewable_ratio": 0.30,
        "nuclear_ratio": 0.05,
    },
}

JILIN_SPECIFIC_FACTORS = {
    "province": "吉林省",
    "grid_region": GridRegion.NORTHEAST,
    "emission_factor_kg_co2_per_kwh": 0.82,
    "source": "吉林省电网碳排放因子估算（2023年）",
    "note": "吉林省以火电为主，碳排放因子略高于东北电网平均",
    
    "yearly_variation": {
        1: 0.85,
        2: 0.84,
        3: 0.82,
        4: 0.80,
        5: 0.78,
        6: 0.79,
        7: 0.80,
        8: 0.81,
        9: 0.80,
        10: 0.82,
        11: 0.83,
        12: 0.84,
    },
    
    "equivalents": {
        "tree_seedlings": 21.77,
        "car_km": 2.35,
        "phone_charges": 127.5,
        "plastic_bottles": 50,
    }
}


@dataclass
class CarbonRecord:
    timestamp: datetime
    device_id: str
    power_kw: float
    duration_hours: float
    energy_kwh: float
    emission_factor: float
    co2_kg: float
    is_anomaly: bool = False
    baseline_co2_kg: float = 0.0
    excess_co2_kg: float = 0.0
    anomaly_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "device_id": self.device_id,
            "power_kw": round(self.power_kw, 4),
            "duration_hours": round(self.duration_hours, 4),
            "energy_kwh": round(self.energy_kwh, 4),
            "emission_factor": round(self.emission_factor, 4),
            "co2_kg": round(self.co2_kg, 4),
            "is_anomaly": self.is_anomaly,
            "baseline_co2_kg": round(self.baseline_co2_kg, 4),
            "excess_co2_kg": round(self.excess_co2_kg, 4),
            "anomaly_type": self.anomaly_type,
            "metadata": self.metadata,
        }


@dataclass
class GreenEfficiencyReport:
    report_id: str
    start_time: datetime
    end_time: datetime
    
    total_energy_kwh: float = 0.0
    total_co2_kg: float = 0.0
    
    baseline_energy_kwh: float = 0.0
    baseline_co2_kg: float = 0.0
    
    excess_energy_kwh: float = 0.0
    excess_co2_kg: float = 0.0
    
    anomaly_count: int = 0
    affected_devices: List[str] = field(default_factory=list)
    
    device_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)
    anomaly_breakdown: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    equivalents: Dict[str, float] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)


class CarbonEmissionCalculator:
    def __init__(self, 
                 region: GridRegion = GridRegion.NORTHEAST,
                 use_jilin_specific: bool = True):
        self.region = region
        self.use_jilin_specific = use_jilin_specific
        
        if use_jilin_specific:
            self.base_factor = JILIN_SPECIFIC_FACTORS["emission_factor_kg_co2_per_kwh"]
            self.yearly_variation = JILIN_SPECIFIC_FACTORS["yearly_variation"]
            self.equivalents = JILIN_SPECIFIC_FACTORS["equivalents"]
        else:
            region_data = GRID_EMISSION_FACTORS.get(region, GRID_EMISSION_FACTORS[GridRegion.NATIONAL])
            self.base_factor = region_data["emission_factor_kg_co2_per_kwh"]
            self.yearly_variation = {i: self.base_factor for i in range(1, 13)}
            self.equivalents = JILIN_SPECIFIC_FACTORS["equivalents"]
        
        self.records: List[CarbonRecord] = []
    
    def get_emission_factor(self, timestamp: datetime) -> float:
        month = timestamp.month
        monthly_factor = self.yearly_variation.get(month, self.base_factor)
        return monthly_factor
    
    def calculate_co2(self, 
                       power_kw: float,
                       duration_hours: float,
                       timestamp: Optional[datetime] = None) -> Tuple[float, float]:
        energy_kwh = power_kw * duration_hours
        
        if timestamp is None:
            timestamp = datetime.now()
        
        emission_factor = self.get_emission_factor(timestamp)
        co2_kg = energy_kwh * emission_factor
        
        return co2_kg, emission_factor
    
    def record_consumption(self,
                            device_id: str,
                            power_kw: float,
                            duration_hours: float,
                            timestamp: Optional[datetime] = None,
                            baseline_power_kw: Optional[float] = None,
                            is_anomaly: bool = False,
                            anomaly_type: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> CarbonRecord:
        if timestamp is None:
            timestamp = datetime.now()
        
        co2_kg, emission_factor = self.calculate_co2(power_kw, duration_hours, timestamp)
        
        baseline_co2_kg = 0.0
        excess_co2_kg = 0.0
        
        if baseline_power_kw is not None:
            baseline_co2_kg, _ = self.calculate_co2(baseline_power_kw, duration_hours, timestamp)
            excess_co2_kg = max(0, co2_kg - baseline_co2_kg)
        
        record = CarbonRecord(
            timestamp=timestamp,
            device_id=device_id,
            power_kw=power_kw,
            duration_hours=duration_hours,
            energy_kwh=power_kw * duration_hours,
            emission_factor=emission_factor,
            co2_kg=co2_kg,
            is_anomaly=is_anomaly,
            baseline_co2_kg=baseline_co2_kg,
            excess_co2_kg=excess_co2_kg,
            anomaly_type=anomaly_type,
            metadata=metadata or {},
        )
        
        self.records.append(record)
        return record
    
    def calculate_equivalents(self, co2_kg: float) -> Dict[str, float]:
        equivalents = {}
        for key, factor in self.equivalents.items():
            equivalents[key] = co2_kg / factor
        
        return equivalents
    
    def format_equivalent_message(self, co2_kg: float) -> str:
        equiv = self.calculate_equivalents(co2_kg)
        
        messages = []
        if equiv.get("tree_seedlings", 0) > 0:
            messages.append(f"🌱 相当于种植 {equiv['tree_seedlings']:.1f} 棵树苗")
        if equiv.get("car_km", 0) > 0:
            messages.append(f"🚗 相当于小轿车行驶 {equiv['car_km']:.1f} 公里")
        if equiv.get("plastic_bottles", 0) > 0:
            messages.append(f"🧴 相当于 {equiv['plastic_bottles']:.0f} 个塑料瓶的碳排放")
        
        return " | ".join(messages)


class CarbonTracker:
    def __init__(self,
                 use_jilin_specific: bool = True,
                 device_baselines: Optional[Dict[str, float]] = None):
        self.calculator = CarbonEmissionCalculator(
            region=GridRegion.NORTHEAST,
            use_jilin_specific=use_jilin_specific
        )
        
        self.device_baselines = device_baselines or {}
        self.reports: List[GreenEfficiencyReport] = []
    
    def set_device_baseline(self, device_id: str, baseline_power_kw: float):
        self.device_baselines[device_id] = baseline_power_kw
    
    def calculate_device_baseline_from_history(self,
                                                 device_id: str,
                                                 historical_power: np.ndarray,
                                                 percentile: int = 50) -> float:
        if len(historical_power) == 0:
            return 0.0
        
        baseline = np.percentile(historical_power, percentile)
        self.device_baselines[device_id] = baseline
        return baseline
    
    def track_consumption(self,
                            device_id: str,
                            power_kw: float,
                            duration_minutes: float,
                            timestamp: Optional[datetime] = None,
                            is_anomaly: bool = False,
                            anomaly_type: Optional[str] = None) -> CarbonRecord:
        duration_hours = duration_minutes / 60.0
        
        baseline_power = self.device_baselines.get(device_id)
        
        record = self.calculator.record_consumption(
            device_id=device_id,
            power_kw=power_kw,
            duration_hours=duration_hours,
            timestamp=timestamp,
            baseline_power_kw=baseline_power,
            is_anomaly=is_anomaly,
            anomaly_type=anomaly_type,
        )
        
        return record
    
    def track_from_dataframe(self,
                               df: pd.DataFrame,
                               device_col: str = "device_id",
                               power_col: str = "power",
                               timestamp_col: str = "timestamp",
                               anomaly_col: str = "is_anomaly",
                               anomaly_type_col: str = "anomaly_type",
                               interval_minutes: float = 5.0) -> pd.DataFrame:
        records = []
        enriched_rows = []
        
        for idx, row in df.iterrows():
            device_id = row[device_col]
            power_kw = row[power_col]
            
            timestamp = row[timestamp_col]
            if isinstance(timestamp, str):
                timestamp = pd.to_datetime(timestamp)
            
            is_anomaly = bool(row.get(anomaly_col, False))
            anomaly_type = row.get(anomaly_type_col)
            
            record = self.track_consumption(
                device_id=device_id,
                power_kw=power_kw,
                duration_minutes=interval_minutes,
                timestamp=timestamp,
                is_anomaly=is_anomaly,
                anomaly_type=anomaly_type,
            )
            
            records.append(record)
            
            enriched_row = row.to_dict()
            enriched_row.update({
                "co2_kg": record.co2_kg,
                "baseline_co2_kg": record.baseline_co2_kg,
                "excess_co2_kg": record.excess_co2_kg,
                "emission_factor": record.emission_factor,
            })
            enriched_rows.append(enriched_row)
        
        return pd.DataFrame(enriched_rows)
    
    def generate_green_efficiency_report(self,
                                           start_time: Optional[datetime] = None,
                                           end_time: Optional[datetime] = None,
                                           report_id: Optional[str] = None) -> GreenEfficiencyReport:
        if not self.calculator.records:
            return GreenEfficiencyReport(
                report_id=report_id or f"report_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                start_time=start_time or datetime.now(),
                end_time=end_time or datetime.now(),
            )
        
        filtered_records = self.calculator.records
        
        if start_time:
            filtered_records = [r for r in filtered_records if r.timestamp >= start_time]
        if end_time:
            filtered_records = [r for r in filtered_records if r.timestamp <= end_time]
        
        if not filtered_records:
            return GreenEfficiencyReport(
                report_id=report_id or f"report_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                start_time=start_time or filtered_records[0].timestamp,
                end_time=end_time or filtered_records[-1].timestamp,
            )
        
        actual_start = min(r.timestamp for r in filtered_records)
        actual_end = max(r.timestamp for r in filtered_records)
        
        report = GreenEfficiencyReport(
            report_id=report_id or f"report_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            start_time=actual_start,
            end_time=actual_end,
        )
        
        device_data: Dict[str, Dict[str, float]] = {}
        anomaly_data: Dict[str, List[CarbonRecord]] = {}
        
        for record in filtered_records:
            report.total_energy_kwh += record.energy_kwh
            report.total_co2_kg += record.co2_kg
            report.baseline_co2_kg += record.baseline_co2_kg
            
            if record.is_anomaly:
                report.excess_co2_kg += record.excess_co2_kg
                report.excess_energy_kwh += (record.energy_kwh - 
                                              (record.baseline_co2_kg / record.emission_factor 
                                               if record.emission_factor > 0 else 0))
                report.anomaly_count += 1
                
                if record.device_id not in report.affected_devices:
                    report.affected_devices.append(record.device_id)
                
                atype = record.anomaly_type or "unknown"
                if atype not in anomaly_data:
                    anomaly_data[atype] = []
                anomaly_data[atype].append(record)
            
            if record.device_id not in device_data:
                device_data[record.device_id] = {
                    "energy_kwh": 0.0,
                    "co2_kg": 0.0,
                    "excess_co2_kg": 0.0,
                    "anomaly_count": 0,
                }
            
            device_data[record.device_id]["energy_kwh"] += record.energy_kwh
            device_data[record.device_id]["co2_kg"] += record.co2_kg
            device_data[record.device_id]["excess_co2_kg"] += record.excess_co2_kg
            if record.is_anomaly:
                device_data[record.device_id]["anomaly_count"] += 1
        
        report.device_breakdown = device_data
        
        for anomaly_type, records in anomaly_data.items():
            total_excess = sum(r.excess_co2_kg for r in records)
            report.anomaly_breakdown[anomaly_type] = {
                "count": len(records),
                "total_excess_co2_kg": total_excess,
                "affected_devices": list(set(r.device_id for r in records)),
            }
        
        report.equivalents = self.calculator.calculate_equivalents(report.excess_co2_kg)
        report.recommendations = self._generate_recommendations(report)
        
        self.reports.append(report)
        return report
    
    def _generate_recommendations(self, report: GreenEfficiencyReport) -> List[str]:
        recommendations = []
        
        if report.excess_co2_kg > 100:
            recommendations.append(
                f"⚠️ 异常能耗导致额外碳排放 {report.excess_co2_kg:.1f} kg CO₂，需立即排查故障设备"
            )
        elif report.excess_co2_kg > 10:
            recommendations.append(
                f"📊 异常能耗导致额外碳排放 {report.excess_co2_kg:.1f} kg CO₂，建议检查相关设备"
            )
        
        if report.device_breakdown:
            sorted_devices = sorted(
                report.device_breakdown.items(),
                key=lambda x: x[1].get("excess_co2_kg", 0),
                reverse=True
            )
            
            top_offenders = [d for d in sorted_devices if d[1].get("excess_co2_kg", 0) > 0][:3]
            
            for device_id, data in top_offenders:
                recommendations.append(
                    f"🔧 设备 {device_id} 额外排放 {data.get('excess_co2_kg', 0):.1f} kg CO₂，建议优先检查"
                )
        
        if "spike" in report.anomaly_breakdown:
            recommendations.append(
                "⚡ 检测到功率尖峰异常，可能是设备启动冲击或瞬间过载，建议检查供电系统"
            )
        
        if "gradual_drift" in report.anomaly_breakdown:
            recommendations.append(
                "📈 检测到渐进式功率漂移，可能是设备磨损或老化，建议安排维护"
            )
        
        if not recommendations:
            recommendations.append(
                "✅ 能耗状态良好，无显著异常碳排放"
            )
        
        return recommendations
    
    def print_report_summary(self, report: GreenEfficiencyReport):
        print("\n" + "=" * 70)
        print("🌱 绿色能效报告")
        print("=" * 70)
        
        print(f"\n报告周期: {report.start_time.strftime('%Y-%m-%d %H:%M')} 至 {report.end_time.strftime('%Y-%m-%d %H:%M')}")
        
        print("\n【能耗与碳排放概览】")
        print(f"  总能耗: {report.total_energy_kwh:>12.2f} kWh")
        print(f"  总碳排放: {report.total_co2_kg:>10.2f} kg CO₂")
        print(f"  异常额外碳排放: {report.excess_co2_kg:>6.2f} kg CO₂")
        
        print("\n【环境影响当量】")
        equiv_msg = self.calculator.format_equivalent_message(report.excess_co2_kg)
        print(f"  {equiv_msg}")
        
        print("\n【异常统计】")
        print(f"  异常事件数: {report.anomaly_count}")
        print(f"  受影响设备数: {len(report.affected_devices)}")
        
        if report.anomaly_breakdown:
            print("\n【异常类型分布】")
            for anomaly_type, data in report.anomaly_breakdown.items():
                print(f"  {anomaly_type}: {data['count']} 次, 额外排放 {data['total_excess_co2_kg']:.1f} kg CO₂")
        
        print("\n【改进建议】")
        for i, rec in enumerate(report.recommendations, 1):
            print(f"  {i}. {rec}")
        
        print("=" * 70)
    
    def export_report_to_json(self, report: GreenEfficiencyReport, file_path: str):
        export_data = {
            "report_id": report.report_id,
            "period": {
                "start_time": report.start_time.isoformat(),
                "end_time": report.end_time.isoformat(),
            },
            "summary": {
                "total_energy_kwh": round(report.total_energy_kwh, 2),
                "total_co2_kg": round(report.total_co2_kg, 2),
                "excess_energy_kwh": round(report.excess_energy_kwh, 2),
                "excess_co2_kg": round(report.excess_co2_kg, 2),
            },
            "anomaly_stats": {
                "anomaly_count": report.anomaly_count,
                "affected_devices": report.affected_devices,
                "anomaly_breakdown": report.anomaly_breakdown,
            },
            "device_breakdown": report.device_breakdown,
            "environmental_equivalents": report.equivalents,
            "recommendations": report.recommendations,
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        return file_path


def print_carbon_tracker_demo():
    print("=" * 70)
    print("🌱 碳足迹追踪与预警系统")
    print("=" * 70)
    
    print("\n【吉林省电网碳排放因子】")
    jilin = JILIN_SPECIFIC_FACTORS
    print(f"  省份: {jilin['province']}")
    print(f"  电网区域: {jilin['grid_region'].value}")
    print(f"  碳排放因子: {jilin['emission_factor_kg_co2_per_kwh']} kg CO₂/kWh")
    print(f"  数据来源: {jilin['source']}")
    
    print("\n【月度碳排放因子变化】")
    for month in range(1, 13):
        factor = jilin['yearly_variation'][month]
        month_name = ["一月", "二月", "三月", "四月", "五月", "六月",
                      "七月", "八月", "九月", "十月", "十一月", "十二月"][month-1]
        print(f"  {month_name}: {factor} kg CO₂/kWh")
    
    print("\n【碳排放当量换算】")
    print("  基于额外排放 100 kg CO₂:")
    
    calculator = CarbonEmissionCalculator()
    equiv = calculator.calculate_equivalents(100)
    
    print(f"  🌱 树苗种植: {equiv['tree_seedlings']:.1f} 棵")
    print(f"  🚗 汽车行驶: {equiv['car_km']:.1f} 公里")
    print(f"  📱 手机充电: {equiv['phone_charges']:.0f} 次")
    print(f"  🧴 塑料瓶: {equiv['plastic_bottles']:.0f} 个")
    
    print("\n【功能说明】")
    print("  1. 实时计算能耗对应的碳排放量")
    print("  2. 对比基线能耗，计算异常导致的额外碳排放")
    print("  3. 生成绿色能效报告，包含环境影响当量")
    print("  4. 提供针对性的设备维护建议")
    print("  5. 赋予运维更深层的环保意义")
    
    print("=" * 70)


if __name__ == "__main__":
    print_carbon_tracker_demo()
