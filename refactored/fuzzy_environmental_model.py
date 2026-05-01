import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class EnvironmentDimension(Enum):
    TEMPERATURE_DROP = "temperature_drop"
    TEMPERATURE_RISE = "temperature_rise"
    DAILY_TEMPERATURE_RANGE = "daily_temperature_range"
    WIND_SPEED = "wind_speed"
    HUMIDITY = "humidity"
    LATE_SPRING_COLD = "late_spring_cold"


class FuzzyMembershipType(Enum):
    TRIANGULAR = "triangular"
    TRAPEZOIDAL = "trapezoidal"
    SIGMOID = "sigmoid"


@dataclass
class FuzzyMembershipFunction:
    dimension: EnvironmentDimension
    membership_type: FuzzyMembershipType
    
    a: float
    b: float
    c: float = 0.0
    d: float = 0.0
    
    weight: float = 1.0
    
    def calculate_membership(self, x: float) -> float:
        if self.membership_type == FuzzyMembershipType.TRIANGULAR:
            return self._triangular_mf(x, self.a, self.b, self.c)
        elif self.membership_type == FuzzyMembershipType.TRAPEZOIDAL:
            return self._trapezoidal_mf(x, self.a, self.b, self.c, self.d)
        elif self.membership_type == FuzzyMembershipType.SIGMOID:
            return self._sigmoid_mf(x, self.a, self.b)
        else:
            return 0.0
    
    @staticmethod
    def _triangular_mf(x: float, a: float, b: float, c: float) -> float:
        if x <= a or x >= c:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a) if (b - a) != 0 else 0.0
        elif b < x < c:
            return (c - x) / (c - b) if (c - b) != 0 else 0.0
        return 0.0
    
    @staticmethod
    def _trapezoidal_mf(x: float, a: float, b: float, c: float, d: float) -> float:
        if x <= a or x >= d:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a) if (b - a) != 0 else 0.0
        elif b < x < c:
            return 1.0
        elif c <= x < d:
            return (d - x) / (d - c) if (d - c) != 0 else 0.0
        return 0.0
    
    @staticmethod
    def _sigmoid_mf(x: float, center: float, width: float) -> float:
        if width == 0:
            return 0.0
        return 1.0 / (1.0 + np.exp(-(x - center) / width))


@dataclass
class EnvironmentalStressVector:
    timestamp: datetime
    
    temperature_drop_membership: float = 0.0
    temperature_rise_membership: float = 0.0
    daily_range_membership: float = 0.0
    wind_speed_membership: float = 0.0
    humidity_membership: float = 0.0
    late_spring_cold_membership: float = 0.0
    
    raw_values: Dict[EnvironmentDimension, float] = field(default_factory=dict)
    
    def get_component(self) -> Dict[EnvironmentDimension, float]:
        return {
            EnvironmentDimension.TEMPERATURE_DROP: self.temperature_drop_membership,
            EnvironmentDimension.TEMPERATURE_RISE: self.temperature_rise_membership,
            EnvironmentDimension.DAILY_TEMPERATURE_RANGE: self.daily_range_membership,
            EnvironmentDimension.WIND_SPEED: self.wind_speed_membership,
            EnvironmentDimension.HUMIDITY: self.humidity_membership,
            EnvironmentDimension.LATE_SPRING_COLD: self.late_spring_cold_membership,
        }
    
    def get_active_components(self, threshold: float = 0.1) -> List[Tuple[EnvironmentDimension, float]]:
        components = self.get_component()
        return [(dim, membership) for dim, membership in components.items() if membership > threshold]


@dataclass
class CompositeEnvironmentalStressIndex:
    cesi_value: float
    
    component_contributions: Dict[EnvironmentDimension, float]
    
    active_dimension_weights: Dict[EnvironmentDimension, float]
    
    is_late_spring_cold: bool
    late_spring_cold_factor: float = 1.0
    
    def get_total_adjustment_factor(self, base_factor: float = 1.0) -> float:
        total_contribution = sum(self.component_contributions.values())
        
        total = base_factor + total_contribution
        
        if self.is_late_spring_cold:
            total *= self.late_spring_cold_factor
        
        return total
    
    def get_detail_breakdown(self) -> Dict[str, Any]:
        return {
            "cesi_value": self.cesi_value,
            "component_contributions": {k.value: v for k, v in self.component_contributions.items()},
            "dimension_weights": {k.value: v for k, v in self.dimension_weights.items()},
            "is_late_spring_cold": self.is_late_spring_cold,
            "late_spring_cold_factor": self.late_spring_cold_factor,
        }


CHANGCHUN_FUZZY_CONFIG = {
    EnvironmentDimension.TEMPERATURE_DROP: {
        "membership": FuzzyMembershipType.TRAPEZOIDAL,
        "params": {"a": -15.0, "b": -10.0, "c": -5.0, "d": -3.0},
        "weight": 0.25,
        "max_contribution": 0.5,
    },
    EnvironmentDimension.TEMPERATURE_RISE: {
        "membership": FuzzyMembershipType.TRAPEZOIDAL,
        "params": {"a": 2.0, "b": 3.0, "c": 5.0, "d": 10.0},
        "weight": 0.15,
        "max_contribution": 0.3,
    },
    EnvironmentDimension.DAILY_TEMPERATURE_RANGE: {
        "membership": FuzzyMembershipType.TRAPEZOIDAL,
        "params": {"a": 5.0, "b": 8.0, "c": 12.0, "d": 20.0},
        "weight": 0.20,
        "max_contribution": 0.4,
    },
    EnvironmentDimension.WIND_SPEED: {
        "membership": FuzzyMembershipType.TRAPEZOIDAL,
        "params": {"a": 4.0, "b": 6.0, "c": 10.0, "d": 20.0},
        "weight": 0.20,
        "max_contribution": 0.35,
    },
    EnvironmentDimension.HUMIDITY: {
        "membership": FuzzyMembershipType.TRAPEZOIDAL,
        "params": {"a": 60.0, "b": 70.0, "c": 85.0, "d": 95.0},
        "weight": 0.10,
        "max_contribution": 0.2,
    },
    EnvironmentDimension.LATE_SPRING_COLD: {
        "membership": FuzzyMembershipType.TRAPEZOIDAL,
        "params": {"a": -15.0, "b": -10.0, "c": -8.0, "d": -5.0},
        "weight": 0.35,
        "max_contribution": 0.8,
        "multiplier": 1.5,
    },
}


class ChangchunFuzzyEnvironmentalModel:
    LATE_SPRING_START_MONTH = 4
    LATE_SPRING_END_MONTH = 5
    
    def __init__(self):
        self.membership_functions = {}
        
        for dim, config in CHANGCHUN_FUZZY_CONFIG.items():
            mf_type = config["membership"]
            params = config["params"]
            
            mf = FuzzyMembershipFunction(
                dimension=dim,
                membership_type=mf_type,
                a=params["a"],
                b=params["b"],
                c=params.get("c", 0.0),
                d=params.get("d", 0.0),
                weight=config["weight"],
            )
            
            self.membership_functions[dim] = mf
    
    def is_late_spring_season(self, timestamp: datetime) -> bool:
        month = timestamp.month
        return self.LATE_SPRING_START_MONTH <= month <= self.LATE_SPRING_END_MONTH
    
    def calculate_stress_vector(
        self,
        current_temp: float,
        temp_1h_change: float,
        temp_24h_change: float,
        daily_temp_range: float,
        wind_speed: float,
        humidity: float,
        timestamp: datetime,
    ) -> EnvironmentalStressVector:
        
        vector = EnvironmentalStressVector(
            timestamp=timestamp,
            raw_values={
                EnvironmentDimension.TEMPERATURE_DROP: temp_1h_change,
                EnvironmentDimension.TEMPERATURE_RISE: temp_1h_change,
                EnvironmentDimension.DAILY_TEMPERATURE_RANGE: daily_temp_range,
                EnvironmentDimension.WIND_SPEED: wind_speed,
                EnvironmentDimension.HUMIDITY: humidity,
                EnvironmentDimension.LATE_SPRING_COLD: temp_24h_change,
            },
        )
        
        if temp_1h_change < 0:
            drop_mf = self.membership_functions[EnvironmentDimension.TEMPERATURE_DROP]
            vector.temperature_drop_membership = drop_mf.calculate_membership(temp_1h_change)
        else:
            vector.temperature_drop_membership = 0.0
        
        if temp_1h_change > 0:
            rise_mf = self.membership_functions[EnvironmentDimension.TEMPERATURE_RISE]
            vector.temperature_rise_membership = rise_mf.calculate_membership(temp_1h_change)
        else:
            vector.temperature_rise_membership = 0.0
        
        range_mf = self.membership_functions[EnvironmentDimension.DAILY_TEMPERATURE_RANGE]
        vector.daily_range_membership = range_mf.calculate_membership(daily_temp_range)
        
        wind_mf = self.membership_functions[EnvironmentDimension.WIND_SPEED]
        vector.wind_speed_membership = wind_mf.calculate_membership(wind_speed)
        
        humidity_mf = self.membership_functions[EnvironmentDimension.HUMIDITY]
        vector.humidity_membership = humidity_mf.calculate_membership(humidity)
        
        is_late_spring = self.is_late_spring_season(timestamp)
        
        if is_late_spring and temp_24h_change < -5.0:
            lsc_mf = self.membership_functions[EnvironmentDimension.LATE_SPRING_COLD]
            vector.late_spring_cold_membership = lsc_mf.calculate_membership(temp_24h_change)
        else:
            vector.late_spring_cold_membership = 0.0
        
        return vector
    
    def calculate_cesi(
        self,
        stress_vector: EnvironmentalStressVector,
        timestamp: datetime,
    ) -> CompositeEnvironmentalStressIndex:
        
        component_contributions = {}
        dimension_weights = {}
        
        components = stress_vector.get_component()
        
        for dim, membership in components.items():
            config = CHANGCHUN_FUZZY_CONFIG[dim]
            weight = config["weight"]
            max_contribution = config["max_contribution"]
            
            dim_weight = membership * weight
            
            contribution = dim_weight * max_contribution
            
            component_contributions[dim] = contribution
            dimension_weights[dim] = dim_weight
        
        total_weighted_membership = (
            component_contributions[EnvironmentDimension.TEMPERATURE_DROP] +
            component_contributions[EnvironmentDimension.TEMPERATURE_RISE] +
            component_contributions[EnvironmentDimension.DAILY_TEMPERATURE_RANGE] +
            component_contributions[EnvironmentDimension.WIND_SPEED] +
            component_contributions[EnvironmentDimension.HUMIDITY]
        )
        
        is_late_spring = self.is_late_spring_season(timestamp)
        late_spring_cold_factor = 1.0
        
        if is_late_spring and stress_vector.late_spring_cold_membership > 0.1:
            lsc_config = CHANGCHUN_FUZZY_CONFIG[EnvironmentDimension.LATE_SPRING_COLD]
            late_spring_cold_factor = lsc_config["multiplier"]
        
        cesi_value = total_weighted_membership * late_spring_cold_factor
        
        return CompositeEnvironmentalStressIndex(
            cesi_value=cesi_value,
            component_contributions=component_contributions,
            active_dimension_weights=dimension_weights,
            is_late_spring_cold=is_late_spring and stress_vector.late_spring_cold_membership > 0.1,
            late_spring_cold_factor=late_spring_cold_factor,
        )
    
    def calculate_multi_dimensional_adjustment_factor(
        self,
        cesi: CompositeEnvironmentalStressIndex,
        device_type: str = "generic",
    ) -> float:
        
        base_factor = 1.0
        
        total_adjustment = cesi.get_total_adjustment_factor(base_factor)
        
        device_type_multiplier = {
            "hvac": 1.3,
            "compressor": 1.4,
            "pump": 1.15,
            "motor": 1.1,
            "fan": 1.05,
            "lighting": 1.02,
            "generic": 1.0,
        }
        
        dt_lower = device_type.lower()
        for key, multiplier in device_type_multiplier.items():
            if key in dt_lower or dt_lower in key:
                total_adjustment *= multiplier
                break
        
        return min(4.0, total_adjustment)
    
    def calculate_dynamic_z_score(
        self,
        cesi: CompositeEnvironmentalStressIndex,
        base_z_score: float = 3.0,
        max_z_score: float = 7.0,
    ) -> float:
        
        cesi_value = cesi.cesi_value
        
        z_adjustment = cesi_value * 2.5
        
        if cesi.is_late_spring_cold:
            z_adjustment += 0.5
        
        dynamic_z = base_z_score + z_adjustment
        
        return min(max_z_score, dynamic_z)
    
    def get_adjustment_breakdown(
        self,
        stress_vector: EnvironmentalStressVector,
        cesi: CompositeEnvironmentalStressIndex,
        device_type: str = "generic",
    ) -> Dict[str, Any]:
        
        active_components = stress_vector.get_active_components(threshold=0.1)
        
        breakdown = {
            "timestamp": stress_vector.timestamp.isoformat() if stress_vector.timestamp else None,
            "fuzzy_memberships": {
                "temperature_drop": {
                    "raw_value": stress_vector.raw_values.get(EnvironmentDimension.TEMPERATURE_DROP, 0),
                    "membership": stress_vector.temperature_drop_membership,
                    "contribution": cesi.component_contributions.get(EnvironmentDimension.TEMPERATURE_DROP, 0),
                },
                "temperature_rise": {
                    "raw_value": stress_vector.raw_values.get(EnvironmentDimension.TEMPERATURE_RISE, 0),
                    "membership": stress_vector.temperature_rise_membership,
                    "contribution": cesi.component_contributions.get(EnvironmentDimension.TEMPERATURE_RISE, 0),
                },
                "daily_temperature_range": {
                    "raw_value": stress_vector.raw_values.get(EnvironmentDimension.DAILY_TEMPERATURE_RANGE, 0),
                    "membership": stress_vector.daily_range_membership,
                    "contribution": cesi.component_contributions.get(EnvironmentDimension.DAILY_TEMPERATURE_RANGE, 0),
                },
                "wind_speed": {
                    "raw_value": stress_vector.raw_values.get(EnvironmentDimension.WIND_SPEED, 0),
                    "membership": stress_vector.wind_speed_membership,
                    "contribution": cesi.component_contributions.get(EnvironmentDimension.WIND_SPEED, 0),
                },
                "humidity": {
                    "raw_value": stress_vector.raw_values.get(EnvironmentDimension.HUMIDITY, 0),
                    "membership": stress_vector.humidity_membership,
                    "contribution": cesi.component_contributions.get(EnvironmentDimension.HUMIDITY, 0),
                },
                "late_spring_cold": {
                    "raw_value": stress_vector.raw_values.get(EnvironmentDimension.LATE_SPRING_COLD, 0),
                    "membership": stress_vector.late_spring_cold_membership,
                    "contribution": cesi.component_contributions.get(EnvironmentDimension.LATE_SPRING_COLD, 0),
                    "is_active": cesi.is_late_spring_cold,
                    "multiplier": cesi.late_spring_cold_factor,
                },
            },
            "cesi": {
                "value": cesi.cesi_value,
                "total_adjustment_factor": self.calculate_multi_dimensional_adjustment_factor(cesi, device_type),
                "dynamic_z_score": self.calculate_dynamic_z_score(cesi),
            },
            "active_components_count": len(active_components),
            "active_components": [
                {"dimension": dim.value, "membership": membership}
                for dim, membership in active_components
            ],
        }
        
        return breakdown


def print_fuzzy_comprehensive_demo():
    print("\n" + "=" * 90)
    print("基于多维特征向量的模糊综合评判演示")
    print("Fuzzy Comprehensive Evaluation Based on Multi-Dimensional Feature Vectors")
    print("=" * 90)
    
    print("\n[初始化] 创建长春模糊环境模型...")
    model = ChangchunFuzzyEnvironmentalModel()
    
    print(f"\n  模糊隶属度函数配置:")
    for dim, mf in model.membership_functions.items():
        config = CHANGCHUN_FUZZY_CONFIG[dim]
        print(f"    {dim.value}:")
        print(f"      - 类型: {mf.membership_type.value}")
        print(f"      - 权重: {config['weight']:.2f}")
        print(f"      - 最大贡献: {config['max_contribution']:.2f}")
    
    print("\n" + "-" * 90)
    print("场景1: 单一事件 - 仅气温骤降")
    print("-" * 90)
    
    timestamp1 = datetime(2026, 4, 28, 10, 30)
    
    print(f"\n  时间: {timestamp1.strftime('%Y-%m-%d %H:%M')}")
    print(f"  4-5月倒春寒季节: {'是' if model.is_late_spring_season(timestamp1) else '否'}")
    
    print(f"\n  环境参数:")
    print(f"    1小时气温变化: -6.0°C (骤降)")
    print(f"    24小时气温变化: -4.0°C")
    print(f"    日温差: 8.0°C (正常)")
    print(f"    风速: 3.0 m/s (微风)")
    print(f"    湿度: 50% (正常)")
    
    stress_vector1 = model.calculate_stress_vector(
        current_temp=10.0,
        temp_1h_change=-6.0,
        temp_24h_change=-4.0,
        daily_temp_range=8.0,
        wind_speed=3.0,
        humidity=50.0,
        timestamp=timestamp1,
    )
    
    print(f"\n  模糊隶属度计算:")
    print(f"    降温隶属度: {stress_vector1.temperature_drop_membership:.2f}")
    print(f"    升温隶属度: {stress_vector1.temperature_rise_membership:.2f}")
    print(f"    日温差隶属度: {stress_vector1.daily_range_membership:.2f}")
    print(f"    风速隶属度: {stress_vector1.wind_speed_membership:.2f}")
    print(f"    湿度隶属度: {stress_vector1.humidity_membership:.2f}")
    print(f"    倒春寒隶属度: {stress_vector1.late_spring_cold_membership:.2f}")
    
    cesi1 = model.calculate_cesi(stress_vector1, timestamp1)
    
    print(f"\n  复合环境压力指数(CESI):")
    print(f"    CESI值: {cesi1.cesi_value:.4f}")
    
    print(f"\n  各维度贡献:")
    for dim, contrib in cesi1.component_contributions.items():
        print(f"    {dim.value}: {contrib:.4f}")
    
    adjustment1 = model.calculate_multi_dimensional_adjustment_factor(cesi1, "hvac")
    dynamic_z1 = model.calculate_dynamic_z_score(cesi1)
    
    print(f"\n  调整因子:")
    print(f"    环境调整因子: {adjustment1:.2f}x")
    print(f"    动态Z-score: {dynamic_z1:.1f}")
    
    print("\n" + "-" * 90)
    print("场景2: 单一事件 - 仅大风")
    print("-" * 90)
    
    timestamp2 = datetime(2026, 4, 28, 14, 0)
    
    print(f"\n  环境参数:")
    print(f"    1小时气温变化: 0.0°C (稳定)")
    print(f"    24小时气温变化: 2.0°C")
    print(f"    日温差: 10.0°C")
    print(f"    风速: 12.0 m/s (大风)")
    print(f"    湿度: 45%")
    
    stress_vector2 = model.calculate_stress_vector(
        current_temp=15.0,
        temp_1h_change=0.0,
        temp_24h_change=2.0,
        daily_temp_range=10.0,
        wind_speed=12.0,
        humidity=45.0,
        timestamp=timestamp2,
    )
    
    print(f"\n  模糊隶属度计算:")
    print(f"    降温隶属度: {stress_vector2.temperature_drop_membership:.2f}")
    print(f"    风速隶属度: {stress_vector2.wind_speed_membership:.2f}")
    
    cesi2 = model.calculate_cesi(stress_vector2, timestamp2)
    
    print(f"\n  CESI计算:")
    print(f"    CESI值: {cesi2.cesi_value:.4f}")
    print(f"    环境调整因子: {model.calculate_multi_dimensional_adjustment_factor(cesi2, 'hvac'):.2f}x")
    print(f"    动态Z-score: {model.calculate_dynamic_z_score(cesi2):.1f}")
    
    print("\n" + "-" * 90)
    print("场景3: 复合事件 - 倒春寒 + 降温 + 大风 🔥 关键场景")
    print("-" * 90)
    print("  长春春季特有的复杂混合天气场景")
    
    timestamp3 = datetime(2026, 4, 28, 9, 0)
    
    print(f"\n  时间: {timestamp3.strftime('%Y-%m-%d %H:%M')}")
    print(f"  4-5月倒春寒季节: {'是' if model.is_late_spring_season(timestamp3) else '否'}")
    
    print(f"\n  环境参数:")
    print(f"    1小时气温变化: -5.0°C (骤降)")
    print(f"    24小时气温变化: -12.0°C (倒春寒)")
    print(f"    日温差: 15.0°C (极端)")
    print(f"    风速: 10.0 m/s (强风)")
    print(f"    湿度: 75% (高湿)")
    
    stress_vector3 = model.calculate_stress_vector(
        current_temp=8.0,
        temp_1h_change=-5.0,
        temp_24h_change=-12.0,
        daily_temp_range=15.0,
        wind_speed=10.0,
        humidity=75.0,
        timestamp=timestamp3,
    )
    
    print(f"\n  模糊隶属度计算:")
    print(f"    降温隶属度: {stress_vector3.temperature_drop_membership:.2f}")
    print(f"    日温差隶属度: {stress_vector3.daily_range_membership:.2f}")
    print(f"    风速隶属度: {stress_vector3.wind_speed_membership:.2f}")
    print(f"    湿度隶属度: {stress_vector3.humidity_membership:.2f}")
    print(f"    倒春寒隶属度: {stress_vector3.late_spring_cold_membership:.2f}")
    
    cesi3 = model.calculate_cesi(stress_vector3, timestamp3)
    
    print(f"\n  多维度贡献分析:")
    
    active3 = stress_vector3.get_active_components(threshold=0.1)
    print(f"    活跃维度数量: {len(active3)}")
    for dim, membership in active3:
        print(f"    - {dim.value}: 隶属度={membership:.2f}")
    
    print(f"\n  CESI计算:")
    print(f"    CESI值: {cesi3.cesi_value:.4f}")
    
    print(f"\n  各维度贡献 (加权叠加):")
    total = 0.0
    for dim, contrib in cesi3.component_contributions.items():
        print(f"    {dim.value}: +{contrib:.4f}")
        total += contrib
    
    print(f"    {'-' * 30}")
    print(f"    总贡献: {total:.4f}")
    
    if cesi3.is_late_spring_cold:
        print(f"    倒春寒乘数: x{cesi3.late_spring_cold_factor}")
    
    adjustment3 = model.calculate_multi_dimensional_adjustment_factor(cesi3, "hvac")
    dynamic_z3 = model.calculate_dynamic_z_score(cesi3)
    
    print(f"\n  最终调整:")
    print(f"    环境调整因子: {adjustment3:.2f}x")
    print(f"    动态Z-score: {dynamic_z3:.1f}")
    
    print("\n" + "=" * 90)
    print("对比分析: 单一事件 vs 复合事件")
    print("=" * 90)
    
    print(f"\n{'指标':<25} {'仅降温':<25} {'仅大风':<25} {'降温+大风+倒春寒':<25}")
    print("-" * 100)
    
    print(f"{'降温隶属度':<25} "
          f"{stress_vector1.temperature_drop_membership:.2f}{'':<18} "
          f"{stress_vector2.temperature_drop_membership:.2f}{'':<18} "
          f"{stress_vector3.temperature_drop_membership:.2f}")
    
    print(f"{'风速隶属度':<25} "
          f"{stress_vector1.wind_speed_membership:.2f}{'':<18} "
          f"{stress_vector2.wind_speed_membership:.2f}{'':<18} "
          f"{stress_vector3.wind_speed_membership:.2f}")
    
    print(f"{'倒春寒隶属度':<25} "
          f"{stress_vector1.late_spring_cold_membership:.2f}{'':<18} "
          f"{stress_vector2.late_spring_cold_membership:.2f}{'':<18} "
          f"{stress_vector3.late_spring_cold_membership:.2f}")
    
    print(f"{'CESI值':<25} "
          f"{cesi1.cesi_value:.4f}{'':<15} "
          f"{cesi2.cesi_value:.4f}{'':<15} "
          f"{cesi3.cesi_value:.4f}")
    
    print(f"{'环境调整因子':<25} "
          f"{adjustment1:.2f}x{'':<18} "
          f"{model.calculate_multi_dimensional_adjustment_factor(cesi2, 'hvac'):.2f}x{'':<18} "
          f"{adjustment3:.2f}x")
    
    print(f"{'动态Z-score':<25} "
          f"{dynamic_z1:.1f}{'':<18} "
          f"{model.calculate_dynamic_z_score(cesi2):.1f}{'':<18} "
          f"{dynamic_z3:.1f}")
    
    print("\n" + "=" * 90)
    print("核心优势: 从'单点事件匹配'到'全维环境感知'")
    print("=" * 90)
    
    print("\n  原有机制 (最大阈值筛选) 的局限:")
    print("    - 强行归类为某一种特定事件")
    print("    - 无法同时响应多种环境因子")
    print("    - 忽略了'降温+大风'的复合影响")
    print("    - 可能导致阈值放宽不足")
    
    print("\n  升级后机制 (模糊综合评判) 的优势:")
    print("    - 构建复合环境压力向量")
    print("    - 各维度独立计算隶属度")
    print("    - 加权叠加计算总贡献")
    print("    - 总调整系数 = 1.0 + 降温系数 + 风力系数 + 日温差系数 + ...")
    print("    - 长春春季复杂混合天气: 生成更宽且更精准的预测区间")
    
    print("\n  场景3 (复合事件) 的计算逻辑:")
    print("    总调整系数 = 1.0 + 降温贡献 + 日温差贡献 + 大风贡献 + 湿度贡献")
    print(f"    实际计算: 1.0 + ", end="")
    contributions3 = cesi3.component_contributions
    parts = []
    for dim, contrib in contributions3.items():
        if contrib > 0:
            parts.append(f"{contrib:.2f}({dim.value})")
    print(" + ".join(parts))
    print(f"    倒春寒乘数: x{cesi3.late_spring_cold_factor}")
    print(f"    最终环境调整因子: {adjustment3:.2f}x")
    
    print("\n" + "=" * 90)
    print("✅ 基于多维特征向量的模糊综合评判演示完成")
    print("=" * 90)
    
    return model, cesi1, cesi2, cesi3


if __name__ == "__main__":
    print_fuzzy_comprehensive_demo()
