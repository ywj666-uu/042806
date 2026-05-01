import numpy as np
from datetime import datetime
from typing import Dict, Any

from refactored.fuzzy_environmental_model import (
    ChangchunFuzzyEnvironmentalModel,
    EnvironmentDimension,
)

from refactored.dynamic_threshold_engine import (
    ChangchunEnvironmentalModel,
    DynamicThresholdEngine,
)


def print_evolution_demo():
    print("\n" + "=" * 100)
    print("事件分类机制进化演示: 从'单点事件匹配'到'全维环境感知'")
    print("Evolution Demo: From 'Single Event Matching' to 'Full-Dimensional Environment Perception'")
    print("=" * 100)
    
    print("\n" + "-" * 100)
    print("第一阶段: 原有机制 - 最大阈值筛选 (单一事件分类)")
    print("-" * 100)
    
    print("\n  核心逻辑:")
    print("    1. 检查各种环境因子是否超过阈值")
    print("    2. 选择'最严重'的一个事件类型")
    print("    3. 只使用该事件类型计算调整因子")
    print("    4. 忽略其他环境因子的影响")
    
    print("\n  局限:")
    print("    - 无法同时响应'降温+大风'的复合影响")
    print("    - 可能导致阈值放宽不足")
    print("    - 无法捕捉长春春季特有的复杂混合天气")
    
    print("\n" + "-" * 100)
    print("第二阶段: 升级后机制 - 模糊综合评判 (全维环境感知)")
    print("-" * 100)
    
    print("\n  核心逻辑:")
    print("    1. 构建复合环境压力向量 (6个维度)")
    print("    2. 各维度独立计算模糊隶属度")
    print("    3. 加权叠加计算总贡献")
    print("    4. 总调整系数 = 1.0 + 降温系数 + 风力系数 + 日温差系数 + 湿度系数 + 倒春寒系数")
    print("    5. 倒春寒季节额外应用乘数因子")
    
    print("\n  优势:")
    print("    - 同时响应多种环境因子的影响")
    print("    - 复合事件的总调整因子远高于单一事件")
    print("    - 更精准地匹配长春春季复杂混合天气")
    print("    - 生成更宽且更精准的预测区间")
    
    print("\n" + "=" * 100)
    print("关键场景对比测试 🔥")
    print("=" * 100)
    
    fuzzy_model = ChangchunFuzzyEnvironmentalModel()
    legacy_model = ChangchunEnvironmentalModel()
    dynamic_engine = DynamicThresholdEngine()
    
    test_cases = [
        {
            "name": "场景A: 单一事件 - 仅气温骤降",
            "temp_1h": -6.0,
            "temp_24h": -4.0,
            "daily_range": 8.0,
            "wind_speed": 3.0,
            "humidity": 50,
            "timestamp": datetime(2026, 4, 28, 10, 30),
        },
        {
            "name": "场景B: 单一事件 - 仅大风",
            "temp_1h": 0.0,
            "temp_24h": 2.0,
            "daily_range": 10.0,
            "wind_speed": 12.0,
            "humidity": 45,
            "timestamp": datetime(2026, 4, 28, 14, 0),
        },
        {
            "name": "场景C: 复合事件 - 倒春寒 + 降温 + 大风 + 高湿 🔥",
            "temp_1h": -5.0,
            "temp_24h": -12.0,
            "daily_range": 15.0,
            "wind_speed": 10.0,
            "humidity": 75,
            "timestamp": datetime(2026, 4, 28, 9, 0),
        },
    ]
    
    results = []
    
    for case in test_cases:
        print(f"\n\n{'=' * 100}")
        print(f"{case['name']}")
        print(f"{'=' * 100}")
        
        print(f"\n  环境参数:")
        print(f"    1小时气温变化: {case['temp_1h']:+.1f}°C")
        print(f"    24小时气温变化: {case['temp_24h']:+.1f}°C")
        print(f"    日温差: {case['daily_range']:.1f}°C")
        print(f"    风速: {case['wind_speed']:.1f} m/s")
        print(f"    湿度: {case['humidity']:.0f}%")
        
        stress_vector = fuzzy_model.calculate_stress_vector(
            current_temp=10.0,
            temp_1h_change=case['temp_1h'],
            temp_24h_change=case['temp_24h'],
            daily_temp_range=case['daily_range'],
            wind_speed=case['wind_speed'],
            humidity=case['humidity'],
            timestamp=case['timestamp'],
        )
        
        cesi = fuzzy_model.calculate_cesi(stress_vector, case['timestamp'])
        
        fuzzy_adjustment = fuzzy_model.calculate_multi_dimensional_adjustment_factor(cesi, "hvac")
        fuzzy_dynamic_z = fuzzy_model.calculate_dynamic_z_score(cesi)
        
        covariates = dynamic_engine.prepare_environmental_covariates(
            current_temp=10.0,
            temp_1h=case['temp_1h'],
            temp_24h=case['temp_24h'],
            daily_max=10.0 + case['daily_range']/2,
            daily_min=10.0 - case['daily_range']/2,
            wind_speed=case['wind_speed'],
            humidity=case['humidity'],
            timestamp=case['timestamp'],
        )
        
        legacy_event_type = covariates.event_type
        legacy_event_severity = covariates.event_severity
        
        legacy_adjustment = legacy_model.calculate_environment_adjustment_factor(
            covariates, "hvac"
        )
        legacy_dynamic_z = legacy_model.calculate_dynamic_z_score(covariates)
        
        print(f"\n  [模糊综合评判 - 全维感知]")
        print(f"    复合环境压力向量:")
        
        active_components = stress_vector.get_active_components(threshold=0.05)
        for dim, membership in active_components:
            config = fuzzy_model.membership_functions[dim]
            contrib = cesi.component_contributions.get(dim, 0.0)
            print(f"      ✓ {dim.value}: 隶属度={membership:.2f}, 贡献=+{contrib:.4f}")
        
        print(f"\n    CESI值: {cesi.cesi_value:.4f}")
        if cesi.is_late_spring_cold:
            print(f"    倒春寒乘数: x{cesi.late_spring_cold_factor}")
        print(f"    环境调整因子: {fuzzy_adjustment:.2f}x")
        print(f"    动态Z-score: {fuzzy_dynamic_z:.1f}")
        
        print(f"\n  [原有机制 - 单点匹配]")
        print(f"    事件类型: {legacy_event_type.value}")
        print(f"    事件严重程度: {legacy_event_severity:.0%}")
        print(f"    环境调整因子: {legacy_adjustment:.2f}x")
        print(f"    动态Z-score: {legacy_dynamic_z:.1f}")
        
        print(f"\n  [对比分析]")
        improvement = (fuzzy_adjustment / legacy_adjustment - 1) * 100
        print(f"    调整因子提升: {improvement:+.0f}%")
        
        z_improvement = fuzzy_dynamic_z - legacy_dynamic_z
        print(f"    Z-score提升: {z_improvement:+.1f}")
        
        results.append({
            "case": case['name'],
            "fuzzy_adjustment": fuzzy_adjustment,
            "legacy_adjustment": legacy_adjustment,
            "improvement": improvement,
            "fuzzy_z": fuzzy_dynamic_z,
            "legacy_z": legacy_dynamic_z,
            "z_improvement": z_improvement,
            "active_dimensions": len(active_components),
        })
    
    print("\n\n" + "=" * 100)
    print("综合对比分析表")
    print("=" * 100)
    
    print(f"\n{'场景':<35} {'模糊调整':<12} {'原有调整':<12} {'提升':<10} {'模糊Z':<8} {'原有Z':<8} {'活跃维度':<10}")
    print("-" * 100)
    
    for r in results:
        print(f"{r['case']:<35} "
              f"{r['fuzzy_adjustment']:.2f}x{'':<8} "
              f"{r['legacy_adjustment']:.2f}x{'':<8} "
              f"{r['improvement']:+.0f}%{'':<5} "
              f"{r['fuzzy_z']:.1f}{'':<5} "
              f"{r['legacy_z']:.1f}{'':<5} "
              f"{r['active_dimensions']}")
    
    print("\n" + "=" * 100)
    print("关键结论")
    print("=" * 100)
    
    scenario_c = results[2]
    
    print(f"\n  场景C (复合事件) 的关键改进:")
    print(f"    1. 活跃维度数量: {scenario_c['active_dimensions']} 个维度同时贡献")
    print(f"    2. 调整因子提升: {scenario_c['improvement']:+.0f}%")
    print(f"    3. Z-score阈值放宽: {scenario_c['z_improvement']:+.1f}")
    
    print(f"\n  核心优势总结:")
    print(f"    ✓ 不再将天气强行归类为某一种特定事件")
    print(f"    ✓ 构建复合环境压力向量，多维度同时响应")
    print(f"    ✓ 总调整系数 = 1.0 + 降温系数 + 风力系数 + 日温差系数 + 湿度系数 + 倒春寒系数")
    print(f"    ✓ 同时响应'降温'与'大风'的双重影响")
    print(f"    ✓ 长春春季复杂混合天气: 生成更宽且更精准的预测区间")
    print(f"    ✓ 实现从'单点事件匹配'到'全维环境感知'的进化")
    
    print("\n" + "=" * 100)
    print("✅ 事件分类机制升级演示完成")
    print("=" * 100)
    
    return results


if __name__ == "__main__":
    print_evolution_demo()
