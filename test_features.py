#!/usr/bin/env python
"""
测试所有新功能
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def test_weather_simulator():
    print("\n" + "=" * 60)
    print("测试功能1: 气象耦合模拟器")
    print("=" * 60)
    
    from features.weather_simulator import ChangchunWeatherSimulator
    
    simulator = ChangchunWeatherSimulator()
    
    power_df, anomaly_df = simulator.generate_weather_coupled_power(n_days=2)
    
    print(f"  生成数据: {len(power_df)} 条记录")
    print(f"  设备数量: {power_df['device_id'].nunique()}")
    
    hvac_data = power_df[power_df['device_id'].str.startswith('HVAC')]
    print(f"  HVAC记录数: {len(hvac_data)}")
    
    print("  ✅ 气象耦合模拟器测试通过")
    return True


def test_production_scheduler():
    print("\n" + "=" * 60)
    print("测试功能2: 工业产线排班引擎")
    print("=" * 60)
    
    from features.production_scheduler import ProductionScheduler
    
    scheduler = ProductionScheduler()
    
    power_df, label_df = scheduler.generate_schedule_based_power(n_days=2)
    
    print(f"  生成数据: {len(power_df)} 条记录")
    print(f"  生产线数量: {power_df['line_id'].nunique()}")
    
    operating = power_df[power_df['is_operating'] == True]
    tidal = power_df[power_df['is_tidal_transition'] == True]
    
    print(f"  运行中记录: {len(operating)}")
    print(f"  潮汐过渡记录: {len(tidal)}")
    
    print("  ✅ 工业产线排班引擎测试通过")
    return True


def test_adversarial_generator():
    print("\n" + "=" * 60)
    print("测试功能3: 算法红队对抗模式")
    print("=" * 60)
    
    from features.adversarial_generator import AdversarialAttackEngine, DetectorInterface
    
    np.random.seed(42)
    normal_data = np.random.normal(100, 10, 5000)
    
    def detect_with_zscore(data):
        window_size = 50
        threshold = 3.0
        predictions = np.zeros(len(data), dtype=int)
        scores = np.zeros(len(data))
        
        for i in range(len(data)):
            if i >= window_size:
                window = data[i-window_size:i]
                mean = np.mean(window)
                std = np.std(window, ddof=0)
                std = max(std, 1e-8)
                z_score = (data[i] - mean) / std
                scores[i] = z_score
                if abs(z_score) > threshold:
                    predictions[i] = 1
        
        return predictions, scores
    
    detector = DetectorInterface(
        detect_function=detect_with_zscore,
        detector_type="zscore"
    )
    
    attack_engine = AdversarialAttackEngine(
        detector_interface=detector,
        random_seed=42
    )
    
    profile = attack_engine.profile_detector(normal_data, n_test_rounds=2)
    
    print(f"  检测器弱点: {profile.weakness_patterns}")
    
    adv_data, anomalies = attack_engine.generate_adversarial_dataset(
        normal_data.copy(),
        n_anomalies=3,
        optimize_for_evasion=True
    )
    
    stats = attack_engine.get_attack_statistics()
    print(f"  攻击统计: 总攻击={stats['summary']['total_attacks']}, 逃避率={stats['summary']['evasion_rate']:.1%}")
    
    print("  ✅ 算法红队对抗模式测试通过")
    return True


def test_carbon_tracker():
    print("\n" + "=" * 60)
    print("测试功能4: 碳足迹追踪与预警")
    print("=" * 60)
    
    from features.carbon_tracker import CarbonTracker, CarbonEmissionCalculator
    from datetime import datetime, timedelta
    
    calculator = CarbonEmissionCalculator(use_jilin_specific=True)
    
    co2, factor = calculator.calculate_co2(
        power_kw=500.0,
        duration_hours=1.0,
        timestamp=datetime(2026, 1, 15)
    )
    
    print(f"  500kW运行1小时碳排放: {co2:.2f} kg CO₂")
    print(f"  一月碳排放因子: {factor} kg CO₂/kWh")
    
    equiv = calculator.calculate_equivalents(100)
    print(f"  100 kg CO₂ 当量: 种植{equiv['tree_seedlings']:.1f}棵树苗, 汽车行驶{equiv['car_km']:.1f}公里")
    
    tracker = CarbonTracker(use_jilin_specific=True)
    tracker.set_device_baseline("HVAC_001", 500.0)
    
    base_time = datetime(2026, 4, 28, 8, 0, 0)
    
    for i in range(10):
        timestamp = base_time + timedelta(minutes=i * 5)
        is_anomaly = 5 <= i < 8
        power = 500 * 1.5 if is_anomaly else 500
        
        tracker.track_consumption(
            device_id="HVAC_001",
            power_kw=power,
            duration_minutes=5.0,
            timestamp=timestamp,
            is_anomaly=is_anomaly,
            anomaly_type="spike" if is_anomaly else None,
        )
    
    report = tracker.generate_green_efficiency_report()
    
    print(f"  报告周期: {report.start_time.strftime('%H:%M')} - {report.end_time.strftime('%H:%M')}")
    print(f"  总碳排放: {report.total_co2_kg:.2f} kg CO₂")
    print(f"  异常额外碳排放: {report.excess_co2_kg:.2f} kg CO₂")
    print(f"  改进建议数: {len(report.recommendations)}")
    
    print("  ✅ 碳足迹追踪与预警测试通过")
    return True


def test_edge_deployer():
    print("\n" + "=" * 60)
    print("测试功能5: 轻量化边缘部署模式")
    print("=" * 60)
    
    from features.edge_deployer import EdgeDeployer, STM32_DEVICE_PROFILES
    
    deployer = EdgeDeployer(device_profile=STM32_DEVICE_PROFILES['STM32F103C8T6'])
    
    print(f"  目标设备: {deployer.device_profile.device_name}")
    print(f"  MCU: {deployer.device_profile.mcu_type}")
    print(f"  Flash: {deployer.device_profile.flash_size_kb} KB")
    print(f"  RAM: {deployer.device_profile.ram_size_kb} KB")
    
    np.random.seed(42)
    training_data = {
        'HVAC_001': np.random.normal(500, 30, 2000),
        'MOTOR_001': np.random.normal(800, 50, 2000),
    }
    
    print(f"\n  开始模型蒸馏...")
    distilled_models = deployer.train_and_distill(
        training_data=training_data,
        detector_types=['zscore', 'moving_average', 'threshold'],
        target_fpr=0.01,
    )
    
    for device_id, detectors in distilled_models.items():
        print(f"\n    设备 {device_id}:")
        for dtype, params in detectors.items():
            print(f"      {dtype}: {params['parameters']}")
    
    memory_estimate = deployer.estimate_memory_usage(distilled_models)
    print(f"\n  内存估算:")
    print(f"    RAM使用: {memory_estimate['estimated_ram_kb']:.1f} KB")
    print(f"    Flash使用: {memory_estimate['estimated_flash_kb']:.1f} KB")
    print(f"    RAM使用率: {memory_estimate['ram_usage_percent']:.1f}%")
    print(f"    部署可行性: {'✅ 可行' if memory_estimate['is_feasible'] else '❌ 不可行'}")
    
    print(f"\n  生成MicroPython代码...")
    code = deployer.generate_micropython_code(
        distilled_models=distilled_models,
        power_multiplier=100.0,
        sample_interval=1000,
    )
    
    print(f"    代码行数: {len(code.split(chr(10)))}")
    print(f"    代码大小: {len(code) / 1024:.1f} KB")
    
    print("  ✅ 轻量化边缘部署模式测试通过")
    return True


def main():
    print("\n" + "=" * 60)
    print("🚀 开始测试所有新功能")
    print("=" * 60)
    
    results = {}
    
    try:
        results["weather"] = test_weather_simulator()
    except Exception as e:
        print(f"  ❌ 气象耦合模拟器测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["weather"] = False
    
    try:
        results["scheduler"] = test_production_scheduler()
    except Exception as e:
        print(f"  ❌ 工业产线排班引擎测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["scheduler"] = False
    
    try:
        results["adversarial"] = test_adversarial_generator()
    except Exception as e:
        print(f"  ❌ 算法红队对抗模式测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["adversarial"] = False
    
    try:
        results["carbon"] = test_carbon_tracker()
    except Exception as e:
        print(f"  ❌ 碳足迹追踪与预警测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["carbon"] = False
    
    try:
        results["edge"] = test_edge_deployer()
    except Exception as e:
        print(f"  ❌ 轻量化边缘部署模式测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["edge"] = False
    
    print("\n" + "=" * 60)
    print("📊 测试结果汇总")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        feature_names = {
            "weather": "气象耦合模拟器",
            "scheduler": "工业产线排班引擎",
            "adversarial": "算法红队对抗模式",
            "carbon": "碳足迹追踪与预警",
            "edge": "轻量化边缘部署模式",
        }
        print(f"  {feature_names.get(name, name)}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过！")
    else:
        print("⚠️ 部分测试失败，请检查错误信息")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    main()
