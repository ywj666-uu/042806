#!/usr/bin/env python
"""
智能能耗异常检测基准平台 - 综合功能演示
集成五个新颖功能的完整演示
"""

import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any, List
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))


def demo_weather_simulator():
    print("\n" + "=" * 70)
    print("🌡️  功能1: 气象耦合模拟器（长春气候适配版）")
    print("=" * 70)
    
    from features.weather_simulator import (
        ChangchunWeatherSimulator,
        print_changchun_climate_info,
    )
    
    print_changchun_climate_info()
    
    print("\n[生成气象耦合的能耗数据...]")
    simulator = ChangchunWeatherSimulator()
    
    power_df, anomaly_df = simulator.generate_weather_coupled_power(
        n_days=3,
    )
    
    print(f"\n  生成数据统计:")
    print(f"    总记录数: {len(power_df)}")
    print(f"    设备数量: {power_df['device_id'].nunique()}")
    
    hvac_data = power_df[power_df['device_id'].str.startswith('HVAC')]
    weather_anomalies = hvac_data[hvac_data['is_anomaly'] == True]
    
    print(f"    HVAC气象驱动异常数: {len(weather_anomalies)}")
    
    if not weather_anomalies.empty:
        print(f"\n  气象驱动异常示例:")
        for _, row in weather_anomalies.head(3).iterrows():
            print(f"    时间: {row['timestamp']}, 设备: {row['device_id']}")
            print(f"      温度: {row['outdoor_temp']}°C, HVAC模式: {row['hvac_mode']}")
            print(f"      类型: {row['anomaly_type']}, 非故障异常: {row['should_not_flag_as_fault']}")
    
    print("\n[关键特性说明]")
    print("  ✓ 集成了长春的倒春寒、寒潮、热浪等极端天气")
    print("  ✓ 气温波动动态映射为HVAC负荷压力")
    print("  ✓ 气象驱动的异常标记为'非故障异常'，防止误报")
    print("  ✓ 可集成OpenWeatherMap实时API获取真实天气数据")
    
    return simulator, power_df, anomaly_df


def demo_production_scheduler():
    print("\n" + "=" * 70)
    print("🏭  功能2: 工业产线排班引擎")
    print("=" * 70)
    
    from features.production_scheduler import (
        ProductionScheduler,
        print_schedule_demo,
    )
    
    print_schedule_demo()
    
    print("\n[生成排班驱动的能耗数据...]")
    scheduler = ProductionScheduler()
    
    power_df, label_df = scheduler.generate_schedule_based_power(
        n_days=3,
    )
    
    print(f"\n  生成数据统计:")
    print(f"    总记录数: {len(power_df)}")
    print(f"    生产线数量: {power_df['line_id'].nunique()}")
    
    operating = power_df[power_df['is_operating'] == True]
    tidal = power_df[power_df['is_tidal_transition'] == True]
    weekend = power_df[power_df['is_weekend'] == True]
    
    print(f"    运行中记录: {len(operating)}")
    print(f"    潮汐过渡记录: {len(tidal)}")
    print(f"    周末记录: {len(weekend)}")
    
    print(f"\n  排班模式示例 (总装一号线):")
    assembly = power_df[power_df['line_id'] == 'AUTO_ASSEMBLY_1']
    for _, row in assembly.head(5).iterrows():
        status = "运行中" if row['is_operating'] else "待机"
        tidal = " (启动/停机过渡)" if row['is_tidal_transition'] else ""
        print(f"    {row['timestamp']} | {row['shift']} | {status}{tidal} | 功率: {row['power']:.0f} kW")
    
    print("\n[关键特性说明]")
    print("  ✓ 支持长春汽车制造业的三班倒工作制")
    print("  ✓ 模拟设备启停的潮汐效应（启动爬升、停机下降）")
    print("  ✓ 生成符合排班规律的周期性能耗基线")
    print("  ✓ 支持导入Excel排班表")
    print("  ✓ 区分工作日/周末、运行时段/待机时段")
    
    return scheduler, power_df, label_df


def demo_adversarial_generator():
    print("\n" + "=" * 70)
    print("🎯  功能3: 算法红队对抗模式")
    print("=" * 70)
    
    from features.adversarial_generator import (
        AdversarialAttackEngine,
        DetectorInterface,
        print_red_team_demo,
    )
    
    print_red_team_demo()
    
    print("\n[演示: 分析Z-score检测器的弱点...]")
    
    np.random.seed(42)
    normal_data = np.random.normal(100, 10, 10000)
    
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
    
    profile = attack_engine.profile_detector(normal_data, n_test_rounds=3)
    
    print(f"\n[生成对抗样本...]")
    adv_data, anomalies = attack_engine.generate_adversarial_dataset(
        normal_data.copy(),
        n_anomalies=5,
        optimize_for_evasion=True
    )
    
    stats = attack_engine.get_attack_statistics()
    
    print(f"\n  攻击统计:")
    print(f"    总攻击数: {stats['summary']['total_attacks']}")
    print(f"    成功逃避: {stats['summary']['successful_attacks']}")
    print(f"    逃避率: {stats['summary']['evasion_rate']:.1%}")
    
    if attack_engine.successful_attacks:
        print(f"\n  成功逃避的异常类型:")
        for anomaly in attack_engine.successful_attacks[:3]:
            print(f"    类型: {anomaly.anomaly_type}, 位置: {anomaly.start_index}")
            print(f"      量级: {anomaly.metadata.get('magnitude', 'N/A')}")
    
    recommendations = attack_engine._generate_recommendations()
    print(f"\n[算法改进建议]")
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec}")
    
    print("\n[关键特性说明]")
    print("  ✓ 自动分析目标检测器的弱点")
    print("  ✓ 生成最易漏检的隐蔽异常（渐进漂移、噪声掩盖等）")
    print("  ✓ 计算逃避率和检测漏洞")
    print("  ✓ 生成针对性的算法改进建议")
    print("  ✓ 倒逼算法优化，提升鲁棒性")
    
    return attack_engine


def demo_carbon_tracker():
    print("\n" + "=" * 70)
    print("🌱  功能4: 碳足迹追踪与预警")
    print("=" * 70)
    
    from features.carbon_tracker import (
        CarbonTracker,
        CarbonEmissionCalculator,
        print_carbon_tracker_demo,
    )
    
    print_carbon_tracker_demo()
    
    print("\n[演示: 追踪能耗碳足迹...]")
    
    tracker = CarbonTracker(use_jilin_specific=True)
    
    tracker.set_device_baseline("HVAC_001", 500.0)
    tracker.set_device_baseline("MOTOR_001", 800.0)
    
    print("\n[模拟正常和异常能耗数据...]")
    
    np.random.seed(42)
    timestamps = []
    records = []
    
    base_time = datetime(2026, 4, 28, 8, 0, 0)
    
    for i in range(100):
        timestamp = base_time + timedelta(minutes=i * 5)
        timestamps.append(timestamp)
        
        normal_hvac = 500 + np.random.normal(0, 30)
        normal_motor = 800 + np.random.normal(0, 50)
        
        is_anomaly_hvac = False
        is_anomaly_motor = False
        
        if 30 <= i < 40:
            normal_hvac *= 1.5
            is_anomaly_hvac = True
        
        if 60 <= i < 65:
            normal_motor *= 2.0
            is_anomaly_motor = True
        
        tracker.track_consumption(
            device_id="HVAC_001",
            power_kw=normal_hvac,
            duration_minutes=5.0,
            timestamp=timestamp,
            is_anomaly=is_anomaly_hvac,
            anomaly_type="spike" if is_anomaly_hvac else None,
        )
        
        tracker.track_consumption(
            device_id="MOTOR_001",
            power_kw=normal_motor,
            duration_minutes=5.0,
            timestamp=timestamp,
            is_anomaly=is_anomaly_motor,
            anomaly_type="spike" if is_anomaly_motor else None,
        )
    
    report = tracker.generate_green_efficiency_report()
    
    tracker.print_report_summary(report)
    
    print("\n[关键特性说明]")
    print("  ✓ 基于吉林省电网碳排放因子（0.82 kg CO₂/kWh）")
    print("  ✓ 实时计算能耗对应的碳排放量")
    print("  ✓ 对比基线能耗，计算异常导致的额外碳排放")
    print("  ✓ 生成绿色能效报告，包含环境影响当量")
    print("  ✓ 提供针对性的设备维护建议")
    print("  ✓ 赋予运维更深层的环保意义")
    
    return tracker, report


def demo_edge_deployer():
    print("\n" + "=" * 70)
    print("⚡  功能5: 轻量化边缘部署模式")
    print("=" * 70)
    
    from features.edge_deployer import (
        EdgeDeployer,
        ModelDistiller,
        STM32_DEVICE_PROFILES,
        print_edge_deployer_demo,
    )
    
    print_edge_deployer_demo()
    
    print("\n[演示: 模型蒸馏与边缘部署...]")
    
    deployer = EdgeDeployer(device_profile=STM32_DEVICE_PROFILES["STM32F103C8T6"])
    
    print(f"\n  目标设备: {deployer.device_profile.device_name}")
    print(f"  MCU: {deployer.device_profile.mcu_type}")
    print(f"  Flash: {deployer.device_profile.flash_size_kb} KB")
    print(f"  RAM: {deployer.device_profile.ram_size_kb} KB")
    
    print("\n[生成训练数据...]")
    np.random.seed(42)
    training_data = {
        "HVAC_001": np.random.normal(500, 30, 5000),
        "MOTOR_001": np.random.normal(800, 50, 5000),
    }
    
    print("\n[模型蒸馏...]")
    distilled_models = deployer.train_and_distill(
        training_data=training_data,
        detector_types=["zscore", "moving_average", "threshold"],
        target_fpr=0.01,
    )
    
    print(f"\n  蒸馏结果:")
    for device_id, detectors in distilled_models.items():
        print(f"\n    设备 {device_id}:")
        for detector_type, params in detectors.items():
            print(f"      {detector_type}:")
            print(f"        参数: {params['parameters']}")
            print(f"        内存占用: ~{params.get('memory_usage_kb', 'N/A')} KB")
    
    print("\n[内存估算...]")
    memory_estimate = deployer.estimate_memory_usage(distilled_models)
    
    print(f"  估算RAM使用: {memory_estimate['estimated_ram_kb']:.1f} KB")
    print(f"  估算Flash使用: {memory_estimate['estimated_flash_kb']:.1f} KB")
    print(f"  RAM使用率: {memory_estimate['ram_usage_percent']:.1f}%")
    print(f"  部署可行性: {'✅ 可行' if memory_estimate['is_feasible'] else '❌ 不可行'}")
    
    print("\n[生成MicroPython代码...]")
    code = deployer.generate_micropython_code(
        distilled_models=distilled_models,
        power_multiplier=100.0,
        sample_interval=1000,
    )
    
    print(f"  生成代码行数: {len(code.split(chr(10)))}")
    print(f"  代码大小估算: {len(code) / 1024:.1f} KB")
    
    print("\n[关键特性说明]")
    print("  ✓ 模型蒸馏：从复杂模型提取关键参数")
    print("  ✓ 生成优化的MicroPython代码")
    print("  ✓ 支持STM32、ESP32、RP2040等低成本工控板")
    print("  ✓ 内存占用仅需几KB到几十KB")
    print("  ✓ 自动估算内存使用，验证部署可行性")
    print("  ✓ 导出完整部署包（main.py + config.json + README）")
    
    return deployer, distilled_models


def main():
    parser = argparse.ArgumentParser(
        description="智能能耗异常检测基准平台 - 综合功能演示",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python demo_all_features.py --all
  python demo_all_features.py --weather --carbon
  python demo_all_features.py --adversarial --edge
        """
    )
    
    parser.add_argument("--all", action="store_true", help="演示所有功能")
    parser.add_argument("--weather", action="store_true", help="演示气象耦合模拟器")
    parser.add_argument("--scheduler", action="store_true", help="演示工业产线排班引擎")
    parser.add_argument("--adversarial", action="store_true", help="演示算法红队对抗模式")
    parser.add_argument("--carbon", action="store_true", help="演示碳足迹追踪与预警")
    parser.add_argument("--edge", action="store_true", help="演示轻量化边缘部署模式")
    parser.add_argument("--output", "-o", type=str, default="demo_output", help="输出目录")
    
    args = parser.parse_args()
    
    if not any([args.all, args.weather, args.scheduler, args.adversarial, args.carbon, args.edge]):
        args.all = True
    
    print("\n" + "=" * 70)
    print("🚀  智能能耗异常检测基准平台 - 综合功能演示")
    print("=" * 70)
    print(f"演示时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    if args.all or args.weather:
        result = demo_weather_simulator()
        results["weather"] = result
    
    if args.all or args.scheduler:
        result = demo_production_scheduler()
        results["scheduler"] = result
    
    if args.all or args.adversarial:
        result = demo_adversarial_generator()
        results["adversarial"] = result
    
    if args.all or args.carbon:
        result = demo_carbon_tracker()
        results["carbon"] = result
    
    if args.all or args.edge:
        result = demo_edge_deployer()
        results["edge"] = result
    
    print("\n" + "=" * 70)
    print("✅  所有功能演示完成")
    print("=" * 70)
    
    print("\n【功能总结】")
    print("  1. 🌡️  气象耦合模拟器 - 长春气候适配，防止气象驱动误报")
    print("  2. 🏭  工业产线排班引擎 - 支持三班倒，模拟潮汐效应")
    print("  3. 🎯  算法红队对抗模式 - 生成隐蔽异常，倒逼算法优化")
    print("  4. 🌱  碳足迹追踪与预警 - 吉林省电网因子，绿色能效报告")
    print("  5. ⚡  轻量化边缘部署 - 模型蒸馏，MicroPython，STM32支持")
    
    print("\n【平台定位】")
    print("  从单一的'数据脚本'进化为'数据生成-算法检测-效果评估'的完整流水线")
    print("  从'黑盒流水线'转变为直观的'白盒分析工具'")
    print("  支持长春本地化场景（汽车制造、气候特点、电网碳排放）")
    print("  支持边缘部署（STM32等低成本工控板）")
    
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    main()
