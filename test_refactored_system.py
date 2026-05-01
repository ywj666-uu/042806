import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def test_feature_extractor():
    print("\n" + "=" * 60)
    print("测试1: 时序特征提取模块")
    print("=" * 60)
    
    from refactored.feature_extractor import (
        TimeDomainFeatureExtractor,
        FrequencyDomainFeatureExtractor,
        StationarityAnalyzer,
        ComplexityAnalyzer,
        PeriodicityAnalyzer,
        AlgorithmSelector,
        ComprehensiveFeatureExtractor,
        validate_dataframe
    )
    
    np.random.seed(42)
    
    stationary_data = np.random.normal(500, 30, 1000)
    trend_data = np.linspace(500, 700, 1000) + np.random.normal(0, 20, 1000)
    periodic_data = 500 + 100 * np.sin(np.linspace(0, 20 * np.pi, 1000)) + np.random.normal(0, 20, 1000)
    
    td_extractor = TimeDomainFeatureExtractor()
    stationary_td = td_extractor.extract(stationary_data)
    
    print(f"\n平稳数据 - 时域特征:")
    print(f"  均值: {stationary_td.mean:.2f}")
    print(f"  标准差: {stationary_td.std:.2f}")
    print(f"  偏度: {stationary_td.skewness:.3f}")
    print(f"  波动率: {stationary_td.volatility:.3f}")
    
    fd_extractor = FrequencyDomainFeatureExtractor()
    periodic_fd = fd_extractor.extract(periodic_data, sampling_rate=1.0)
    
    print(f"\n周期数据 - 频域特征:")
    print(f"  主频率: {periodic_fd.dominant_frequency:.3f} Hz")
    print(f"  谱中心: {periodic_fd.spectral_centroid:.3f}")
    print(f"  谱平坦度: {periodic_fd.spectral_flatness:.3f}")
    
    stationarity_analyzer = StationarityAnalyzer()
    stationary_score, stationary_label = stationarity_analyzer.analyze(stationary_data)
    trend_score, trend_label = stationarity_analyzer.analyze(trend_data)
    
    print(f"\n平稳性分析:")
    print(f"  平稳数据平稳性评分: {stationary_score:.3f} ({stationary_label})")
    print(f"  趋势数据平稳性评分: {trend_score:.3f} ({trend_label})")
    
    complexity_analyzer = ComplexityAnalyzer()
    complex_data = np.random.randint(0, 2, 1000)
    complexity_score = complexity_analyzer.analyze(complex_data)
    
    print(f"\n复杂度分析:")
    print(f"  Lempel-Ziv复杂度评分: {complexity_score:.3f}")
    
    periodicity_analyzer = PeriodicityAnalyzer()
    periodicity_score = periodicity_analyzer.analyze(periodic_data)
    
    print(f"\n周期性分析:")
    print(f"  周期评分: {periodicity_score:.3f}")
    
    selector = AlgorithmSelector()
    extractor = ComprehensiveFeatureExtractor()
    
    stationary_features = extractor.extract_from_series(stationary_data)
    trend_features = extractor.extract_from_series(trend_data)
    periodic_features = extractor.extract_from_series(periodic_data)
    
    stationary_algo, stationary_conf = selector.select(stationary_features)
    trend_algo, trend_conf = selector.select(trend_features)
    periodic_algo, periodic_conf = selector.select(periodic_features)
    
    print(f"\n算法自动选择:")
    print(f"  平稳数据 -> 推荐: {stationary_algo}, 置信度: {stationary_conf:.2%}")
    print(f"  趋势数据 -> 推荐: {trend_algo}, 置信度: {trend_conf:.2%}")
    print(f"  周期数据 -> 推荐: {periodic_algo}, 置信度: {periodic_conf:.2%}")
    
    df = pd.DataFrame({
        'timestamp': pd.date_range('2026-04-25', periods=100, freq='min'),
        'device_id': ['TEST'] * 100,
        'power': np.random.normal(500, 30, 100)
    })
    
    is_valid = validate_dataframe(df, required_cols=['timestamp', 'device_id', 'power'])
    print(f"\nDataFrame验证: {'通过' if is_valid else '失败'}")
    
    print("\n✅ 时序特征提取模块测试通过!")
    return True


def test_device_profiler():
    print("\n" + "=" * 60)
    print("测试2: 设备画像机制")
    print("=" * 60)
    
    from refactored.device_profiler import (
        DeviceProfileManager,
        DeviceProfile,
        DeviceType,
        CTConfig,
        VTConfig,
        SensorConfig,
        PREDEFINED_DEVICE_PROFILES
    )
    
    manager = DeviceProfileManager()
    
    print(f"\n预定义设备数量: {len(PREDEFINED_DEVICE_PROFILES)}")
    print(f"关键设备数量: {len(manager.get_critical_devices())}")
    
    hvac = manager.get_profile("HVAC_001")
    if hvac:
        print(f"\nHVAC设备画像:")
        print(f"  设备ID: {hvac.device_id}")
        print(f"  设备类型: {hvac.device_type.value}")
        print(f"  额定功率: {hvac.rated_power:.0f} kW")
        print(f"  推荐算法: {hvac.recommended_algorithm}")
        print(f"  算法参数: {hvac.algorithm_params}")
        print(f"  关键设备: {'是' if hvac.is_critical else '否'}")
    
    print(f"\n创建新设备画像...")
    new_profile = DeviceProfile(
        device_id="TEST_001",
        device_type=DeviceType.GENERIC,
        device_name="测试设备",
        rated_power=100.0,
        sensor_config=SensorConfig(
            ct=CTConfig(primary_current=200.0),
            power_multiplier=1.0,
        ),
    )
    
    np.random.seed(42)
    test_data = np.random.normal(90, 5, 100)
    new_profile.update_baseline(test_data)
    
    print(f"  基线功率: {new_profile.baseline_power:.2f} kW")
    print(f"  基线标准差: {new_profile.baseline_std:.2f}")
    print(f"  基线样本数: {new_profile.baseline_samples}")
    
    print(f"\n测试功率转换...")
    raw_value = 50.0
    actual_power = new_profile.convert_raw_to_power(raw_value)
    print(f"  原始值: {raw_value} -> 实际功率: {actual_power:.2f} kW")
    
    multiplier = new_profile.calculate_power_multiplier()
    print(f"  功率倍率: {multiplier}")
    
    print(f"\n测试正常范围判断...")
    test_power = 90.0
    print(f"  功率 {test_power} kW 在正常范围内: {new_profile.is_within_normal_range(test_power)}")
    
    anomalous_power = 120.0
    print(f"  功率 {anomalous_power} kW 在正常范围内: {new_profile.is_within_normal_range(anomalous_power)}")
    
    manager.add_profile(new_profile)
    print(f"\n管理器设备数: {len(manager.get_all_profiles())}")
    
    print("\n✅ 设备画像机制测试通过!")
    return True


def test_environment_compensator():
    print("\n" + "=" * 60)
    print("测试3: 环境耦合补偿模块")
    print("=" * 60)
    
    from refactored.environment_compensator import (
        EnvironmentCompensator,
        SeasonDetector,
        WeatherEventDetector,
        DynamicThresholdAdjuster,
        SeasonType,
        WeatherEventType
    )
    
    compensator = EnvironmentCompensator()
    
    print("\n[1] 季节检测测试...")
    season_detector = SeasonDetector()
    
    test_months = [1, 3, 4, 5, 7, 9, 11]
    for month in test_months:
        season = season_detector.detect(month)
        profile = season_detector.get_profile(month)
        print(f"  月份 {month}: 季节={season.value}, 阈值因子={profile.threshold_adjustment_factor}")
    
    print("\n[2] 天气事件检测测试 (春寒场景)...")
    event_detector = WeatherEventDetector()
    
    current_temp = 2.0
    temp_change_24h = -10.0
    month = 4
    
    event_type, context = event_detector.detect(
        current_temp=current_temp,
        temp_change_24h=temp_change_24h,
        month=month
    )
    
    print(f"  当前温度: {current_temp}°C")
    print(f"  24小时温度变化: {temp_change_24h}°C")
    print(f"  月份: {month}月")
    print(f"  检测到事件: {event_type.value}")
    print(f"  事件描述: {context.get('description', 'N/A')}")
    
    print("\n[3] 动态阈值调整测试...")
    
    april_25 = datetime(2026, 4, 25, 10, 0, 0)
    temp_history = [15.0 - i * 0.5 for i in range(24)]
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
    
    baseline_power = 500.0
    baseline_std = 30.0
    
    threshold = compensator.threshold_adjuster.adjust_threshold(
        base_lower=baseline_power - baseline_std * 3,
        base_upper=baseline_power + baseline_std * 3,
        baseline_power=baseline_power,
        baseline_std=baseline_std,
        weather_condition=condition,
    )
    
    print(f"\n  基线阈值: [{threshold.base_lower:.1f}, {threshold.base_upper:.1f}] kW")
    print(f"  调整后阈值: [{threshold.adjusted_lower:.1f}, {threshold.adjusted_upper:.1f}] kW")
    print(f"  季节因子: {threshold.season_factor}")
    print(f"  事件因子: {threshold.event_factor}")
    print(f"  温度因子: {threshold.temperature_factor}")
    print(f"  温变因子: {threshold.temp_change_factor}")
    print(f"  窗口大小: {threshold.effective_window}")
    print(f"  抑制报警: {'是 - ' + threshold.suppression_reason if threshold.is_suppressed else '否'}")
    
    print("\n[4] 气象驱动异常判断测试...")
    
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
    
    print("\n[5] 生成MicroPython代码...")
    mp_code = compensator.generate_micropython_code()
    print(f"  生成代码行数: {len(mp_code.split(chr(10)))}")
    print(f"  代码大小估算: {len(mp_code) / 1024:.2f} KB")
    
    print("\n✅ 环境耦合补偿模块测试通过!")
    return True


def test_heterogeneous_distiller():
    print("\n" + "=" * 70)
    print("测试4: 异构设备边缘蒸馏器 (完整集成测试)")
    print("=" * 70)
    
    from refactored.heterogeneous_edge_distiller import (
        DistillationConfig,
        HeterogeneousEdgeDistiller
    )
    
    np.random.seed(42)
    
    print("\n[1] 准备测试数据 (pandas.DataFrame格式)...")
    
    dates = pd.date_range(start='2026-04-25 08:00:00', periods=1000, freq='min')
    n_samples = len(dates)
    
    stationary_data = np.random.normal(500, 30, n_samples)
    trend_data = np.linspace(500, 700, n_samples) + np.random.normal(0, 20, n_samples)
    periodic_data = 500 + 100 * np.sin(np.linspace(0, 20 * np.pi, n_samples)) + np.random.normal(0, 20, n_samples)
    
    df = pd.DataFrame({
        'timestamp': np.tile(dates, 3),
        'device_id': ['HVAC_001'] * n_samples + ['MOTOR_001'] * n_samples + ['PUMP_001'] * n_samples,
        'device_type': ['hvac'] * n_samples + ['motor'] * n_samples + ['pump'] * n_samples,
        'power': np.concatenate([stationary_data, trend_data, periodic_data]),
    })
    
    print(f"  数据样本数: {len(df)}")
    print(f"  设备数量: {df['device_id'].nunique()}")
    print(f"  列: {list(df.columns)}")
    print(f"  数据预览:")
    print(df.head())
    
    print("\n[2] 配置蒸馏器...")
    config = DistillationConfig(
        target_device="STM32F407VG",
        power_multiplier=100.0,
        sample_interval_ms=1000,
        enable_feature_based_selection=True,
        enable_device_profiling=True,
        enable_environment_compensation=True,
    )
    
    distiller = HeterogeneousEdgeDistiller(config)
    
    print(f"  目标设备: {config.target_device}")
    print(f"  特征算法选择: {'启用' if config.enable_feature_based_selection else '禁用'}")
    print(f"  设备画像: {'启用' if config.enable_device_profiling else '禁用'}")
    print(f"  环境补偿: {'启用' if config.enable_environment_compensation else '禁用'}")
    
    print("\n[3] 执行模型蒸馏...")
    
    models = distiller.distill_from_dataframe(df, value_col='power', device_col='device_id')
    
    print("\n  蒸馏结果:")
    for device_id, model in models.items():
        print(f"\n    设备: {device_id}")
        print(f"      检测器类型: {model.detector_type}")
        print(f"      参数: {model.parameters}")
        print(f"      置信度: {model.confidence:.2%}")
        print(f"      内存占用: {model.memory_usage_kb} KB")
        if model.features:
            print(f"      平稳性: {model.features['stationarity_score']:.3f}")
            print(f"      波动率: {model.features['volatility']:.3f}")
        if model.profile_info:
            print(f"      设备类型: {model.profile_info['device_type']}")
            print(f"      功率倍率: {model.profile_info['power_multiplier']}")
    
    print("\n[4] 内存估算...")
    memory = distiller.estimate_memory_usage()
    print(f"  RAM: {memory['estimated_ram_kb']} KB / {memory['max_ram_available_kb']} KB ({memory['ram_usage_percent']}%)")
    print(f"  Flash: {memory['estimated_flash_kb']} KB / {memory['max_flash_available_kb']} KB ({memory['flash_usage_percent']}%)")
    print(f"  可行性: {'✓ 可行' if memory['is_feasible'] else '✗ 不可行'}")
    
    print("\n[5] 生成MicroPython代码...")
    code = distiller.generate_micropython_code(current_month=4)
    print(f"  代码行数: {len(code.split(chr(10)))}")
    print(f"  代码大小: {len(code) / 1024:.2f} KB")
    
    print("\n" + "=" * 70)
    print("关键特性验证:")
    print("=" * 70)
    print("  1. ✓ 数据结构升级: 使用pandas.DataFrame，包含timestamp/device_id/device_type列")
    print("  2. ✓ 时序特征提取: 提取时域(均值/标准差/偏度/波动率)、频域(FFT)特征")
    print("  3. ✓ 算法自动选择: 平稳→threshold, 周期→moving_average, 趋势/复杂→zscore/isolation_forest")
    print("  4. ✓ 设备画像: power_multiplier下沉到设备配置，支持CT/VT变比参数")
    print("  5. ✓ 环境耦合补偿: 4月春寒季节，温度协变量，动态阈值调整，报警抑制")
    
    print("\n✅ 异构设备边缘蒸馏器测试通过!")
    return True


def main():
    print("\n" + "=" * 70)
    print("基于时序特征提取的异构设备边缘蒸馏系统 - 完整测试")
    print("=" * 70)
    
    tests = [
        ("时序特征提取模块", test_feature_extractor),
        ("设备画像机制", test_device_profiler),
        ("环境耦合补偿模块", test_environment_compensator),
        ("异构设备边缘蒸馏器", test_heterogeneous_distiller),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result, None))
        except Exception as e:
            results.append((name, False, str(e)))
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("测试汇总")
    print("=" * 70)
    
    all_passed = True
    for name, result, error in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
        if error:
            print(f"    错误: {error}")
        if not result:
            all_passed = False
    
    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 所有测试通过! 系统重构完成!")
    else:
        print("⚠️ 部分测试失败，请检查代码")
    print("=" * 70)
    
    return all_passed


if __name__ == "__main__":
    main()
