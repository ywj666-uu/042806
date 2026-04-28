#!/usr/bin/env python
"""
智能能耗异常检测基准平台 - 重构版本
核心逻辑外显，工具函数封装，数据与算法的本质交互
"""

import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

from generator.state_machine import DeviceStateMachine, DeviceState, AnomalyType
from generator.physics_rules import PhysicsBasedPowerModel, CascadeManager, CascadeType
from generator.anomaly_recorder import AnomalyRecorder


DEFAULT_DEVICES = [
    {"id": "HVAC_001", "base_power": 500.0, "noise": 0.06, "critical": True},
    {"id": "LIGHTING_001", "base_power": 150.0, "noise": 0.04, "critical": False},
    {"id": "MOTOR_001", "base_power": 800.0, "noise": 0.08, "critical": True},
    {"id": "PUMP_001", "base_power": 300.0, "noise": 0.05, "critical": True},
    {"id": "HVAC_002", "base_power": 450.0, "noise": 0.05, "critical": True},
]

DEFAULT_CASCADES = [
    {"source": "HVAC_001", "target": "HVAC_002", "type": "load_sharing", "delay": 3, "influence": 0.4, "threshold": 1.6},
    {"source": "MOTOR_001", "target": "PUMP_001", "type": "power_dependency", "delay": 5, "influence": 0.3, "threshold": 1.5},
    {"source": "HVAC_001", "target": "MOTOR_001", "type": "thermal_cascade", "delay": 8, "influence": 0.25, "threshold": 1.7},
]


def generate_power_series_vectorized(
    n_steps: int,
    base_power: float,
    noise_level: float = 0.05,
    has_daily_cycle: bool = True,
    cycle_amplitude: float = 0.3,
    random_seed: int = 42,
) -> np.ndarray:
    np.random.seed(random_seed)
    
    steps = np.arange(n_steps)
    
    daily_cycle = np.zeros(n_steps)
    if has_daily_cycle:
        period = 24 * 60 // 5
        daily_cycle = np.sin(2 * np.pi * steps / period) * cycle_amplitude * base_power
    
    noise = np.random.normal(0, noise_level * base_power, n_steps)
    
    power = base_power + daily_cycle + noise
    power = np.maximum(power, base_power * 0.05)
    
    return power


def inject_step_anomalies_vectorized(
    power: np.ndarray,
    n_anomalies: int = 3,
    step_factor: float = 0.1,
    min_duration: int = 20,
    max_duration: int = 100,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    np.random.seed(random_seed)
    n_steps = len(power)
    
    is_anomaly = np.zeros(n_steps, dtype=bool)
    anomaly_info = []
    
    available_starts = np.arange(50, n_steps - max_duration - 50)
    
    for _ in range(n_anomalies):
        if len(available_starts) < 1:
            break
        
        start_idx = np.random.choice(available_starts)
        duration = np.random.randint(min_duration, max_duration)
        end_idx = min(start_idx + duration, n_steps)
        
        is_increase = np.random.random() > 0.5
        factor = step_factor if is_increase else -step_factor
        step_value = power[start_idx] * factor
        
        transition_steps = min(5, duration // 4)
        transition = np.linspace(0, step_value, transition_steps)
        
        power[start_idx:start_idx + transition_steps] += transition
        power[start_idx + transition_steps:end_idx] += step_value
        
        is_anomaly[start_idx:end_idx] = True
        
        anomaly_info.append({
            "type": "step_increase" if is_increase else "step_decrease",
            "start_idx": int(start_idx),
            "end_idx": int(end_idx),
            "step_value": float(step_value),
            "duration": int(end_idx - start_idx),
        })
        
        mask = (available_starts < start_idx - 20) | (available_starts > end_idx + 20)
        available_starts = available_starts[mask]
    
    return power, is_anomaly.astype(int), anomaly_info


def inject_spike_anomalies_vectorized(
    power: np.ndarray,
    n_anomalies: int = 5,
    spike_multiplier: float = 2.5,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    np.random.seed(random_seed)
    n_steps = len(power)
    
    is_anomaly = np.zeros(n_steps, dtype=bool)
    anomaly_info = []
    
    spike_indices = np.random.choice(np.arange(100, n_steps - 100), size=n_anomalies, replace=False)
    
    for idx in spike_indices:
        base_val = power[idx]
        is_positive = np.random.random() > 0.3
        
        if is_positive:
            spike_val = base_val * spike_multiplier + np.random.normal(0, base_val * 0.2)
        else:
            spike_val = base_val * (1 / spike_multiplier)
        
        power[idx] = spike_val
        is_anomaly[idx] = True
        
        anomaly_info.append({
            "type": "spike" if is_positive else "drop",
            "index": int(idx),
            "original_value": float(base_val),
            "spike_value": float(spike_val),
            "multiplier": float(spike_multiplier) if is_positive else float(1/spike_multiplier),
        })
    
    return power, is_anomaly.astype(int), anomaly_info


def generate_device_data_vectorized(
    device_id: str,
    base_power: float,
    n_steps: int,
    noise_level: float = 0.05,
    n_step_anomalies: int = 2,
    n_spike_anomalies: int = 4,
    random_seed: int = 42,
) -> Dict[str, Any]:
    power = generate_power_series_vectorized(
        n_steps=n_steps,
        base_power=base_power,
        noise_level=noise_level,
        random_seed=random_seed,
    )
    
    is_anomaly = np.zeros(n_steps, dtype=int)
    anomaly_details = []
    
    power, step_anomaly, step_info = inject_step_anomalies_vectorized(
        power=power.copy(),
        n_anomalies=n_step_anomalies,
        step_factor=0.8,
        random_seed=random_seed + 100,
    )
    is_anomaly = np.logical_or(is_anomaly, step_anomaly.astype(bool))
    anomaly_details.extend([{"device_id": device_id, **info} for info in step_info])
    
    power, spike_anomaly, spike_info = inject_spike_anomalies_vectorized(
        power=power,
        n_anomalies=n_spike_anomalies,
        random_seed=random_seed + 200,
    )
    is_anomaly = np.logical_or(is_anomaly, spike_anomaly.astype(bool))
    anomaly_details.extend([{"device_id": device_id, **info} for info in spike_info])
    
    return {
        "device_id": device_id,
        "power": power,
        "is_anomaly": is_anomaly.astype(int),
        "anomaly_details": anomaly_details,
        "base_power": base_power,
    }


def generate_all_devices_vectorized(
    devices: List[Dict[str, Any]],
    n_steps: int,
    random_seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    all_data = {}
    
    for i, device in enumerate(devices):
        device_data = generate_device_data_vectorized(
            device_id=device["id"],
            base_power=device["base_power"],
            n_steps=n_steps,
            noise_level=device.get("noise", 0.05),
            n_step_anomalies=2,
            n_spike_anomalies=4,
            random_seed=random_seed + i * 1000,
        )
        all_data[device["id"]] = device_data
    
    return all_data


def build_dataframe_from_vectorized(
    device_data: Dict[str, Dict[str, Any]],
    start_time: datetime,
    interval_minutes: int = 5,
) -> Tuple[pd.DataFrame, np.ndarray]:
    rows = []
    all_is_anomaly = []
    
    for device_id, data in device_data.items():
        power = data["power"]
        is_anomaly = data["is_anomaly"]
        n_steps = len(power)
        
        for step in range(n_steps):
            timestamp = start_time + timedelta(minutes=step * interval_minutes)
            rows.append({
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "device_id": device_id,
                "power": power[step],
                "step": step,
            })
            all_is_anomaly.append(is_anomaly[step])
    
    df = pd.DataFrame(rows)
    ground_truth = np.array(all_is_anomaly, dtype=int)
    
    return df, ground_truth


def detection_isolation_forest(
    power: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_seed: int = 42,
) -> np.ndarray:
    from sklearn.ensemble import IsolationForest
    
    X = power.reshape(-1, 1)
    
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_seed,
    )
    
    predictions = model.fit_predict(X)
    
    is_anomaly = (predictions == -1).astype(int)
    
    return is_anomaly


def detection_zscore(
    power: np.ndarray,
    threshold: float = 3.0,
    window_size: int = 50,
) -> np.ndarray:
    n = len(power)
    is_anomaly = np.zeros(n, dtype=int)
    
    if window_size >= n:
        mean = np.mean(power)
        std = np.std(power)
        std = std if std > 0 else 1e-8
        z_scores = (power - mean) / std
        is_anomaly = (np.abs(z_scores) > threshold).astype(int)
    else:
        for i in range(n):
            start = max(0, i - window_size + 1)
            window = power[start:i + 1]
            
            mean = np.mean(window)
            std = np.std(window)
            std = std if std > 0 else 1e-8
            
            z_score = (power[i] - mean) / std
            if abs(z_score) > threshold:
                is_anomaly[i] = 1
    
    return is_anomaly


def detection_moving_average(
    power: np.ndarray,
    window_size: int = 20,
    std_multiplier: float = 2.0,
) -> np.ndarray:
    n = len(power)
    is_anomaly = np.zeros(n, dtype=int)
    
    if window_size < 2:
        return is_anomaly
    
    cumsum = np.cumsum(np.insert(power, 0, 0))
    moving_mean = (cumsum[window_size:] - cumsum[:-window_size]) / window_size
    
    moving_std = np.zeros(n - window_size + 1)
    for i in range(n - window_size + 1):
        window = power[i:i + window_size]
        moving_std[i] = np.std(window)
    
    moving_std = np.where(moving_std == 0, 1e-8, moving_std)
    
    upper_bound = moving_mean + std_multiplier * moving_std
    lower_bound = moving_mean - std_multiplier * moving_std
    
    for i in range(window_size - 1, n):
        idx = i - window_size + 1
        if idx < len(upper_bound):
            if power[i] > upper_bound[idx] or power[i] < lower_bound[idx]:
                is_anomaly[i] = 1
    
    return is_anomaly


def calculate_metrics_simple(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    
    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)
    tn = np.sum(~y_true & ~y_pred)
    fn = np.sum(y_true & ~y_pred)
    
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def print_metrics_report_simple(metrics: Dict[str, Any], title: str = "Metrics"):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    
    print(f"\nConfusion Matrix:")
    print(f"  TN: {metrics['true_negatives']}  FP: {metrics['false_positives']}")
    print(f"  FN: {metrics['false_negatives']}  TP: {metrics['true_positives']}")
    
    print(f"\nClassification Metrics:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    print("=" * 50)


def visualize_results(
    power: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Detection Results",
    save_path: Optional[str] = None,
    show: bool = True,
):
    try:
        from visualizer import quick_visualize
        return quick_visualize(power, y_true, y_pred, title, save_path)
    except ImportError:
        print("Visualization skipped: matplotlib not available")
        print(f"  True anomalies: {np.sum(y_true)}")
        print(f"  Predicted anomalies: {np.sum(y_pred)}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="智能能耗异常检测基准平台 - 向量优化版",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
核心逻辑：
  1. 向量化生成数据 (NumPy)
  2. 注入多种异常类型
  3. 运行检测算法
  4. 计算评估指标
  5. 可视化展示

使用示例：
  python run_benchmark.py --detector isolation_forest --visualize
  python run_benchmark.py --detector zscore --days 3 --no-save
  python run_benchmark.py --all-detectors --visualize --output ./results
        """
    )
    
    parser.add_argument("--detector", "-d", type=str, default="isolation_forest",
                       choices=["isolation_forest", "zscore", "moving_average"],
                       help="检测算法 (默认: isolation_forest)")
    
    parser.add_argument("--all-detectors", action="store_true",
                       help="运行所有检测器进行对比")
    
    parser.add_argument("--days", type=int, default=7,
                       help="数据持续天数 (默认: 7)")
    
    parser.add_argument("--interval", type=int, default=5,
                       help="采集间隔(分钟) (默认: 5)")
    
    parser.add_argument("--seed", type=int, default=42,
                       help="随机数种子 (默认: 42)")
    
    parser.add_argument("--contamination", type=float, default=0.05,
                       help="Isolation Forest 污染参数 (默认: 0.05)")
    
    parser.add_argument("--zscore-threshold", type=float, default=3.0,
                       help="Z-score 阈值 (默认: 3.0)")
    
    parser.add_argument("--ma-window", type=int, default=20,
                       help="移动平均窗口大小 (默认: 20)")
    
    parser.add_argument("--visualize", "-v", action="store_true",
                       help="启用可视化")
    
    parser.add_argument("--output", "-o", type=str, default="output",
                       help="输出目录 (默认: output)")
    
    parser.add_argument("--no-save", action="store_true",
                       help="不保存结果到文件")
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    print("\n" + "=" * 60)
    print("智能能耗异常检测基准平台")
    print("=" * 60)
    
    print("\n[1/5] 参数配置")
    print(f"  检测算法: {args.detector if not args.all_detectors else '所有检测器'}")
    print(f"  持续天数: {args.days}")
    print(f"  采集间隔: {args.interval} 分钟")
    print(f"  随机种子: {args.seed}")
    
    total_minutes = args.days * 24 * 60
    n_steps = total_minutes // args.interval
    print(f"  总时间步数: {n_steps}")
    
    print("\n[2/5] 向量化生成数据...")
    
    device_data = generate_all_devices_vectorized(
        devices=DEFAULT_DEVICES,
        n_steps=n_steps,
        random_seed=args.seed,
    )
    
    total_anomalies = sum(np.sum(d["is_anomaly"]) for d in device_data.values())
    print(f"  设备数量: {len(device_data)}")
    print(f"  总异常点数: {total_anomalies}")
    print(f"  异常比例: {total_anomalies / (n_steps * len(device_data)):.4%}")
    
    start_time = datetime.now() - timedelta(days=args.days)
    start_time = start_time.replace(hour=0, minute=0, second=0, microsecond=0)
    
    df, _ = build_dataframe_from_vectorized(
        device_data=device_data,
        start_time=start_time,
        interval_minutes=args.interval,
    )
    
    print("\n[3/5] 运行检测算法...")
    
    all_predictions = {}
    all_ground_truth = {}
    all_power = {}
    
    for device_id, data in device_data.items():
        all_ground_truth[device_id] = data["is_anomaly"]
        all_power[device_id] = data["power"]
    
    if args.all_detectors:
        detectors_to_run = ["isolation_forest", "zscore", "moving_average"]
    else:
        detectors_to_run = [args.detector]
    
    all_results = {}
    
    for detector_name in detectors_to_run:
        print(f"\n  运行检测器: {detector_name}...")
        
        combined_y_true = []
        combined_y_pred = []
        
        device_predictions = {}
        
        for device_id, data in device_data.items():
            power = data["power"]
            y_true = data["is_anomaly"]
            
            if detector_name == "isolation_forest":
                y_pred = detection_isolation_forest(
                    power=power,
                    contamination=args.contamination,
                    random_seed=args.seed,
                )
            elif detector_name == "zscore":
                y_pred = detection_zscore(
                    power=power,
                    threshold=args.zscore_threshold,
                )
            elif detector_name == "moving_average":
                y_pred = detection_moving_average(
                    power=power,
                    window_size=args.ma_window,
                )
            else:
                y_pred = np.zeros_like(y_true)
            
            device_predictions[device_id] = y_pred
            combined_y_true.extend(y_true)
            combined_y_pred.extend(y_pred)
            
            device_metrics = calculate_metrics_simple(y_true, y_pred)
            print(f"    {device_id}: F1={device_metrics['f1_score']:.4f}, "
                  f"Precision={device_metrics['precision']:.4f}")
        
        all_predictions[detector_name] = device_predictions
        
        combined_y_true = np.array(combined_y_true)
        combined_y_pred = np.array(combined_y_pred)
        
        overall_metrics = calculate_metrics_simple(combined_y_true, combined_y_pred)
        all_results[detector_name] = {
            "metrics": overall_metrics,
            "device_predictions": device_predictions,
        }
        
        print_metrics_report_simple(overall_metrics, f"{detector_name.upper()} - Overall Results")
    
    if args.all_detectors:
        print("\n" + "=" * 60)
        print("检测器性能对比")
        print("=" * 60)
        
        for detector_name, result in all_results.items():
            metrics = result["metrics"]
            print(f"\n{detector_name.upper()}:")
            print(f"  F1-Score:  {metrics['f1_score']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    
    if args.visualize:
        print("\n[4/5] 生成可视化...")
        
        primary_detector = args.detector if not args.all_detectors else "isolation_forest"
        
        for device_id in list(device_data.keys())[:2]:
            print(f"  绘制设备 {device_id}...")
            
            power = all_power[device_id]
            y_true = all_ground_truth[device_id]
            y_pred = all_predictions[primary_detector][device_id]
            
            save_path = None
            if not args.no_save:
                output_dir = Path(args.output)
                output_dir.mkdir(parents=True, exist_ok=True)
                save_path = output_dir / f"plot_{device_id}_{primary_detector}.png"
            
            visualize_results(
                power=power,
                y_true=y_true,
                y_pred=y_pred,
                title=f"{device_id} - {primary_detector} Detection",
                save_path=str(save_path) if save_path else None,
                show=True,
            )
    
    if not args.no_save:
        print("\n[5/5] 保存结果...")
        
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        csv_path = output_dir / f"energy_data_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"  数据文件: {csv_path}")
        
        results_to_save = {
            "timestamp": timestamp,
            "config": {
                "detector": args.detector,
                "all_detectors": args.all_detectors,
                "days": args.days,
                "interval": args.interval,
                "seed": args.seed,
            },
            "devices": [
                {
                    "device_id": did,
                    "base_power": float(device_data[did]["base_power"]),
                    "n_anomalies": int(np.sum(device_data[did]["is_anomaly"])),
                }
                for did in device_data
            ],
            "results": {
                detector_name: {
                    "metrics": result["metrics"],
                }
                for detector_name, result in all_results.items()
            },
        }
        
        json_path = output_dir / f"benchmark_results_{timestamp}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, indent=2, ensure_ascii=False)
        print(f"  结果文件: {json_path}")
    
    print("\n" + "=" * 60)
    print("基准测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
