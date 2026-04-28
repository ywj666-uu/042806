import argparse
import json
from typing import Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

from generator import (
    AdvancedEnergyDataGenerator,
    DeviceConfig,
    CascadeType,
    AnomalyType,
)
from detectors import (
    IsolationForestDetector,
    ZScoreDetector,
    MovingAverageDetector,
    DetectorFactory,
)
from utils import (
    ClassificationMetrics,
    calculate_metrics,
    aggregate_metrics,
    calculate_per_device_metrics,
    print_metrics_report,
    generate_evaluation_report,
)


DETECTOR_REGISTRY = {
    "isolation_forest": IsolationForestDetector,
    "iforest": IsolationForestDetector,
    "zscore": ZScoreDetector,
    "z-score": ZScoreDetector,
    "moving_average": MovingAverageDetector,
    "ma": MovingAverageDetector,
}


class BenchmarkPipeline:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.generator: Optional[AdvancedEnergyDataGenerator] = None
        self.generated_data: Optional[pd.DataFrame] = None
        self.ground_truth_df: Optional[pd.DataFrame] = None
        self.generation_metadata: Optional[Dict[str, Any]] = None
        
        self.results: Dict[str, Any] = {}
    
    def setup_default_devices(self) -> List[DeviceConfig]:
        devices = [
            DeviceConfig(
                device_id="HVAC_001",
                base_power=500.0,
                noise_level=0.06,
                has_daily_cycle=True,
                cycle_amplitude=0.3,
                is_critical=True,
            ),
            DeviceConfig(
                device_id="LIGHTING_001",
                base_power=150.0,
                noise_level=0.04,
                has_daily_cycle=True,
                cycle_amplitude=0.4,
                is_critical=False,
            ),
            DeviceConfig(
                device_id="MOTOR_001",
                base_power=800.0,
                noise_level=0.08,
                has_daily_cycle=True,
                cycle_amplitude=0.25,
                is_critical=True,
            ),
            DeviceConfig(
                device_id="PUMP_001",
                base_power=300.0,
                noise_level=0.05,
                has_daily_cycle=True,
                cycle_amplitude=0.35,
                is_critical=True,
            ),
            DeviceConfig(
                device_id="HVAC_002",
                base_power=450.0,
                noise_level=0.05,
                has_daily_cycle=True,
                cycle_amplitude=0.3,
                is_critical=True,
            ),
        ]
        return devices
    
    def setup_cascade_connections(self) -> List[Dict[str, Any]]:
        connections = [
            {
                "source": "HVAC_001",
                "target": "HVAC_002",
                "type": "load_sharing",
                "delay": 3,
                "influence": 0.4,
                "threshold": 1.6,
            },
            {
                "source": "MOTOR_001",
                "target": "PUMP_001",
                "type": "power_dependency",
                "delay": 5,
                "influence": 0.3,
                "threshold": 1.5,
            },
            {
                "source": "HVAC_001",
                "target": "MOTOR_001",
                "type": "thermal_cascade",
                "delay": 8,
                "influence": 0.25,
                "threshold": 1.7,
            },
        ]
        return connections
    
    def generate_data(
        self,
        duration_days: int = 7,
        interval_minutes: int = 5,
        devices: List[DeviceConfig] = None,
        connections: List[Dict[str, Any]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        self.generator = AdvancedEnergyDataGenerator(random_seed=self.random_seed)
        
        if devices is None:
            devices = self.setup_default_devices()
        
        for device_config in devices:
            self.generator.add_device(device_config)
        
        if connections is None:
            connections = self.setup_cascade_connections()
        
        self.generator.setup_cascade_connections(connections)
        
        print(f"开始生成数据...")
        print(f"  设备数量: {len(devices)}")
        print(f"  持续天数: {duration_days}")
        print(f"  采集间隔: {interval_minutes} 分钟")
        
        df, metadata = self.generator.generate_data(
            duration_days=duration_days,
            interval_minutes=interval_minutes,
        )
        
        self.generated_data = df
        self.generation_metadata = metadata
        
        self.ground_truth_df = self.generator.get_ground_truth_for_evaluation(df)
        
        stats = metadata["statistics"]
        print(f"\n数据生成完成!")
        print(f"  总数据行数: {len(df)}")
        print(f"  总异常数: {stats['total_anomalies']}")
        print(f"  受影响设备数: {stats['total_devices_affected']}")
        
        print("\n各异常类型统计:")
        for anomaly_type, type_stats in stats["anomaly_types"].items():
            print(f"  {anomaly_type}: {type_stats['count']} 个异常, 影响 {type_stats['devices_affected']} 个设备")
        
        return df, self.ground_truth_df
    
    def run_detection(
        self,
        detector_type: str = "isolation_forest",
        detector_config: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        if self.ground_truth_df is None:
            raise ValueError("请先生成数据或加载数据")
        
        detector_config = detector_config or {}
        
        print(f"\n开始异常检测...")
        print(f"  检测算法: {detector_type}")
        
        devices = self.ground_truth_df["device_id"].unique()
        per_device_results = {}
        all_metrics = []
        
        for device_id in devices:
            device_df = self.ground_truth_df[self.ground_truth_df["device_id"] == device_id].copy()
            
            if detector_type in DETECTOR_REGISTRY:
                detector = DETECTOR_REGISTRY[detector_type](detector_config)
            else:
                detector = DetectorFactory.create(detector_type, detector_config)
            
            power_series = device_df["power"]
            ground_truth = device_df["is_anomaly"].values
            
            evaluation_result = detector.fit_detect(
                power_series
            ) if hasattr(detector, 'fit_detect') else detector.fit(power_series)
            
            eval_result = detector.evaluate(power_series, ground_truth)
            
            metrics = eval_result.get("metrics_object")
            if metrics is None:
                metrics_dict = eval_result.get("metrics", {})
                metrics = ClassificationMetrics(
                    true_positives=metrics_dict.get("true_positives", 0),
                    false_positives=metrics_dict.get("false_positives", 0),
                    true_negatives=metrics_dict.get("true_negatives", 0),
                    false_negatives=metrics_dict.get("false_negatives", 0),
                )
            
            all_metrics.append(metrics)
            
            per_device_results[device_id] = {
                "metrics": metrics.to_dict(),
                "detection_result": detector.last_detection_result,
            }
            
            print(f"  设备 {device_id}: F1={metrics.f1_score:.4f}, "
                  f"Precision={metrics.precision:.4f}, Recall={metrics.recall:.4f}")
        
        overall_metrics = aggregate_metrics(all_metrics)
        
        self.results = {
            "detector_type": detector_type,
            "detector_config": detector_config,
            "overall_metrics": overall_metrics,
            "per_device_results": per_device_results,
            "generation_metadata": self.generation_metadata,
        }
        
        print(f"\n整体检测结果:")
        print_metrics_report(overall_metrics, "Overall Detection Performance")
        
        return self.results
    
    def run_multiple_detectors(
        self,
        detectors: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        all_results = {}
        
        for detector_info in detectors:
            detector_type = detector_info["type"]
            detector_config = detector_info.get("config", {})
            
            print(f"\n{'=' * 60}")
            print(f"运行检测器: {detector_type}")
            print(f"{'=' * 60}")
            
            result = self.run_detection(detector_type, detector_config)
            all_results[detector_type] = result
        
        return all_results
    
    def save_results(
        self,
        output_dir: str = "output",
        save_data: bool = True,
        save_ground_truth: bool = True,
        save_results: bool = True,
    ) -> Dict[str, str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if save_data and self.generated_data is not None:
            data_file = output_path / f"energy_data_{timestamp}.csv"
            self.generated_data.to_csv(data_file, index=False)
            saved_files["data"] = str(data_file)
            print(f"\n数据已保存: {data_file}")
        
        if save_ground_truth and self.generator is not None:
            json_file = output_path / f"ground_truth_{timestamp}.json"
            self.generator.anomaly_recorder.export_to_json(json_file)
            saved_files["ground_truth"] = str(json_file)
            print(f"真值标签已保存: {json_file}")
        
        if save_results and self.results:
            result_file = output_path / f"benchmark_results_{timestamp}.json"
            
            exportable_results = {
                "detector_type": self.results["detector_type"],
                "detector_config": self.results["detector_config"],
                "overall_metrics": self.results["overall_metrics"].to_dict(),
                "per_device_metrics": {
                    device_id: result["metrics"]
                    for device_id, result in self.results["per_device_results"].items()
                },
                "generation_metadata": self.results["generation_metadata"],
                "timestamp": timestamp,
            }
            
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(exportable_results, f, indent=2, ensure_ascii=False)
            
            saved_files["results"] = str(result_file)
            print(f"评估结果已保存: {result_file}")
        
        return saved_files
    
    def load_data(
        self,
        csv_path: str,
        json_path: str = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        print(f"加载数据: {csv_path}")
        self.generated_data = pd.read_csv(csv_path)
        
        if json_path is None:
            json_path = Path(csv_path).with_suffix(".json")
        
        if Path(json_path).exists():
            print(f"加载真值标签: {json_path}")
            
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            ground_truth_by_step = json_data.get("ground_truth_by_step", {})
            self.ground_truth_df = self.generated_data.copy()
            
            def get_anomaly_label(row):
                step = str(int(row["step"]))
                device_id = row["device_id"]
                
                if step in ground_truth_by_step:
                    if device_id in ground_truth_by_step[step]:
                        return 1
                return 0
            
            self.ground_truth_df["is_anomaly"] = self.ground_truth_df.apply(
                get_anomaly_label, axis=1
            )
            
            self.generation_metadata = {
                "statistics": json_data.get("statistics", {}),
            }
        else:
            print(f"警告: 未找到真值标签文件: {json_path}")
            self.ground_truth_df = self.generated_data.copy()
            self.ground_truth_df["is_anomaly"] = 0
        
        return self.generated_data, self.ground_truth_df


def main():
    parser = argparse.ArgumentParser(
        description='智能能耗异常检测基准平台 - 完整流水线',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 生成数据并使用 Isolation Forest 检测
  python benchmark_pipeline.py --generate --detector isolation_forest
  
  # 生成数据并运行所有检测器对比
  python benchmark_pipeline.py --generate --all-detectors
  
  # 加载已有数据进行检测
  python benchmark_pipeline.py --load ./output/energy_data.csv --detector zscore
  
  # 自定义参数
  python benchmark_pipeline.py --generate --days 14 --interval 10 --detector isolation_forest
        '''
    )
    
    parser.add_argument(
        '--generate', '-g',
        action='store_true',
        help='生成新的测试数据'
    )
    
    parser.add_argument(
        '--load', '-l',
        type=str,
        help='加载已有数据文件 (CSV路径)'
    )
    
    parser.add_argument(
        '--detector', '-d',
        type=str,
        default='isolation_forest',
        choices=['isolation_forest', 'zscore', 'moving_average'],
        help='检测算法 (默认: isolation_forest)'
    )
    
    parser.add_argument(
        '--all-detectors',
        action='store_true',
        help='运行所有检测器进行对比'
    )
    
    parser.add_argument(
        '--days',
        type=int,
        default=7,
        help='数据持续天数 (默认: 7)'
    )
    
    parser.add_argument(
        '--interval',
        type=int,
        default=5,
        help='数据采集间隔(分钟) (默认: 5)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机数种子 (默认: 42)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output',
        help='输出目录 (默认: output)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='不保存结果到文件'
    )
    
    parser.add_argument(
        '--contamination',
        type=float,
        default=0.05,
        help='Isolation Forest 污染参数 (默认: 0.05)'
    )
    
    parser.add_argument(
        '--zscore-threshold',
        type=float,
        default=3.0,
        help='Z-score 阈值 (默认: 3.0)'
    )
    
    parser.add_argument(
        '--ma-window',
        type=int,
        default=20,
        help='移动平均窗口大小 (默认: 20)'
    )
    
    args = parser.parse_args()
    
    if not args.generate and not args.load:
        parser.error("请指定 --generate 或 --load 参数")
    
    print("\n" + "=" * 60)
    print("智能能耗异常检测基准平台")
    print("=" * 60)
    
    pipeline = BenchmarkPipeline(random_seed=args.seed)
    
    if args.generate:
        pipeline.generate_data(
            duration_days=args.days,
            interval_minutes=args.interval,
        )
    elif args.load:
        pipeline.load_data(args.load)
    
    if args.all_detectors:
        detectors = [
            {
                "type": "isolation_forest",
                "config": {"contamination": args.contamination}
            },
            {
                "type": "zscore",
                "config": {"threshold": args.zscore_threshold}
            },
            {
                "type": "moving_average",
                "config": {
                    "window_size": args.ma_window,
                    "std_multiplier": 2.0
                }
            },
        ]
        
        all_results = pipeline.run_multiple_detectors(detectors)
        
        print("\n" + "=" * 60)
        print("检测器性能对比")
        print("=" * 60)
        
        for detector_type, result in all_results.items():
            metrics = result["overall_metrics"]
            print(f"\n{detector_type.upper()}:")
            print(f"  F1-Score:  {metrics.f1_score:.4f}")
            print(f"  Precision: {metrics.precision:.4f}")
            print(f"  Recall:    {metrics.recall:.4f}")
            print(f"  Accuracy:  {metrics.accuracy:.4f}")
    
    else:
        detector_config = {}
        if args.detector == "isolation_forest":
            detector_config = {"contamination": args.contamination}
        elif args.detector == "zscore":
            detector_config = {"threshold": args.zscore_threshold}
        elif args.detector == "moving_average":
            detector_config = {
                "window_size": args.ma_window,
                "std_multiplier": 2.0
            }
        
        pipeline.run_detection(args.detector, detector_config)
    
    if not args.no_save:
        pipeline.save_results(output_dir=args.output)
    
    print("\n" + "=" * 60)
    print("基准测试完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
