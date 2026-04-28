import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List
import argparse
import os

from utils.config import config
from utils.data_loader import DataLoader
from utils.notifier import AlertManager
from detectors import DetectorFactory, BaseDetector


class EnergyMonitor:
    def __init__(self, config_path: Optional[str] = None):
        config.load(config_path)
        
        self.data_config = config.data
        self.detection_config = config.anomaly_detection
        
        self.default_method = self.detection_config.get('default_method', 'zscore')
        
        self.data_loader = DataLoader(config_path)
        self.alert_manager = AlertManager(config_path)
        
        self._detectors: Dict[str, BaseDetector] = {}
        self._device_data: Dict[str, pd.Series] = {}
    
    def create_detector(self, method: Optional[str] = None) -> BaseDetector:
        detection_method = method or self.default_method
        
        method_config = self.detection_config.get(detection_method.replace('-', '_'), {})
        
        return DetectorFactory.create(detection_method, method_config)
    
    def load_data(self, csv_path: Optional[str] = None) -> pd.DataFrame:
        return self.data_loader.load_data(csv_path)
    
    def train_detector(self, device_id: str, method: Optional[str] = None) -> BaseDetector:
        device_data = self.data_loader.get_device_data(device_id)
        power_series = device_data.set_index(
            self.data_config.get('timestamp_col', 'timestamp')
        )[self.data_config.get('power_col', 'power')]
        
        self._device_data[device_id] = power_series
        
        detector = self.create_detector(method)
        detector.fit(power_series)
        
        self._detectors[device_id] = detector
        return detector
    
    def detect_anomalies(self, device_id: str) -> pd.DataFrame:
        if device_id not in self._detectors:
            raise ValueError(f"设备 {device_id} 未训练检测器，请先调用 train_detector()")
        
        detector = self._detectors[device_id]
        data = self._device_data[device_id]
        
        result = detector.detect(data)
        return result
    
    def detect_and_alert(self, device_id: str) -> Dict[str, Any]:
        detection_result = self.detect_anomalies(device_id)
        anomalies = detection_result[detection_result['is_anomaly']]
        
        alert_count = 0
        if not anomalies.empty:
            alert_count = self.alert_manager.alert_batch(anomalies, device_id)
        
        return {
            'device_id': device_id,
            'total_data_points': len(detection_result),
            'anomaly_count': len(anomalies),
            'alert_count': alert_count,
            'anomalies': anomalies
        }
    
    def run_batch_analysis(self, method: Optional[str] = None) -> Dict[str, Any]:
        devices = self.data_loader.get_all_devices()
        
        results = {
            'devices': {},
            'summary': {
                'total_devices': len(devices),
                'total_anomalies': 0,
                'total_alerts': 0
            }
        }
        
        for device_id in devices:
            self.train_detector(device_id, method)
            device_result = self.detect_and_alert(device_id)
            
            results['devices'][device_id] = {
                'anomaly_count': device_result['anomaly_count'],
                'alert_count': device_result['alert_count']
            }
            
            results['summary']['total_anomalies'] += device_result['anomaly_count']
            results['summary']['total_alerts'] += device_result['alert_count']
        
        return results
    
    def run_streaming(self, chunk_size: int = 10, interval: Optional[float] = None,
                       method: Optional[str] = None) -> None:
        devices = self.data_loader.get_all_devices()
        
        for device_id in devices:
            try:
                self.train_detector(device_id, method)
            except Exception as e:
                print(f"设备 {device_id} 初始训练失败: {e}")
        
        print(f"开始实时数据流监测... 设备数量: {len(devices)}")
        
        for chunk in self.data_loader.stream_data(chunk_size=chunk_size, interval=interval):
            timestamp_col = self.data_config.get('timestamp_col', 'timestamp')
            device_col = self.data_config.get('device_col', 'device_id')
            power_col = self.data_config.get('power_col', 'power')
            
            for device_id in chunk[device_col].unique():
                device_chunk = chunk[chunk[device_col] == device_id]
                
                if device_id not in self._detectors:
                    try:
                        self.train_detector(device_id, method)
                    except Exception as e:
                        print(f"设备 {device_id} 训练失败: {e}")
                        continue
                
                detector = self._detectors[device_id]
                
                device_chunk = device_chunk.set_index(timestamp_col)
                power_series = device_chunk[power_col]
                
                try:
                    detection_result = detector.detect(power_series)
                    anomalies = detection_result[detection_result['is_anomaly']]
                    
                    if not anomalies.empty:
                        self.alert_manager.alert_batch(anomalies, device_id)
                        
                except Exception as e:
                    print(f"设备 {device_id} 检测失败: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='智能能耗预警系统 - 基于时间序列的异常检测',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 批量分析模式
  python energy_monitor.py --mode batch
  
  # 数据流模式
  python energy_monitor.py --mode stream
  
  # 指定检测方法
  python energy_monitor.py --mode batch --method isolation_forest
  
  # 指定数据文件
  python energy_monitor.py --mode batch --data ./data/my_energy_data.csv
        '''
    )
    
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config.yaml',
        help='配置文件路径 (默认: config.yaml)'
    )
    
    parser.add_argument(
        '--data', '-d',
        type=str,
        help='能耗数据CSV文件路径 (覆盖配置文件中的设置)'
    )
    
    parser.add_argument(
        '--mode', '-m',
        type=str,
        choices=['batch', 'stream'],
        default='batch',
        help='运行模式: batch (批量分析) 或 stream (数据流模式) (默认: batch)'
    )
    
    parser.add_argument(
        '--method',
        type=str,
        choices=['zscore', 'moving_average', 'isolation_forest'],
        help='异常检测方法 (默认使用配置文件中的设置)'
    )
    
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=10,
        help='数据流模式下的块大小 (默认: 10)'
    )
    
    parser.add_argument(
        '--interval',
        type=float,
        help='数据流模式下的读取间隔(秒) (覆盖配置文件中的设置)'
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"警告: 配置文件 '{args.config}' 不存在，将使用默认配置")
    
    monitor = EnergyMonitor(args.config)
    
    data_path = args.data or config.data.get('csv_path')
    print(f"加载数据: {data_path}")
    monitor.load_data(data_path)
    
    print(f"检测方法: {args.method or monitor.default_method}")
    print(f"运行模式: {args.mode}")
    
    if args.mode == 'batch':
        print("\n开始批量分析...")
        results = monitor.run_batch_analysis(args.method)
        
        print("\n" + "=" * 50)
        print("分析结果汇总:")
        print("=" * 50)
        print(f"总设备数: {results['summary']['total_devices']}")
        print(f"总异常数: {results['summary']['total_anomalies']}")
        print(f"总预警数: {results['summary']['total_alerts']}")
        print("\n各设备详情:")
        for device_id, info in results['devices'].items():
            print(f"  设备 {device_id}: 异常 {info['anomaly_count']} 个, 预警 {info['alert_count']} 次")
    
    else:
        print("\n开始实时数据流监测 (按 Ctrl+C 停止)...")
        try:
            monitor.run_streaming(
                chunk_size=args.chunk_size,
                interval=args.interval,
                method=args.method
            )
        except KeyboardInterrupt:
            print("\n监测已停止")
            print(f"总预警次数: {monitor.alert_manager.get_alert_count()}")


if __name__ == '__main__':
    main()
