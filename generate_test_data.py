import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any
import argparse
import os


class EnergyDataGenerator:
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
    
    def generate_normal_pattern(self, start_time: datetime, duration_hours: float,
                                 base_power: float, noise_level: float,
                                 interval_minutes: int = 5) -> pd.DataFrame:
        total_minutes = int(duration_hours * 60)
        num_points = total_minutes // interval_minutes
        
        timestamps = [start_time + timedelta(minutes=i * interval_minutes) 
                      for i in range(num_points)]
        
        time_indices = np.arange(num_points)
        
        daily_cycle = np.sin(2 * np.pi * time_indices / (24 * 60 / interval_minutes)) * base_power * 0.3
        
        noise = np.random.normal(0, noise_level, num_points)
        
        power = base_power + daily_cycle + noise
        power = np.maximum(power, base_power * 0.1)
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'power': power
        })
    
    def add_spike_anomaly(self, df: pd.DataFrame, num_spikes: int = 5,
                           spike_multiplier: float = 3.0) -> pd.DataFrame:
        if len(df) < 10:
            return df
        
        df = df.copy()
        base_power = df['power'].mean()
        
        spike_indices = np.random.choice(
            range(10, len(df) - 10),
            size=min(num_spikes, len(df) - 20),
            replace=False
        )
        
        for idx in spike_indices:
            spike_value = base_power * spike_multiplier + np.random.normal(0, base_power * 0.5)
            df.loc[idx, 'power'] = spike_value
        
        return df
    
    def add_drop_anomaly(self, df: pd.DataFrame, num_drops: int = 3,
                          duration_points: int = 6) -> pd.DataFrame:
        if len(df) < duration_points + 20:
            return df
        
        df = df.copy()
        base_power = df['power'].mean()
        
        start_indices = np.random.choice(
            range(10, len(df) - duration_points - 10),
            size=min(num_drops, (len(df) - duration_points - 20)),
            replace=False
        )
        
        for start_idx in start_indices:
            drop_value = base_power * 0.1
            for i in range(duration_points):
                if start_idx + i < len(df):
                    df.loc[start_idx + i, 'power'] = drop_value
        
        return df
    
    def add_gradual_change_anomaly(self, df: pd.DataFrame, num_changes: int = 2,
                                    duration_hours: float = 2.0,
                                    interval_minutes: int = 5) -> pd.DataFrame:
        points_per_hour = 60 // interval_minutes
        duration_points = int(duration_hours * points_per_hour)
        
        if len(df) < duration_points + 20:
            return df
        
        df = df.copy()
        base_power = df['power'].mean()
        
        start_indices = np.random.choice(
            range(10, len(df) - duration_points - 10),
            size=min(num_changes, (len(df) - duration_points - 20)),
            replace=False
        )
        
        for start_idx in start_indices:
            increase = np.random.choice([True, False])
            change_factor = 1.8 if increase else 0.4
            
            for i in range(duration_points):
                progress = i / duration_points
                factor = 1 + (change_factor - 1) * progress
                
                if start_idx + i < len(df):
                    df.loc[start_idx + i, 'power'] *= factor
        
        return df
    
    def generate_device_data(self, device_id: str, start_time: datetime,
                             duration_days: int = 7, base_power: float = 100.0,
                             noise_level: float = 10.0,
                             interval_minutes: int = 5,
                             add_anomalies: bool = True) -> pd.DataFrame:
        duration_hours = duration_days * 24
        
        df = self.generate_normal_pattern(
            start_time=start_time,
            duration_hours=duration_hours,
            base_power=base_power,
            noise_level=noise_level,
            interval_minutes=interval_minutes
        )
        
        df['device_id'] = device_id
        
        if add_anomalies:
            df = self.add_spike_anomaly(df, num_spikes=5, spike_multiplier=2.5)
            df = self.add_drop_anomaly(df, num_drops=3, duration_points=6)
            df = self.add_gradual_change_anomaly(
                df, num_changes=2, duration_hours=3.0, interval_minutes=interval_minutes
            )
        
        return df
    
    def generate_multi_device_data(self, devices: List[Dict[str, Any]],
                                    start_time: datetime = None,
                                    duration_days: int = 7,
                                    interval_minutes: int = 5,
                                    add_anomalies: bool = True) -> pd.DataFrame:
        if start_time is None:
            start_time = datetime.now() - timedelta(days=duration_days)
            start_time = start_time.replace(hour=0, minute=0, second=0, microsecond=0)
        
        all_data = []
        
        for device_config in devices:
            device_data = self.generate_device_data(
                device_id=device_config['id'],
                start_time=start_time,
                duration_days=duration_days,
                base_power=device_config.get('base_power', 100.0),
                noise_level=device_config.get('noise_level', 10.0),
                interval_minutes=interval_minutes,
                add_anomalies=device_config.get('add_anomalies', add_anomalies)
            )
            all_data.append(device_data)
        
        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values(['timestamp', 'device_id'])
        
        combined['timestamp'] = combined['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        cols = ['timestamp', 'device_id', 'power']
        combined = combined[cols]
        
        return combined


def main():
    parser = argparse.ArgumentParser(
        description='生成模拟能耗测试数据',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='data/energy_data.csv',
        help='输出CSV文件路径 (默认: data/energy_data.csv)'
    )
    
    parser.add_argument(
        '--days', '-d',
        type=int,
        default=7,
        help='数据持续天数 (默认: 7)'
    )
    
    parser.add_argument(
        '--interval', '-i',
        type=int,
        default=5,
        help='数据采集间隔(分钟) (默认: 5)'
    )
    
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=42,
        help='随机数种子 (默认: 42)'
    )
    
    parser.add_argument(
        '--no-anomalies',
        action='store_true',
        help='不添加异常数据 (默认: 添加异常)'
    )
    
    args = parser.parse_args()
    
    devices = [
        {'id': 'HVAC_001', 'base_power': 500.0, 'noise_level': 30.0},
        {'id': 'LIGHTING_001', 'base_power': 150.0, 'noise_level': 10.0},
        {'id': 'MOTOR_001', 'base_power': 800.0, 'noise_level': 50.0},
        {'id': 'PUMP_001', 'base_power': 300.0, 'noise_level': 20.0},
        {'id': 'HVAC_002', 'base_power': 450.0, 'noise_level': 25.0},
    ]
    
    print(f"生成模拟能耗数据...")
    print(f"  设备数量: {len(devices)}")
    print(f"  持续天数: {args.days}")
    print(f"  采集间隔: {args.interval} 分钟")
    print(f"  添加异常: {not args.no_anomalies}")
    
    generator = EnergyDataGenerator(random_seed=args.seed)
    
    data = generator.generate_multi_device_data(
        devices=devices,
        duration_days=args.days,
        interval_minutes=args.interval,
        add_anomalies=not args.no_anomalies
    )
    
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    data.to_csv(args.output, index=False)
    
    print(f"\n数据生成完成!")
    print(f"  输出文件: {args.output}")
    print(f"  总数据行数: {len(data)}")
    print(f"  时间范围: {data['timestamp'].min()} 至 {data['timestamp'].max()}")
    print("\n各设备数据量:")
    for device_id, count in data['device_id'].value_counts().sort_index().items():
        print(f"  {device_id}: {count} 条记录")


if __name__ == '__main__':
    main()
