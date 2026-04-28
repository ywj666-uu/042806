import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path


@dataclass
class LightweightDetector:
    name: str
    detector_type: str
    memory_usage_kb: float
    parameters: Dict[str, Any]
    code_template: str
    
    def estimate_memory(self) -> float:
        return self.memory_usage_kb


@dataclass
class EdgeDeviceConfig:
    device_name: str
    mcu_type: str
    flash_size_kb: int
    ram_size_kb: int
    supported_features: List[str] = field(default_factory=list)
    max_detectors: int = 5


STM32_DEVICE_PROFILES = {
    "STM32F103C8T6": EdgeDeviceConfig(
        device_name="Blue Pill",
        mcu_type="STM32F103C8T6",
        flash_size_kb=64,
        ram_size_kb=20,
        supported_features=["zscore", "moving_average", "threshold"],
        max_detectors=3,
    ),
    "STM32F407VG": EdgeDeviceConfig(
        device_name="STM32F4 Discovery",
        mcu_type="STM32F407VG",
        flash_size_kb=1024,
        ram_size_kb=192,
        supported_features=["zscore", "moving_average", "threshold", "lightweight_iforest"],
        max_detectors=8,
    ),
    "ESP32": EdgeDeviceConfig(
        device_name="ESP32",
        mcu_type="ESP32",
        flash_size_kb=4096,
        ram_size_kb=520,
        supported_features=["zscore", "moving_average", "threshold", "lightweight_iforest"],
        max_detectors=10,
    ),
    "RP2040": EdgeDeviceConfig(
        device_name="Raspberry Pi Pico",
        mcu_type="RP2040",
        flash_size_kb=2048,
        ram_size_kb=264,
        supported_features=["zscore", "moving_average", "threshold"],
        max_detectors=6,
    ),
}


LIGHTWEIGHT_DETECTOR_TEMPLATES = {
    "zscore": {
        "name": "Z-score 异常检测器",
        "detector_type": "zscore",
        "memory_usage_kb": 2.5,
        "description": "基于Z-score的轻量级异常检测",
        "complexity": "O(1) per sample",
    },
    "moving_average": {
        "name": "移动平均检测器",
        "detector_type": "moving_average",
        "memory_usage_kb": 3.0,
        "description": "基于移动平均和标准差的异常检测",
        "complexity": "O(1) per sample",
    },
    "threshold": {
        "name": "简单阈值检测器",
        "detector_type": "threshold",
        "memory_usage_kb": 1.0,
        "description": "基于固定上下阈值的异常检测",
        "complexity": "O(1) per sample",
    },
    "lightweight_iforest": {
        "name": "轻量级孤立森林",
        "detector_type": "lightweight_iforest",
        "memory_usage_kb": 8.0,
        "description": "预训练简化版孤立森林",
        "complexity": "O(n_trees) per sample",
    },
}


MICROPYTHON_ZSCORE_TEMPLATE = """
class ZScoreDetector:
    def __init__(self, window_size=50, threshold=3.0):
        self.window_size = window_size
        self.threshold = threshold
        self.values = []
        self.mean = 0.0
        self.var = 0.0
        self.count = 0
        
    def update(self, value):
        self.values.append(value)
        if len(self.values) > self.window_size:
            old_val = self.values.pop(0)
            self._update_incremental(value, old_val)
        else:
            self._update_batch(value)
        
        return self._is_anomaly(value)
    
    def _update_incremental(self, new_val, old_val):
        delta = new_val - old_val
        n = self.window_size
        
        old_mean = self.mean
        self.mean = old_mean + delta / n
        
        delta2 = new_val - self.mean
        delta3 = old_val - old_mean
        self.var = self.var + (delta2 * delta2 - delta3 * delta3) / (n - 1)
        self.var = max(self.var, 1e-8)
    
    def _update_batch(self, value):
        n = len(self.values)
        if n == 1:
            self.mean = value
            self.var = 0.0
        else:
            delta = value - self.mean
            self.mean += delta / n
            delta2 = value - self.mean
            self.var = ((n - 2) * self.var + delta * delta2) / (n - 1)
            self.var = max(self.var, 1e-8)
        
        self.count = n
    
    def _is_anomaly(self, value):
        if len(self.values) < self.window_size // 2:
            return False
        
        std = self.var ** 0.5
        if std < 1e-8:
            return False
        
        z_score = abs(value - self.mean) / std
        return z_score > self.threshold
    
    def get_stats(self):
        return {
            'mean': self.mean,
            'std': self.var ** 0.5,
            'window_used': len(self.values),
        }
"""


MICROPYTHON_MA_TEMPLATE = """
class MADetector:
    def __init__(self, window_size=20, std_multiplier=2.0):
        self.window_size = window_size
        self.std_multiplier = std_multiplier
        self.values = []
        self.sum_values = 0.0
        self.sum_squares = 0.0
        
    def update(self, value):
        self.values.append(value)
        self.sum_values += value
        self.sum_squares += value * value
        
        if len(self.values) > self.window_size:
            old_val = self.values.pop(0)
            self.sum_values -= old_val
            self.sum_squares -= old_val * old_val
        
        return self._is_anomaly(value)
    
    def _is_anomaly(self, value):
        n = len(self.values)
        if n < self.window_size // 2:
            return False
        
        mean = self.sum_values / n
        var = (self.sum_squares / n) - (mean * mean)
        var = max(var, 1e-8)
        std = var ** 0.5
        
        upper = mean + self.std_multiplier * std
        lower = mean - self.std_multiplier * std
        
        return value > upper or value < lower
    
    def get_bounds(self):
        n = len(self.values)
        if n == 0:
            return (0, 0)
        
        mean = self.sum_values / n
        var = (self.sum_squares / n) - (mean * mean)
        var = max(var, 1e-8)
        std = var ** 0.5
        
        upper = mean + self.std_multiplier * std
        lower = mean - self.std_multiplier * std
        
        return (lower, upper)
"""


MICROPYTHON_THRESHOLD_TEMPLATE = """
class ThresholdDetector:
    def __init__(self, lower_bound=None, upper_bound=None):
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        
    def update(self, value):
        return self._is_anomaly(value)
    
    def _is_anomaly(self, value):
        if self.lower_bound is not None and value < self.lower_bound:
            return True
        if self.upper_bound is not None and value > self.upper_bound:
            return True
        return False
    
    def set_bounds(self, lower, upper):
        self.lower_bound = lower
        self.upper_bound = upper
"""


MICROPYTHON_LW_IFOREST_TEMPLATE = """
class MiniIsolationTree:
    def __init__(self, split_point, left_child, right_child):
        self.split_point = split_point
        self.left = left_child
        self.right = right_child
        self.depth = 0
    
    def path_length(self, value, current_depth=0):
        if self.left is None and self.right is None:
            return current_depth
        
        if value < self.split_point:
            return self.left.path_length(value, current_depth + 1)
        else:
            return self.right.path_length(value, current_depth + 1)


class LightweightIsolationForest:
    def __init__(self, trees=None, max_samples=256):
        self.trees = trees or []
        self.max_samples = max_samples
        self.c = self._compute_c(max_samples)
        
    def _compute_c(self, n):
        if n <= 1:
            return 0.0
        import math
        return 2 * (math.log(n - 1) + 0.5772156649) - (2 * (n - 1) / n)
    
    def predict(self, value):
        if not self.trees:
            return 0.0
        
        total_depth = 0.0
        for tree in self.trees:
            total_depth += tree.path_length(value, 0)
        
        avg_depth = total_depth / len(self.trees)
        score = 2.0 ** (-avg_depth / self.c)
        
        return score
    
    def is_anomaly(self, value, threshold=0.5):
        return self.predict(value) > threshold


def build_pretrained_tree(split_points, depth=0, max_depth=8):
    if depth >= max_depth or not split_points:
        return MiniIsolationTree(0, None, None)
    
    mid = len(split_points) // 2
    split_point = split_points[mid]
    
    left = build_pretrained_tree(split_points[:mid], depth + 1, max_depth)
    right = build_pretrained_tree(split_points[mid+1:], depth + 1, max_depth)
    
    tree = MiniIsolationTree(split_point, left, right)
    tree.depth = depth
    
    return tree
"""


MICROPYTHON_MAIN_TEMPLATE = """
from machine import Pin, ADC
import time

{detector_imports}

{detector_inits}

led = Pin(2, Pin.OUT)
adc = ADC(Pin(34))
adc.atten(ADC.ATTN_11DB)

alert_count = 0
last_alert_time = 0
MIN_ALERT_INTERVAL = 5000

def read_power():
    raw = adc.read()
    voltage = (raw * 3.3) / 4095
    power = voltage * {power_multiplier}
    return power

def send_alert(device_id, value):
    global alert_count, last_alert_time
    current_time = time.ticks_ms()
    
    if time.ticks_diff(current_time, last_alert_time) < MIN_ALERT_INTERVAL:
        return
    
    alert_count += 1
    last_alert_time = current_time
    
    led.on()
    time.sleep_ms(200)
    led.off()
    
    print("[ALERT] Device: {{}}, Value: {{:.2f}}, Count: {{}}".format(
        device_id, value, alert_count
    ))

print("Edge Anomaly Detector Running...")
print("Detectors configured: {detector_names}")

sample_count = 0

while True:
    power_value = read_power()
    sample_count += 1
    
    {detection_logic}
    
    if sample_count % 100 == 0:
        print("Samples: {{}}, Alerts: {{}}".format(sample_count, alert_count))
    
    time.sleep_ms({sample_interval})
"""


class ModelDistiller:
    def __init__(self):
        self.trained_params: Dict[str, Any] = {}
    
    def distill_zscore(self,
                        training_data: np.ndarray,
                        target_fpr: float = 0.01,
                        window_size_range: Tuple[int, int] = (20, 100)) -> Dict[str, Any]:
        n_samples = len(training_data)
        
        best_params = {
            'window_size': 50,
            'threshold': 3.0,
        }
        
        best_score = float('inf')
        
        for window_size in range(window_size_range[0], window_size_range[1] + 1, 10):
            for threshold in [2.0, 2.5, 3.0, 3.5, 4.0]:
                fp_count = 0
                
                for i in range(window_size, n_samples):
                    window = training_data[i-window_size:i]
                    mean = np.mean(window)
                    std = np.std(window, ddof=0)
                    std = max(std, 1e-8)
                    
                    z_score = abs(training_data[i] - mean) / std
                    if z_score > threshold:
                        fp_count += 1
                
                fpr = fp_count / (n_samples - window_size)
                
                if fpr <= target_fpr:
                    if threshold < best_params['threshold']:
                        best_params = {
                            'window_size': window_size,
                            'threshold': threshold,
                        }
                        best_score = fpr
        
        return {
            'detector_type': 'zscore',
            'parameters': best_params,
            'estimated_fpr': best_score,
            'memory_usage_kb': 2.5,
        }
    
    def distill_moving_average(self,
                                training_data: np.ndarray,
                                target_fpr: float = 0.01,
                                window_size_range: Tuple[int, int] = (10, 50)) -> Dict[str, Any]:
        n_samples = len(training_data)
        
        best_params = {
            'window_size': 20,
            'std_multiplier': 2.0,
        }
        
        best_score = float('inf')
        
        for window_size in range(window_size_range[0], window_size_range[1] + 1, 5):
            for multiplier in [1.5, 2.0, 2.5, 3.0]:
                cumsum = np.cumsum(np.insert(training_data, 0, 0))
                cumsum2 = np.cumsum(np.insert(training_data ** 2, 0, 0))
                
                ma = (cumsum[window_size:-1] - cumsum[:-(window_size + 1)]) / window_size
                var = (cumsum2[window_size:-1] - cumsum2[:-(window_size + 1)]) / window_size - ma ** 2
                var = np.maximum(var, 1e-8)
                std = np.sqrt(var)
                
                upper = ma + multiplier * std
                lower = ma - multiplier * std
                
                test_data = training_data[window_size:]
                fp_mask = (test_data > upper) | (test_data < lower)
                fpr = np.sum(fp_mask) / len(test_data)
                
                if fpr <= target_fpr:
                    if multiplier < best_params['std_multiplier']:
                        best_params = {
                            'window_size': window_size,
                            'std_multiplier': multiplier,
                        }
                        best_score = fpr
        
        return {
            'detector_type': 'moving_average',
            'parameters': best_params,
            'estimated_fpr': best_score,
            'memory_usage_kb': 3.0,
        }
    
    def distill_threshold(self,
                           training_data: np.ndarray,
                           percentile_range: Tuple[float, float] = (1.0, 99.0)) -> Dict[str, Any]:
        lower_bound = np.percentile(training_data, percentile_range[0])
        upper_bound = np.percentile(training_data, percentile_range[1])
        
        margin = (upper_bound - lower_bound) * 0.1
        lower_bound -= margin
        upper_bound += margin
        
        return {
            'detector_type': 'threshold',
            'parameters': {
                'lower_bound': float(lower_bound),
                'upper_bound': float(upper_bound),
            },
            'estimated_coverage': percentile_range[1] - percentile_range[0],
            'memory_usage_kb': 1.0,
        }
    
    def distill_lightweight_iforest(self,
                                      training_data: np.ndarray,
                                      n_trees: int = 10,
                                      max_depth: int = 8) -> Dict[str, Any]:
        trees_data = []
        
        for _ in range(n_trees):
            sample_size = min(256, len(training_data))
            sample_indices = np.random.choice(len(training_data), sample_size, replace=False)
            sample = training_data[sample_indices]
            
            sorted_sample = np.sort(sample)
            
            split_indices = np.linspace(0, len(sorted_sample) - 1, 2 ** max_depth - 1, dtype=int)
            split_points = sorted_sample[split_indices].tolist()
            
            trees_data.append({
                'split_points': split_points,
                'max_depth': max_depth,
            })
        
        return {
            'detector_type': 'lightweight_iforest',
            'parameters': {
                'n_trees': n_trees,
                'trees_data': trees_data,
                'max_samples': 256,
                'threshold': 0.5,
            },
            'memory_usage_kb': 8.0 + (n_trees * 0.5),
        }


class EdgeDeployer:
    def __init__(self, device_profile: Optional[EdgeDeviceConfig] = None):
        self.device_profile = device_profile or STM32_DEVICE_PROFILES["STM32F103C8T6"]
        self.distiller = ModelDistiller()
        self.generated_code: Dict[str, str] = {}
    
    def train_and_distill(self,
                           training_data: Dict[str, np.ndarray],
                           detector_types: List[str],
                           target_fpr: float = 0.01) -> Dict[str, Any]:
        distilled_models = {}
        
        for device_id, data in training_data.items():
            device_models = {}
            
            for detector_type in detector_types:
                if detector_type not in self.device_profile.supported_features:
                    print(f"Warning: {detector_type} not supported on {self.device_profile.mcu_type}")
                    continue
                
                if detector_type == 'zscore':
                    params = self.distiller.distill_zscore(data, target_fpr)
                elif detector_type == 'moving_average':
                    params = self.distiller.distill_moving_average(data, target_fpr)
                elif detector_type == 'threshold':
                    params = self.distiller.distill_threshold(data)
                elif detector_type == 'lightweight_iforest':
                    params = self.distiller.distill_lightweight_iforest(data)
                else:
                    continue
                
                device_models[detector_type] = params
            
            distilled_models[device_id] = device_models
        
        return distilled_models
    
    def generate_micropython_code(self,
                                   distilled_models: Dict[str, Dict[str, Any]],
                                   power_multiplier: float = 100.0,
                                   sample_interval: int = 1000) -> str:
        detector_imports = []
        detector_inits = []
        detection_logic = []
        detector_names = []
        
        used_detectors = set()
        
        for device_id, detectors in distilled_models.items():
            for detector_type, params in detectors.items():
                used_detectors.add(detector_type)
                
                param_dict = params['parameters']
                
                if detector_type == 'zscore':
                    var_name = f"detector_{device_id.lower()}"
                    detector_inits.append(
                        f"{var_name} = ZScoreDetector(window_size={param_dict['window_size']}, "
                        f"threshold={param_dict['threshold']})"
                    )
                    detection_logic.append(
                        f"if {var_name}.update(power_value):\n"
                        f"    send_alert('{device_id}', power_value)"
                    )
                    detector_names.append(f"Z({device_id})")
                
                elif detector_type == 'moving_average':
                    var_name = f"detector_{device_id.lower()}"
                    detector_inits.append(
                        f"{var_name} = MADetector(window_size={param_dict['window_size']}, "
                        f"std_multiplier={param_dict['std_multiplier']})"
                    )
                    detection_logic.append(
                        f"if {var_name}.update(power_value):\n"
                        f"    send_alert('{device_id}', power_value)"
                    )
                    detector_names.append(f"MA({device_id})")
                
                elif detector_type == 'threshold':
                    var_name = f"detector_{device_id.lower()}"
                    lower = param_dict.get('lower_bound', 'None')
                    upper = param_dict.get('upper_bound', 'None')
                    detector_inits.append(
                        f"{var_name} = ThresholdDetector(lower_bound={lower}, upper_bound={upper})"
                    )
                    detection_logic.append(
                        f"if {var_name}.update(power_value):\n"
                        f"    send_alert('{device_id}', power_value)"
                    )
                    detector_names.append(f"TH({device_id})")
                
                elif detector_type == 'lightweight_iforest':
                    var_name = f"detector_{device_id.lower()}"
                    detector_inits.append(
                        f"# LightweightIsolationForest initialization (pre-trained trees)"
                    )
                    detector_inits.append(f"# {var_name} = LightweightIsolationForest(trees=..., max_samples=256)")
                    detector_names.append(f"IF({device_id})")
        
        imports_code = ""
        if 'zscore' in used_detectors:
            imports_code += MICROPYTHON_ZSCORE_TEMPLATE + "\n"
        if 'moving_average' in used_detectors:
            imports_code += MICROPYTHON_MA_TEMPLATE + "\n"
        if 'threshold' in used_detectors:
            imports_code += MICROPYTHON_THRESHOLD_TEMPLATE + "\n"
        if 'lightweight_iforest' in used_detectors:
            imports_code += MICROPYTHON_LW_IFOREST_TEMPLATE + "\n"
        
        detection_code = "\n    ".join(detection_logic)
        
        main_code = MICROPYTHON_MAIN_TEMPLATE.format(
            detector_imports=imports_code,
            detector_inits="\n".join(detector_inits),
            detector_names=", ".join(detector_names),
            power_multiplier=power_multiplier,
            sample_interval=sample_interval,
            detection_logic=detection_code,
        )
        
        self.generated_code = {
            "full_code": main_code,
            "detector_imports": imports_code,
            "main_code": main_code,
        }
        
        return main_code
    
    def estimate_memory_usage(self, distilled_models: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
        total_ram = 0.0
        total_flash = 0.0
        
        for device_id, detectors in distilled_models.items():
            for detector_type, params in detectors.items():
                memory_kb = params.get('memory_usage_kb', 2.0)
                total_ram += memory_kb
                total_flash += memory_kb * 1.5
        
        total_flash += 10.0
        
        return {
            "estimated_ram_kb": total_ram,
            "estimated_flash_kb": total_flash,
            "max_ram_available": self.device_profile.ram_size_kb,
            "max_flash_available": self.device_profile.flash_size_kb,
            "ram_usage_percent": (total_ram / self.device_profile.ram_size_kb) * 100,
            "flash_usage_percent": (total_flash / self.device_profile.flash_size_kb) * 100,
            "is_feasible": total_ram <= self.device_profile.ram_size_kb and total_flash <= self.device_profile.flash_size_kb,
        }
    
    def export_deployment_package(self,
                                   distilled_models: Dict[str, Dict[str, Any]],
                                   output_dir: str,
                                   power_multiplier: float = 100.0) -> Dict[str, str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        code = self.generate_micropython_code(distilled_models, power_multiplier)
        
        main_py = output_path / "main.py"
        with open(main_py, 'w', encoding='utf-8') as f:
            f.write(code)
        
        config = {
            "device_profile": {
                "name": self.device_profile.device_name,
                "mcu": self.device_profile.mcu_type,
                "flash_kb": self.device_profile.flash_size_kb,
                "ram_kb": self.device_profile.ram_size_kb,
            },
            "distilled_models": {
                device_id: {
                    dtype: {k: v for k, v in params.items() if k != 'trees_data'}
                    for dtype, params in detectors.items()
                }
                for device_id, detectors in distilled_models.items()
            },
            "memory_estimate": self.estimate_memory_usage(distilled_models),
            "generated_at": datetime.now().isoformat(),
        }
        
        config_json = output_path / "config.json"
        with open(config_json, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        readme = output_path / "README.md"
        readme_content = f"""# 边缘部署包

## 设备信息
- MCU: {self.device_profile.mcu_type}
- 设备: {self.device_profile.device_name}
- Flash: {self.device_profile.flash_size_kb} KB
- RAM: {self.device_profile.ram_size_kb} KB

## 部署说明

1. 将 `main.py` 复制到设备文件系统
2. 重启设备
3. 设备将自动运行异常检测

## 文件说明
- `main.py`: 主程序，包含检测逻辑
- `config.json`: 配置文件，包含训练参数

## 生成时间
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        with open(readme, 'w', encoding='utf-8') as f:
            f.write(readme_content)
        
        return {
            "main_py": str(main_py),
            "config_json": str(config_json),
            "readme": str(readme),
        }


def print_edge_deployer_demo():
    print("=" * 70)
    print("⚡ 轻量化边缘部署模式")
    print("=" * 70)
    
    print("\n【支持的边缘设备】")
    for device_name, profile in STM32_DEVICE_PROFILES.items():
        print(f"\n  {profile.device_name} ({device_name}):")
        print(f"    MCU: {profile.mcu_type}")
        print(f"    Flash: {profile.flash_size_kb} KB")
        print(f"    RAM: {profile.ram_size_kb} KB")
        print(f"    支持的检测器: {', '.join(profile.supported_features)}")
    
    print("\n【支持的轻量化检测器】")
    for dtype, info in LIGHTWEIGHT_DETECTOR_TEMPLATES.items():
        print(f"\n  {info['name']}:")
        print(f"    内存占用: ~{info['memory_usage_kb']} KB")
        print(f"    复杂度: {info['complexity']}")
        print(f"    描述: {info['description']}")
    
    print("\n【模型蒸馏流程】")
    print("  1. 使用复杂模型(如Isolation Forest)在PC上训练")
    print("  2. 蒸馏器提取关键参数(阈值、窗口大小等)")
    print("  3. 生成优化的MicroPython代码")
    print("  4. 估算内存使用，验证设备可行性")
    print("  5. 导出完整部署包")
    
    print("\n【部署包内容】")
    print("  - main.py: 主程序(MicroPython)")
    print("  - config.json: 配置文件(训练参数)")
    print("  - README.md: 部署说明")
    
    print("=" * 70)


if __name__ == "__main__":
    print_edge_deployer_demo()
