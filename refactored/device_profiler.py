import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
import json
from pathlib import Path


class DeviceType(Enum):
    HVAC = "hvac"
    MOTOR = "motor"
    PUMP = "pump"
    LIGHTING = "lighting"
    CONVEYOR = "conveyor"
    ROBOT = "robot"
    WELDING = "welding"
    PAINT = "paint"
    PRESS = "press"
    OVEN = "oven"
    COMPRESSOR = "compressor"
    GENERIC = "generic"


class VoltageLevel(Enum):
    LV_220V = "220V"
    LV_380V = "380V"
    MV_3kV = "3kV"
    MV_6kV = "6kV"
    MV_10kV = "10kV"
    HV_35kV = "35kV"


@dataclass
class CTConfig:
    primary_current: float
    secondary_current: float = 5.0
    ratio: float = field(init=False)
    accuracy_class: str = "0.5"
    burden: float = 10.0
    
    def __post_init__(self):
        self.ratio = self.primary_current / self.secondary_current


@dataclass
class VTConfig:
    primary_voltage: float
    secondary_voltage: float = 100.0
    ratio: float = field(init=False)
    accuracy_class: str = "0.5"
    
    def __post_init__(self):
        self.ratio = self.primary_voltage / self.secondary_voltage


@dataclass
class SensorConfig:
    ct: Optional[CTConfig] = None
    vt: Optional[VTConfig] = None
    power_multiplier: float = 1.0
    adc_resolution: int = 12
    adc_reference_voltage: float = 3.3
    current_transformer_gain: float = 1.0
    voltage_transformer_gain: float = 1.0


@dataclass
class DeviceProfile:
    device_id: str
    device_type: DeviceType
    device_name: str = ""
    
    rated_power: float = 0.0
    rated_voltage: float = 380.0
    voltage_level: VoltageLevel = VoltageLevel.LV_380V
    
    typical_power_range: Tuple[float, float] = (0.0, 0.0)
    
    sensor_config: SensorConfig = field(default_factory=SensorConfig)
    
    baseline_power: float = 0.0
    baseline_std: float = 0.0
    baseline_samples: int = 0
    
    recommended_algorithm: str = "threshold"
    algorithm_params: Dict[str, Any] = field(default_factory=dict)
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    installed_date: Optional[datetime] = None
    last_maintenance_date: Optional[datetime] = None
    location: str = ""
    manufacturer: str = ""
    model: str = ""
    serial_number: str = ""
    
    is_critical: bool = False
    priority_level: int = 1
    
    tags: List[str] = field(default_factory=list)
    notes: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "device_id": self.device_id,
            "device_type": self.device_type.value,
            "device_name": self.device_name,
            "rated_power": self.rated_power,
            "rated_voltage": self.rated_voltage,
            "voltage_level": self.voltage_level.value,
            "typical_power_range": list(self.typical_power_range),
            "sensor_config": {
                "power_multiplier": self.sensor_config.power_multiplier,
                "adc_resolution": self.sensor_config.adc_resolution,
                "adc_reference_voltage": self.sensor_config.adc_reference_voltage,
                "current_transformer_gain": self.sensor_config.current_transformer_gain,
                "voltage_transformer_gain": self.sensor_config.voltage_transformer_gain,
            },
            "baseline_power": self.baseline_power,
            "baseline_std": self.baseline_std,
            "baseline_samples": self.baseline_samples,
            "recommended_algorithm": self.recommended_algorithm,
            "algorithm_params": self.algorithm_params,
            "metadata": self.metadata,
            "is_critical": self.is_critical,
            "priority_level": self.priority_level,
            "tags": self.tags,
            "notes": self.notes,
        }
        
        if self.sensor_config.ct:
            result["sensor_config"]["ct"] = {
                "primary_current": self.sensor_config.ct.primary_current,
                "secondary_current": self.sensor_config.ct.secondary_current,
                "ratio": self.sensor_config.ct.ratio,
                "accuracy_class": self.sensor_config.ct.accuracy_class,
            }
        
        if self.sensor_config.vt:
            result["sensor_config"]["vt"] = {
                "primary_voltage": self.sensor_config.vt.primary_voltage,
                "secondary_voltage": self.sensor_config.vt.secondary_voltage,
                "ratio": self.sensor_config.vt.ratio,
                "accuracy_class": self.sensor_config.vt.accuracy_class,
            }
        
        if self.installed_date:
            result["installed_date"] = self.installed_date.isoformat()
        if self.last_maintenance_date:
            result["last_maintenance_date"] = self.last_maintenance_date.isoformat()
        
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DeviceProfile":
        device_type = DeviceType(data.get("device_type", "generic"))
        voltage_level = VoltageLevel(data.get("voltage_level", "380V"))
        
        sensor_data = data.get("sensor_config", {})
        ct_data = sensor_data.get("ct")
        vt_data = sensor_data.get("vt")
        
        ct = CTConfig(
            primary_current=ct_data["primary_current"],
            secondary_current=ct_data.get("secondary_current", 5.0),
            accuracy_class=ct_data.get("accuracy_class", "0.5"),
        ) if ct_data else None
        
        vt = VTConfig(
            primary_voltage=vt_data["primary_voltage"],
            secondary_voltage=vt_data.get("secondary_voltage", 100.0),
            accuracy_class=vt_data.get("accuracy_class", "0.5"),
        ) if vt_data else None
        
        sensor_config = SensorConfig(
            ct=ct,
            vt=vt,
            power_multiplier=sensor_data.get("power_multiplier", 1.0),
            adc_resolution=sensor_data.get("adc_resolution", 12),
            adc_reference_voltage=sensor_data.get("adc_reference_voltage", 3.3),
            current_transformer_gain=sensor_data.get("current_transformer_gain", 1.0),
            voltage_transformer_gain=sensor_data.get("voltage_transformer_gain", 1.0),
        )
        
        typical_range = data.get("typical_power_range", [0.0, 0.0])
        if isinstance(typical_range, list) and len(typical_range) >= 2:
            typical_power_range = (typical_range[0], typical_range[1])
        else:
            typical_power_range = (0.0, 0.0)
        
        profile = cls(
            device_id=data["device_id"],
            device_type=device_type,
            device_name=data.get("device_name", ""),
            rated_power=data.get("rated_power", 0.0),
            rated_voltage=data.get("rated_voltage", 380.0),
            voltage_level=voltage_level,
            typical_power_range=typical_power_range,
            sensor_config=sensor_config,
            baseline_power=data.get("baseline_power", 0.0),
            baseline_std=data.get("baseline_std", 0.0),
            baseline_samples=data.get("baseline_samples", 0),
            recommended_algorithm=data.get("recommended_algorithm", "threshold"),
            algorithm_params=data.get("algorithm_params", {}),
            metadata=data.get("metadata", {}),
            is_critical=data.get("is_critical", False),
            priority_level=data.get("priority_level", 1),
            tags=data.get("tags", []),
            notes=data.get("notes", ""),
        )
        
        if "installed_date" in data and data["installed_date"]:
            profile.installed_date = datetime.fromisoformat(data["installed_date"])
        if "last_maintenance_date" in data and data["last_maintenance_date"]:
            profile.last_maintenance_date = datetime.fromisoformat(data["last_maintenance_date"])
        
        return profile
    
    def calculate_power_multiplier(self) -> float:
        if self.sensor_config.power_multiplier != 1.0:
            return self.sensor_config.power_multiplier
        
        multiplier = 1.0
        
        if self.sensor_config.ct:
            multiplier *= self.sensor_config.ct.ratio
        
        if self.sensor_config.vt:
            multiplier *= self.sensor_config.vt.ratio
        
        multiplier *= self.sensor_config.current_transformer_gain
        multiplier *= self.sensor_config.voltage_transformer_gain
        
        return multiplier
    
    def convert_raw_to_power(self, raw_value: float) -> float:
        multiplier = self.calculate_power_multiplier()
        return raw_value * multiplier
    
    def update_baseline(self, power_values: np.ndarray) -> None:
        if len(power_values) < 10:
            return
        
        new_mean = float(np.mean(power_values))
        new_std = float(np.std(power_values, ddof=0))
        new_count = len(power_values)
        
        old_count = self.baseline_samples
        
        if old_count == 0:
            self.baseline_power = new_mean
            self.baseline_std = new_std
            self.baseline_samples = new_count
        else:
            total_count = old_count + new_count
            
            new_mean_weighted = (
                self.baseline_power * old_count + new_mean * new_count
            ) / total_count
            
            old_ss = self.baseline_std ** 2 * (old_count - 1)
            new_ss = new_std ** 2 * (new_count - 1)
            
            old_dev = self.baseline_power - new_mean_weighted
            new_dev = new_mean - new_mean_weighted
            
            pooled_ss = (
                old_ss + old_dev ** 2 * old_count +
                new_ss + new_dev ** 2 * new_count
            )
            pooled_var = pooled_ss / (total_count - 1) if total_count > 1 else 0
            
            self.baseline_power = new_mean_weighted
            self.baseline_std = float(np.sqrt(max(pooled_var, 0)))
            self.baseline_samples = total_count
    
    def is_within_normal_range(self, power: float) -> bool:
        if self.baseline_samples < 10:
            if self.typical_power_range[0] <= self.typical_power_range[1]:
                return self.typical_power_range[0] <= power <= self.typical_power_range[1]
            return True
        
        lower = self.baseline_power - 3 * self.baseline_std
        upper = self.baseline_power + 3 * self.baseline_std
        return lower <= power <= upper


PREDEFINED_DEVICE_PROFILES: Dict[str, DeviceProfile] = {}


def _init_predefined_profiles():
    global PREDEFINED_DEVICE_PROFILES
    
    hvac_001 = DeviceProfile(
        device_id="HVAC_001",
        device_type=DeviceType.HVAC,
        device_name="中央空调系统 - 1号机组",
        rated_power=500.0,
        rated_voltage=380.0,
        voltage_level=VoltageLevel.LV_380V,
        typical_power_range=(400.0, 600.0),
        sensor_config=SensorConfig(
            ct=CTConfig(primary_current=1000.0),
            power_multiplier=1.0,
        ),
        is_critical=True,
        priority_level=1,
        tags=["HVAC", "critical", "floor_1"],
        notes="一汽总装车间主空调系统",
    )
    hvac_001.recommended_algorithm = "zscore"
    hvac_001.algorithm_params = {"window_size": 50, "threshold": 3.0}
    PREDEFINED_DEVICE_PROFILES["HVAC_001"] = hvac_001
    
    motor_001 = DeviceProfile(
        device_id="MOTOR_001",
        device_type=DeviceType.MOTOR,
        device_name="主输送电机 - 1号",
        rated_power=800.0,
        rated_voltage=380.0,
        voltage_level=VoltageLevel.LV_380V,
        typical_power_range=(700.0, 900.0),
        sensor_config=SensorConfig(
            ct=CTConfig(primary_current=2000.0),
            power_multiplier=1.0,
        ),
        is_critical=True,
        priority_level=1,
        tags=["motor", "critical", "conveyor"],
        notes="总装线主驱动电机",
    )
    motor_001.recommended_algorithm = "moving_average"
    motor_001.algorithm_params = {"window_size": 20, "std_multiplier": 2.0}
    PREDEFINED_DEVICE_PROFILES["MOTOR_001"] = motor_001
    
    pump_001 = DeviceProfile(
        device_id="PUMP_001",
        device_type=DeviceType.PUMP,
        device_name="冷却水泵",
        rated_power=300.0,
        rated_voltage=380.0,
        voltage_level=VoltageLevel.LV_380V,
        typical_power_range=(250.0, 350.0),
        sensor_config=SensorConfig(
            ct=CTConfig(primary_current=800.0),
            power_multiplier=1.0,
        ),
        is_critical=True,
        priority_level=2,
        tags=["pump", "cooling"],
        notes="焊接车间冷却系统",
    )
    pump_001.recommended_algorithm = "threshold"
    pump_001.algorithm_params = {"lower_bound": 200.0, "upper_bound": 400.0}
    PREDEFINED_DEVICE_PROFILES["PUMP_001"] = pump_001
    
    lighting_001 = DeviceProfile(
        device_id="LIGHTING_001",
        device_type=DeviceType.LIGHTING,
        device_name="车间照明系统",
        rated_power=150.0,
        rated_voltage=220.0,
        voltage_level=VoltageLevel.LV_220V,
        typical_power_range=(100.0, 200.0),
        sensor_config=SensorConfig(
            ct=CTConfig(primary_current=500.0),
            power_multiplier=1.0,
        ),
        is_critical=False,
        priority_level=3,
        tags=["lighting", "non_critical"],
        notes="总装车间LED照明",
    )
    lighting_001.recommended_algorithm = "threshold"
    lighting_001.algorithm_params = {"lower_bound": 50.0, "upper_bound": 250.0}
    PREDEFINED_DEVICE_PROFILES["LIGHTING_001"] = lighting_001
    
    robot_001 = DeviceProfile(
        device_id="ROBOT_001",
        device_type=DeviceType.ROBOT,
        device_name="焊接机器人 - A01",
        rated_power=15.0,
        rated_voltage=380.0,
        voltage_level=VoltageLevel.LV_380V,
        typical_power_range=(8.0, 25.0),
        sensor_config=SensorConfig(
            ct=CTConfig(primary_current=100.0),
            power_multiplier=1.0,
        ),
        is_critical=True,
        priority_level=1,
        tags=["robot", "welding", "critical"],
        notes="焊接工位A01机器人",
    )
    robot_001.recommended_algorithm = "lightweight_iforest"
    robot_001.algorithm_params = {"contamination": 0.05}
    PREDEFINED_DEVICE_PROFILES["ROBOT_001"] = robot_001


_init_predefined_profiles()


class DeviceProfileManager:
    def __init__(self):
        self.profiles: Dict[str, DeviceProfile] = {}
        self._load_predefined()
    
    def _load_predefined(self):
        self.profiles.update(PREDEFINED_DEVICE_PROFILES)
    
    def get_profile(self, device_id: str) -> Optional[DeviceProfile]:
        return self.profiles.get(device_id)
    
    def add_profile(self, profile: DeviceProfile) -> None:
        self.profiles[profile.device_id] = profile
    
    def remove_profile(self, device_id: str) -> bool:
        if device_id in self.profiles:
            del self.profiles[device_id]
            return True
        return False
    
    def get_all_profiles(self) -> Dict[str, DeviceProfile]:
        return self.profiles.copy()
    
    def get_profiles_by_type(self, device_type: DeviceType) -> List[DeviceProfile]:
        return [p for p in self.profiles.values() if p.device_type == device_type]
    
    def get_critical_devices(self) -> List[DeviceProfile]:
        return [p for p in self.profiles.values() if p.is_critical]
    
    def save_to_json(self, file_path: str) -> None:
        output = {
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
            "devices": {
                device_id: profile.to_dict()
                for device_id, profile in self.profiles.items()
            }
        }
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
    
    def load_from_json(self, file_path: str, merge: bool = False) -> None:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not merge:
            self.profiles.clear()
        
        devices = data.get("devices", {})
        for device_id, device_data in devices.items():
            profile = DeviceProfile.from_dict(device_data)
            self.profiles[device_id] = profile
    
    def create_from_dataframe(self, df: pd.DataFrame,
                                device_id_col: str = "device_id",
                                device_type_col: Optional[str] = None,
                                power_col: str = "power") -> Dict[str, DeviceProfile]:
        created_profiles = {}
        
        for device_id, group in df.groupby(device_id_col):
            if device_id in self.profiles:
                profile = self.profiles[device_id]
            else:
                device_type = DeviceType.GENERIC
                if device_type_col and device_type_col in group.columns:
                    type_value = group[device_type_col].iloc[0]
                    try:
                        device_type = DeviceType(type_value)
                    except Exception:
                        device_type = DeviceType.GENERIC
                
                power_values = group[power_col].values
                
                profile = DeviceProfile(
                    device_id=device_id,
                    device_type=device_type,
                    device_name=f"Auto-created: {device_id}",
                    rated_power=float(np.mean(power_values)),
                    typical_power_range=(
                        float(np.min(power_values)),
                        float(np.max(power_values))
                    ),
                )
                
                profile.update_baseline(power_values)
                
                self.profiles[device_id] = profile
            
            created_profiles[device_id] = profile
        
        return created_profiles


def print_device_profile(profile: DeviceProfile):
    print("\n" + "=" * 60)
    print(f"设备画像 - {profile.device_name}")
    print("=" * 60)
    
    print(f"\n【基本信息】")
    print(f"  设备ID: {profile.device_id}")
    print(f"  设备类型: {profile.device_type.value}")
    print(f"  设备名称: {profile.device_name}")
    print(f"  安装位置: {profile.location if profile.location else '未设置'}")
    print(f"  制造商: {profile.manufacturer if profile.manufacturer else '未设置'}")
    print(f"  型号: {profile.model if profile.model else '未设置'}")
    
    print(f"\n【电气参数】")
    print(f"  额定功率: {profile.rated_power:.2f} kW")
    print(f"  额定电压: {profile.rated_voltage:.0f} V")
    print(f"  电压等级: {profile.voltage_level.value}")
    print(f"  典型功率范围: {profile.typical_power_range[0]:.2f} - {profile.typical_power_range[1]:.2f} kW")
    
    print(f"\n【传感器配置】")
    print(f"  功率倍率: {profile.sensor_config.power_multiplier}")
    print(f"  计算倍率: {profile.calculate_power_multiplier()}")
    
    if profile.sensor_config.ct:
        print(f"  电流互感器: {profile.sensor_config.ct.primary_current:.0f}/{profile.sensor_config.ct.secondary_current:.0f}A, 变比={profile.sensor_config.ct.ratio:.0f}")
    
    if profile.sensor_config.vt:
        print(f"  电压互感器: {profile.sensor_config.vt.primary_voltage:.0f}/{profile.sensor_config.vt.secondary_voltage:.0f}V, 变比={profile.sensor_config.vt.ratio:.0f}")
    
    print(f"\n【基线数据】")
    print(f"  基线功率: {profile.baseline_power:.2f} kW")
    print(f"  基线标准差: {profile.baseline_std:.2f}")
    print(f"  基线样本数: {profile.baseline_samples}")
    
    print(f"\n【检测配置】")
    print(f"  推荐算法: {profile.recommended_algorithm}")
    print(f"  算法参数: {profile.algorithm_params}")
    
    print(f"\n【优先级设置】")
    print(f"  关键设备: {'是' if profile.is_critical else '否'}")
    print(f"  优先级: P{profile.priority_level}")
    print(f"  标签: {', '.join(profile.tags) if profile.tags else '无'}")
    
    if profile.notes:
        print(f"\n【备注】")
        print(f"  {profile.notes}")
    
    print("=" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print("设备画像机制测试")
    print("=" * 60)
    
    manager = DeviceProfileManager()
    
    print(f"\n预定义设备数量: {len(manager.get_all_profiles())}")
    
    print(f"\n关键设备列表:")
    for profile in manager.get_critical_devices():
        print(f"  - {profile.device_id}: {profile.device_name}")
    
    hvac = manager.get_profile("HVAC_001")
    if hvac:
        print_device_profile(hvac)
    
    print(f"\n[1] 创建新设备画像...")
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
    
    manager.add_profile(new_profile)
    
    print(f"\n[2] 测试功率转换...")
    raw_value = 50.0
    actual_power = new_profile.convert_raw_to_power(raw_value)
    print(f"  原始值: {raw_value} -> 实际功率: {actual_power:.2f} kW")
    
    print(f"\n[3] 测试正常范围判断...")
    test_power = 90.0
    print(f"  功率 {test_power} kW 在正常范围内: {new_profile.is_within_normal_range(test_power)}")
    
    anomalous_power = 120.0
    print(f"  功率 {anomalous_power} kW 在正常范围内: {new_profile.is_within_normal_range(anomalous_power)}")
    
    print(f"\n[4] 测试JSON序列化...")
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    test_path = output_dir / "test_profiles.json"
    manager.save_to_json(str(test_path))
    print(f"  设备配置已保存到: {test_path}")
    
    new_manager = DeviceProfileManager()
    new_manager.load_from_json(str(test_path))
    print(f"  从文件加载设备数: {len(new_manager.get_all_profiles())}")
    
    import shutil
    shutil.rmtree(output_dir, ignore_errors=True)
    
    print("\n" + "=" * 60)
    print("✅ 设备画像机制测试完成")
    print("=" * 60)
