import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from pathlib import Path

from generator.state_machine import (
    DeviceStateMachine, DeviceState, AnomalyType, AnomalyLabel
)
from generator.physics_rules import (
    PhysicsBasedPowerModel, CascadeManager, CascadeType, DeviceConnection
)
from generator.anomaly_recorder import AnomalyRecorder


@dataclass
class DeviceConfig:
    device_id: str
    base_power: float
    noise_level: float = 0.05
    has_daily_cycle: bool = True
    cycle_amplitude: float = 0.3
    is_critical: bool = False
    connected_devices: List[Dict[str, Any]] = None


class AdvancedEnergyDataGenerator:
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
        
        self.devices: Dict[str, Dict[str, Any]] = {}
        self.device_configs: Dict[str, DeviceConfig] = {}
        self.state_machines: Dict[str, DeviceStateMachine] = {}
        self.power_models: Dict[str, PhysicsBasedPowerModel] = {}
        
        self.cascade_manager = CascadeManager()
        self.anomaly_recorder = AnomalyRecorder()
        
        self.data: List[Dict[str, Any]] = []
        self.start_time: Optional[datetime] = None
        
        self._setup_default_connections()
    
    def _setup_default_connections(self):
        pass
    
    def add_device(self, config: DeviceConfig):
        device_id = config.device_id
        
        self.device_configs[device_id] = config
        
        state_machine = DeviceStateMachine(device_id, config.base_power)
        self.state_machines[device_id] = state_machine
        
        power_model = PhysicsBasedPowerModel(device_id, config.base_power, state_machine)
        self.power_models[device_id] = power_model
        
        self.devices[device_id] = {
            "config": config,
            "state_machine": state_machine,
            "power_model": power_model,
        }
        
        if config.connected_devices:
            for conn_config in config.connected_devices:
                conn_type = CascadeType(conn_config.get("type", "power_dependency"))
                self.cascade_manager.add_connection(
                    source=device_id,
                    target=conn_config["target"],
                    connection_type=conn_type,
                    delay_steps=conn_config.get("delay", 5),
                    influence_factor=conn_config.get("influence", 0.3),
                    trigger_threshold=conn_config.get("threshold", 1.5),
                )
    
    def setup_cascade_connections(self, connections: List[Dict[str, Any]]):
        for conn in connections:
            conn_type = CascadeType(conn.get("type", "power_dependency"))
            self.cascade_manager.add_connection(
                source=conn["source"],
                target=conn["target"],
                connection_type=conn_type,
                delay_steps=conn.get("delay", 5),
                influence_factor=conn.get("influence", 0.3),
                trigger_threshold=conn.get("threshold", 1.5),
            )
    
    def generate_single_step(self, step: int, timestamp: datetime) -> Dict[str, float]:
        power_values = {}
        
        cascade_influences = self.cascade_manager.process_events(step)
        
        for device_id, influence in cascade_influences.items():
            if device_id in self.power_models:
                self.power_models[device_id].apply_external_influence(influence)
                
                self.anomaly_recorder.record_anomaly_at_step(
                    step=step,
                    device_id=device_id,
                    anomaly_type=AnomalyType.CASCADE_EFFECT,
                    value=influence,
                    metadata={"influence_amount": influence},
                    is_cascade=True,
                    source_device=None,
                )
        
        for device_id, device_info in self.devices.items():
            state_machine = device_info["state_machine"]
            power_model = device_info["power_model"]
            config = device_info["config"]
            
            old_state = state_machine.current_state
            transitioned = state_machine.transition()
            new_state = state_machine.current_state
            
            if transitioned and old_state != new_state:
                self._handle_state_transition(
                    device_id, old_state, new_state, step, timestamp
                )
            
            power = power_model.calculate_power(
                step, daily_cycle=config.has_daily_cycle
            )
            
            power_values[device_id] = power
            
            if power_model.current_temperature > 100.0:
                self.anomaly_recorder.record_anomaly_at_step(
                    step=step,
                    device_id=device_id,
                    anomaly_type=AnomalyType.DEVICE_FAULT,
                    value=power,
                    metadata={
                        "temperature": power_model.current_temperature,
                        "state": new_state.value,
                    },
                )
            
            base_power = config.base_power
            power_ratio = power / base_power if base_power > 0 else 1.0
            
            if power_ratio > 1.8 or power_ratio < 0.2:
                if power_ratio > 1.8:
                    anomaly_type = AnomalyType.SPIKE
                else:
                    anomaly_type = AnomalyType.DROP
                
                self.anomaly_recorder.record_anomaly_at_step(
                    step=step,
                    device_id=device_id,
                    anomaly_type=anomaly_type,
                    value=power,
                    metadata={
                        "power_ratio": power_ratio,
                        "base_power": base_power,
                    },
                )
            
            cascade_event = self.cascade_manager.check_trigger(
                device_id, power, base_power, step
            )
            
            if cascade_event:
                self.anomaly_recorder.record_anomaly_at_step(
                    step=step,
                    device_id=device_id,
                    anomaly_type=AnomalyType.CASCADE_EFFECT,
                    value=power,
                    metadata={
                        "event_id": cascade_event.event_id,
                        "is_source": True,
                    },
                )
            
            power_model.reset_external_influence()
        
        return power_values
    
    def _handle_state_transition(self, device_id: str, old_state: DeviceState,
                                   new_state: DeviceState, step: int, timestamp: datetime):
        config = self.device_configs[device_id]
        power_model = self.power_models[device_id]
        
        if new_state == DeviceState.FAULT:
            step_value = -config.base_power * 0.9
            power_model.add_step_change(
                start_step=step,
                step_value=step_value,
                transition_duration=3,
                end_step=None,
            )
            
            self.anomaly_recorder.record_anomaly_at_step(
                step=step,
                device_id=device_id,
                anomaly_type=AnomalyType.STEP_DECREASE,
                value=step_value,
                metadata={
                    "transition_from": old_state.value,
                    "transition_to": new_state.value,
                    "step_value": step_value,
                },
            )
            
            label = AnomalyLabel(
                anomaly_type=AnomalyType.STEP_DECREASE,
                start_time=timestamp,
                end_time=None,
                device_id=device_id,
                severity="critical",
                metadata={
                    "state_transition": f"{old_state.value} -> {new_state.value}",
                    "step_value": step_value,
                },
            )
            self.anomaly_recorder.add_label(label)
        
        elif new_state == DeviceState.OVERLOAD:
            step_value = config.base_power * 0.6
            power_model.add_step_change(
                start_step=step,
                step_value=step_value,
                transition_duration=5,
                end_step=step + 30,
            )
            
            self.anomaly_recorder.record_anomaly_at_step(
                step=step,
                device_id=device_id,
                anomaly_type=AnomalyType.STEP_INCREASE,
                value=step_value,
                metadata={
                    "transition_from": old_state.value,
                    "transition_to": new_state.value,
                    "step_value": step_value,
                },
            )
        
        elif new_state == DeviceState.DEGRADED:
            power_model.drift_rate = 0.02
            
            self.anomaly_recorder.record_anomaly_at_step(
                step=step,
                device_id=device_id,
                anomaly_type=AnomalyType.GRADUAL_CHANGE,
                value=config.base_power * 0.02,
                metadata={
                    "transition_from": old_state.value,
                    "transition_to": new_state.value,
                    "drift_rate": power_model.drift_rate,
                },
            )
        
        elif new_state == DeviceState.MAINTENANCE:
            step_value = -config.base_power * 0.95
            power_model.add_step_change(
                start_step=step,
                step_value=step_value,
                transition_duration=2,
                end_step=None,
            )
            
            self.anomaly_recorder.record_anomaly_at_step(
                step=step,
                device_id=device_id,
                anomaly_type=AnomalyType.STEP_DECREASE,
                value=step_value,
                metadata={
                    "transition_from": old_state.value,
                    "transition_to": new_state.value,
                    "step_value": step_value,
                    "maintenance": True,
                },
            )
        
        elif old_state in [DeviceState.MAINTENANCE, DeviceState.FAULT] and new_state == DeviceState.NORMAL:
            power_model.step_levels = []
            power_model.drift_rate = 0.0
            power_model.cumulative_drift = 0.0
            
            step_value = config.base_power * 0.9
            self.anomaly_recorder.record_anomaly_at_step(
                step=step,
                device_id=device_id,
                anomaly_type=AnomalyType.STEP_INCREASE,
                value=step_value,
                metadata={
                    "transition_from": old_state.value,
                    "transition_to": new_state.value,
                    "recovery": True,
                },
            )
    
    def generate_data(self, duration_days: int = 7, interval_minutes: int = 5,
                      start_time: Optional[datetime] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        total_minutes = duration_days * 24 * 60
        total_steps = total_minutes // interval_minutes
        
        if start_time is None:
            self.start_time = datetime.now() - timedelta(days=duration_days)
            self.start_time = self.start_time.replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            self.start_time = start_time
        
        self.data = []
        self.anomaly_recorder.clear()
        
        for device_id in self.devices:
            self.state_machines[device_id].reset()
            self.power_models[device_id].current_power = self.device_configs[device_id].base_power
            self.power_models[device_id].cumulative_drift = 0.0
            self.power_models[device_id].step_levels = []
            self.power_models[device_id].current_temperature = 25.0
        
        for step in range(total_steps):
            timestamp = self.start_time + timedelta(minutes=step * interval_minutes)
            
            power_values = self.generate_single_step(step, timestamp)
            
            for device_id, power in power_values.items():
                self.data.append({
                    "timestamp": timestamp,
                    "device_id": device_id,
                    "power": power,
                    "step": step,
                })
        
        df = pd.DataFrame(self.data)
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        
        ground_truth_arrays = self.anomaly_recorder.get_ground_truth_array(
            total_steps, list(self.devices.keys())
        )
        
        stats = self.anomaly_recorder.get_statistics()
        
        return df, {
            "ground_truth_arrays": ground_truth_arrays,
            "statistics": stats,
            "total_steps": total_steps,
            "interval_minutes": interval_minutes,
            "start_time": self.start_time.isoformat(),
        }
    
    def save_data(self, df: pd.DataFrame, csv_path: str, json_path: str = None):
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(csv_path, index=False)
        
        if json_path is None:
            json_path = csv_path.with_suffix(".json")
        
        self.anomaly_recorder.export_to_json(json_path)
        
        return str(csv_path), str(json_path)
    
    def get_ground_truth_for_evaluation(self, df: pd.DataFrame) -> pd.DataFrame:
        df_eval = df.copy()
        
        def get_anomaly_label(row):
            step = int(row["step"])
            device_id = row["device_id"]
            
            if step in self.anomaly_recorder.ground_truth:
                if device_id in self.anomaly_recorder.ground_truth[step]:
                    return 1
            return 0
        
        df_eval["is_anomaly"] = df_eval.apply(get_anomaly_label, axis=1)
        
        return df_eval
