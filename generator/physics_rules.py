from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import numpy as np
from enum import Enum

from generator.state_machine import DeviceState, DeviceStateMachine, AnomalyType, AnomalyLabel


class CascadeType(Enum):
    POWER_DEPENDENCY = "power_dependency"
    THERMAL_CASCADE = "thermal_cascade"
    LOAD_SHARING = "load_sharing"
    FAILURE_PROPAGATION = "failure_propagation"


@dataclass
class DeviceConnection:
    source_device: str
    target_device: str
    connection_type: CascadeType
    delay_steps: int
    influence_factor: float
    trigger_threshold: float


@dataclass
class CascadeEvent:
    event_id: str
    source_device: str
    trigger_time: int
    trigger_value: float
    connections: List[DeviceConnection]
    affected_devices: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    active: bool = True


class PhysicsBasedPowerModel:
    def __init__(self, device_id: str, base_power: float, state_machine: DeviceStateMachine):
        self.device_id = device_id
        self.base_power = base_power
        self.state_machine = state_machine
        
        self.thermal_constant = 0.1
        self.current_temperature = 25.0
        self.temperature_history: List[float] = []
        
        self.ramp_rate = base_power * 0.2
        self.current_power = base_power
        self.target_power = base_power
        
        self.oscillation_phase = 0.0
        self.oscillation_frequency = 0.05
        
        self.drift_rate = 0.0
        self.cumulative_drift = 0.0
        
        self.step_levels: List[Dict[str, Any]] = []
        self.external_influence = 0.0
    
    def calculate_power(self, step: int, daily_cycle: bool = True) -> float:
        state_params = self.state_machine.get_state_parameters()
        base_factor = state_params.get("base_factor", 1.0)
        noise_level = state_params.get("noise_level", 0.05)
        
        daily_component = 0.0
        if daily_cycle and state_params.get("has_daily_cycle", False):
            cycle_amplitude = state_params.get("cycle_amplitude", 0.3)
            daily_component = np.sin(2 * np.pi * step / (24 * 60 / 5)) * cycle_amplitude * self.base_power
        
        target_factor = base_factor + daily_component / self.base_power if self.base_power > 0 else base_factor
        self.target_power = self.base_power * target_factor
        
        if state_params.get("ramp_up", False):
            ramp_duration = state_params.get("ramp_duration", 5)
            state_progress = min(self.state_machine.state_duration / ramp_duration, 1.0)
            ramp_factor = 0.3 + 0.7 * state_progress
            self.target_power *= ramp_factor
        
        power_diff = self.target_power - self.current_power
        max_change = self.ramp_rate
        if abs(power_diff) > max_change:
            self.current_power += np.sign(power_diff) * max_change
        else:
            self.current_power = self.target_power
        
        oscillation_component = 0.0
        if state_params.get("oscillation", False):
            oscillation_freq = state_params.get("oscillation_freq", 0.1)
            oscillation_amp = state_params.get("oscillation_amp", 0.3)
            self.oscillation_phase += 2 * np.pi * oscillation_freq
            oscillation_component = np.sin(self.oscillation_phase) * oscillation_amp * self.base_power
        
        self._update_temperature(self.current_power)
        
        if state_params.get("gradual_drift", False):
            drift_rate = state_params.get("drift_rate", 0.01)
            self.cumulative_drift += drift_rate * self.base_power
        
        noise = np.random.normal(0, noise_level * self.base_power)
        
        step_component = self._calculate_step_component(step)
        
        final_power = (
            self.current_power + 
            oscillation_component + 
            self.cumulative_drift + 
            step_component + 
            noise + 
            self.external_influence
        )
        
        final_power = max(final_power, 0.0)
        
        return final_power
    
    def _update_temperature(self, power: float):
        heat_generation = power * 0.01
        heat_dissipation = self.thermal_constant * (self.current_temperature - 25.0)
        
        temperature_change = heat_generation - heat_dissipation
        self.current_temperature += temperature_change
        self.current_temperature = max(self.current_temperature, 25.0)
        self.current_temperature = min(self.current_temperature, 150.0)
        
        self.temperature_history.append(self.current_temperature)
    
    def _calculate_step_component(self, step: int) -> float:
        component = 0.0
        for step_data in self.step_levels:
            if step >= step_data["start_step"]:
                if step_data["end_step"] is None or step <= step_data["end_step"]:
                    if step_data["is_transition"]:
                        transition_progress = (step - step_data["start_step"]) / step_data["transition_duration"]
                        transition_progress = min(transition_progress, 1.0)
                        component += step_data["step_value"] * transition_progress
                    else:
                        component += step_data["step_value"]
        return component
    
    def add_step_change(self, start_step: int, step_value: float, 
                         transition_duration: int = 0, end_step: Optional[int] = None):
        self.step_levels.append({
            "start_step": start_step,
            "step_value": step_value,
            "transition_duration": transition_duration,
            "is_transition": transition_duration > 0,
            "end_step": end_step,
        })
    
    def apply_external_influence(self, influence: float):
        self.external_influence += influence
    
    def reset_external_influence(self):
        self.external_influence = 0.0
    
    def get_temperature(self) -> float:
        return self.current_temperature
    
    def get_thermal_stress(self) -> float:
        if len(self.temperature_history) < 2:
            return 0.0
        recent_temps = self.temperature_history[-10:]
        temp_variance = np.var(recent_temps)
        temp_mean = np.mean(recent_temps)
        return temp_variance * 0.1 + max(0, temp_mean - 80.0) * 0.5


class CascadeManager:
    def __init__(self):
        self.connections: Dict[str, List[DeviceConnection]] = {}
        self.active_events: List[CascadeEvent] = []
        self.pending_influences: Dict[str, List[Dict[str, Any]]] = {}
        self.event_counter = 0
    
    def add_connection(self, source: str, target: str, connection_type: CascadeType,
                       delay_steps: int = 5, influence_factor: float = 0.3,
                       trigger_threshold: float = 1.5):
        connection = DeviceConnection(
            source_device=source,
            target_device=target,
            connection_type=connection_type,
            delay_steps=delay_steps,
            influence_factor=influence_factor,
            trigger_threshold=trigger_threshold
        )
        
        if source not in self.connections:
            self.connections[source] = []
        self.connections[source].append(connection)
    
    def check_trigger(self, device_id: str, current_power: float, base_power: float,
                       step: int) -> Optional[CascadeEvent]:
        power_ratio = current_power / base_power if base_power > 0 else 1.0
        
        if device_id in self.connections:
            for connection in self.connections[device_id]:
                if abs(power_ratio - 1.0) >= connection.trigger_threshold - 1.0:
                    event_id = f"cascade_{self.event_counter:06d}"
                    self.event_counter += 1
                    
                    event = CascadeEvent(
                        event_id=event_id,
                        source_device=device_id,
                        trigger_time=step,
                        trigger_value=current_power,
                        connections=self.connections[device_id]
                    )
                    
                    self.active_events.append(event)
                    return event
        
        return None
    
    def process_events(self, current_step: int) -> Dict[str, float]:
        influences: Dict[str, float] = {}
        
        events_to_remove = []
        
        for event in self.active_events:
            if not event.active:
                events_to_remove.append(event)
                continue
            
            for connection in event.connections:
                delay_steps = connection.delay_steps
                trigger_step = event.trigger_time + delay_steps
                
                if current_step == trigger_step:
                    influence_value = self._calculate_cascade_influence(
                        connection, event.trigger_value
                    )
                    
                    target_device = connection.target_device
                    
                    if target_device not in influences:
                        influences[target_device] = 0.0
                    influences[target_device] += influence_value
                    
                    if target_device not in event.affected_devices:
                        event.affected_devices[target_device] = {
                            "start_step": current_step,
                            "influence": influence_value,
                            "connection_type": connection.connection_type.value,
                        }
            
            all_affected = all(
                conn.target_device in event.affected_devices
                for conn in event.connections
            )
            if all_affected:
                event.active = False
        
        for event in events_to_remove:
            self.active_events.remove(event)
        
        return influences
    
    def _calculate_cascade_influence(self, connection: DeviceConnection,
                                       trigger_value: float) -> float:
        connection_type = connection.connection_type
        influence_factor = connection.influence_factor
        
        if connection_type == CascadeType.POWER_DEPENDENCY:
            return trigger_value * influence_factor * 0.5
        
        elif connection_type == CascadeType.THERMAL_CASCADE:
            return trigger_value * influence_factor * 0.3
        
        elif connection_type == CascadeType.LOAD_SHARING:
            return -trigger_value * influence_factor * 0.4
        
        elif connection_type == CascadeType.FAILURE_PROPAGATION:
            return -trigger_value * influence_factor * 0.8
        
        else:
            return trigger_value * influence_factor * 0.2
    
    def get_active_events(self) -> List[CascadeEvent]:
        return [e for e in self.active_events if e.active]
    
    def get_cascade_anomaly_labels(self) -> List[AnomalyLabel]:
        labels = []
        
        for event in self.active_events:
            for device_id, info in event.affected_devices.items():
                label = AnomalyLabel(
                    anomaly_type=AnomalyType.CASCADE_EFFECT,
                    start_time=datetime.now(),
                    end_time=None,
                    device_id=device_id,
                    severity="high",
                    metadata={
                        "source_device": event.source_device,
                        "event_id": event.event_id,
                        "trigger_value": event.trigger_value,
                        "influence": info["influence"],
                        "connection_type": info["connection_type"],
                    },
                    is_cascade=True,
                    source_device=event.source_device
                )
                labels.append(label)
        
        return labels
