from enum import Enum
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass, field
from datetime import datetime
import random


class DeviceState(Enum):
    NORMAL = "normal"
    STARTING = "starting"
    STOPPING = "stopping"
    OVERLOAD = "overload"
    FAULT = "fault"
    DEGRADED = "degraded"
    MAINTENANCE = "maintenance"


class AnomalyType(Enum):
    SPIKE = "spike"
    DROP = "drop"
    STEP_INCREASE = "step_increase"
    STEP_DECREASE = "step_decrease"
    GRADUAL_CHANGE = "gradual_change"
    OSCILLATION = "oscillation"
    CASCADE_EFFECT = "cascade_effect"
    DEVICE_FAULT = "device_fault"


@dataclass
class StateTransition:
    from_state: DeviceState
    to_state: DeviceState
    probability: float
    min_duration: int
    max_duration: int
    trigger_condition: Optional[Callable] = None


@dataclass
class AnomalyLabel:
    anomaly_type: AnomalyType
    start_time: datetime
    end_time: Optional[datetime]
    device_id: str
    severity: str
    affected_values: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_cascade: bool = False
    source_device: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "anomaly_type": self.anomaly_type.value,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "device_id": self.device_id,
            "severity": self.severity,
            "affected_values": self.affected_values,
            "metadata": self.metadata,
            "is_cascade": self.is_cascade,
            "source_device": self.source_device
        }


class DeviceStateMachine:
    def __init__(self, device_id: str, base_power: float):
        self.device_id = device_id
        self.base_power = base_power
        self.current_state = DeviceState.NORMAL
        self.state_duration = 0
        self.max_state_duration = 0
        self.state_history: List[Dict[str, Any]] = []
        
        self._setup_transitions()
        self._setup_state_parameters()
    
    def _setup_transitions(self):
        self.transitions: Dict[DeviceState, List[StateTransition]] = {
            DeviceState.NORMAL: [
                StateTransition(
                    DeviceState.NORMAL, DeviceState.NORMAL,
                    probability=0.85, min_duration=10, max_duration=100
                ),
                StateTransition(
                    DeviceState.NORMAL, DeviceState.STARTING,
                    probability=0.03, min_duration=3, max_duration=10
                ),
                StateTransition(
                    DeviceState.NORMAL, DeviceState.OVERLOAD,
                    probability=0.05, min_duration=5, max_duration=30
                ),
                StateTransition(
                    DeviceState.NORMAL, DeviceState.FAULT,
                    probability=0.02, min_duration=20, max_duration=100
                ),
                StateTransition(
                    DeviceState.NORMAL, DeviceState.MAINTENANCE,
                    probability=0.02, min_duration=30, max_duration=120
                ),
                StateTransition(
                    DeviceState.NORMAL, DeviceState.DEGRADED,
                    probability=0.03, min_duration=15, max_duration=60
                ),
            ],
            DeviceState.STARTING: [
                StateTransition(
                    DeviceState.STARTING, DeviceState.NORMAL,
                    probability=0.95, min_duration=5, max_duration=20
                ),
                StateTransition(
                    DeviceState.STARTING, DeviceState.FAULT,
                    probability=0.05, min_duration=20, max_duration=100
                ),
            ],
            DeviceState.OVERLOAD: [
                StateTransition(
                    DeviceState.OVERLOAD, DeviceState.NORMAL,
                    probability=0.7, min_duration=5, max_duration=20
                ),
                StateTransition(
                    DeviceState.OVERLOAD, DeviceState.FAULT,
                    probability=0.25, min_duration=20, max_duration=100
                ),
                StateTransition(
                    DeviceState.OVERLOAD, DeviceState.DEGRADED,
                    probability=0.05, min_duration=15, max_duration=60
                ),
            ],
            DeviceState.FAULT: [
                StateTransition(
                    DeviceState.FAULT, DeviceState.DEGRADED,
                    probability=0.3, min_duration=15, max_duration=60
                ),
                StateTransition(
                    DeviceState.FAULT, DeviceState.MAINTENANCE,
                    probability=0.7, min_duration=30, max_duration=120
                ),
            ],
            DeviceState.MAINTENANCE: [
                StateTransition(
                    DeviceState.MAINTENANCE, DeviceState.STARTING,
                    probability=0.8, min_duration=3, max_duration=10
                ),
                StateTransition(
                    DeviceState.MAINTENANCE, DeviceState.NORMAL,
                    probability=0.2, min_duration=10, max_duration=50
                ),
            ],
            DeviceState.DEGRADED: [
                StateTransition(
                    DeviceState.DEGRADED, DeviceState.NORMAL,
                    probability=0.4, min_duration=10, max_duration=50
                ),
                StateTransition(
                    DeviceState.DEGRADED, DeviceState.FAULT,
                    probability=0.3, min_duration=20, max_duration=100
                ),
                StateTransition(
                    DeviceState.DEGRADED, DeviceState.MAINTENANCE,
                    probability=0.3, min_duration=30, max_duration=120
                ),
            ],
        }
    
    def _setup_state_parameters(self):
        self.state_power_factors: Dict[DeviceState, Dict[str, Any]] = {
            DeviceState.NORMAL: {
                "base_factor": 1.0,
                "noise_level": 0.05,
                "has_daily_cycle": True,
                "cycle_amplitude": 0.3,
            },
            DeviceState.STARTING: {
                "base_factor": 1.5,
                "noise_level": 0.1,
                "ramp_up": True,
                "ramp_duration": 5,
            },
            DeviceState.OVERLOAD: {
                "base_factor": 1.8,
                "noise_level": 0.15,
                "oscillation": True,
                "oscillation_freq": 0.1,
                "oscillation_amp": 0.3,
            },
            DeviceState.FAULT: {
                "base_factor": 0.1,
                "noise_level": 0.02,
                "step_drop": True,
            },
            DeviceState.MAINTENANCE: {
                "base_factor": 0.05,
                "noise_level": 0.01,
                "constant": True,
            },
            DeviceState.DEGRADED: {
                "base_factor": 1.3,
                "noise_level": 0.1,
                "gradual_drift": True,
                "drift_rate": 0.01,
            },
        }
    
    def get_state_parameters(self) -> Dict[str, Any]:
        return self.state_power_factors.get(self.current_state, {})
    
    def transition(self) -> bool:
        if self.state_duration >= self.max_state_duration:
            current_transitions = self.transitions.get(self.current_state, [])
            if not current_transitions:
                return False
            
            transitions_with_prob = []
            total_prob = 0.0
            for t in current_transitions:
                total_prob += t.probability
                transitions_with_prob.append((t, total_prob))
            
            rand_val = random.random() * total_prob
            selected_transition = None
            for t, cum_prob in transitions_with_prob:
                if rand_val <= cum_prob:
                    selected_transition = t
                    break
            
            if selected_transition is None:
                selected_transition = current_transitions[0]
            
            old_state = self.current_state
            self.current_state = selected_transition.to_state
            self.state_duration = 0
            self.max_state_duration = random.randint(
                selected_transition.min_duration,
                selected_transition.max_duration
            )
            
            self.state_history.append({
                "from_state": old_state.value,
                "to_state": self.current_state.value,
                "timestamp": datetime.now().isoformat(),
            })
            
            return True
        
        self.state_duration += 1
        return False
    
    def reset(self):
        self.current_state = DeviceState.NORMAL
        self.state_duration = 0
        self.max_state_duration = random.randint(50, 200)
        self.state_history = []
