import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import json


class ShadowModeState(Enum):
    IDLE = "idle"
    REPLAYING = "replaying"
    VALIDATING = "validating"
    DECIDING = "deciding"
    COMPLETED = "completed"
    FAILED = "failed"


class AlertSeverity(Enum):
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"
    DEBUG = "debug"


class ValidationResult(Enum):
    CONFIRMED = "confirmed"
    FALSE_POSITIVE = "false_positive"
    NEED_MORE_DATA = "need_more_data"
    AMBIGUOUS = "ambiguous"


@dataclass
class VirtualDeviceState:
    device_id: str
    device_type: str
    
    power: float
    current: float
    voltage: float
    temperature: float
    
    timestamp: datetime
    
    is_running: bool = True
    is_in_alarm: bool = False
    alarm_count: int = 0
    
    operating_mode: str = "normal"
    
    additional_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShadowAlert:
    alert_id: str
    device_id: str
    timestamp: datetime
    
    severity: AlertSeverity
    message: str
    
    rule_name: str
    rule_condition: str
    
    raw_value: float
    threshold: Tuple[float, float]
    
    is_physical: bool = False
    physical_validation_score: float = 0.0
    
    topologically_contextual: bool = False
    topological_score: float = 0.0
    
    false_positive_likelihood: float = 0.0
    
    validation_result: Optional[ValidationResult] = None
    should_suppress: bool = False
    
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShadowRule:
    rule_id: str
    rule_name: str
    
    device_types: List[str]
    
    condition: Callable[[VirtualDeviceState, Dict[str, Any]], bool]
    condition_str: str
    
    severity: AlertSeverity
    
    validation_checks: List[Callable] = field(default_factory=list)
    
    is_active: bool = True
    
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShadowReplayResult:
    replay_id: str
    start_time: datetime
    end_time: datetime
    
    total_events: int
    alerts_generated: int
    
    false_positive_count: int
    true_positive_count: int
    ambiguous_count: int
    
    suppressed_alerts: List[ShadowAlert]
    confirmed_alerts: List[ShadowAlert]
    
    statistics: Dict[str, Any] = field(default_factory=dict)


class PhysicalValidator:
    def __init__(self):
        pass
    
    def validate_power_spike(self, 
                               current_power: float,
                               historical_power: List[float],
                               device_type: str) -> Tuple[bool, float]:
        if len(historical_power) < 10:
            return True, 0.5
        
        recent = historical_power[-10:]
        mean = np.mean(recent)
        std = np.std(recent)
        
        if std == 0:
            std = 1.0
        
        z_score = abs(current_power - mean) / std
        
        if z_score > 5.0:
            if device_type in ["pump", "fan", "compressor"]:
                if current_power > mean * 2.0:
                    return True, 0.9
                elif current_power < mean * 0.1:
                    return False, 0.8
            elif device_type in ["hvac", "lighting"]:
                return True, 0.6
        
        if z_score < 3.0:
            return False, 0.7
        
        return True, 0.5
    
    def validate_temperature_correlation(self,
                                           power: float,
                                           temperature: float,
                                           historical_pairs: List[Tuple[float, float]]) -> Tuple[bool, float]:
        if len(historical_pairs) < 20:
            return True, 0.5
        
        powers = [p[0] for p in historical_pairs]
        temps = [p[1] for p in historical_pairs]
        
        try:
            correlation = np.corrcoef(powers, temps)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
        except:
            correlation = 0.0
        
        if correlation > 0.3:
            expected_power = np.interp(temperature, temps, powers)
            deviation = abs(power - expected_power) / max(expected_power, 1.0)
            
            if deviation > 0.5:
                return False, 0.7
        
        return True, 0.6
    
    def validate_operating_mode(self,
                                  power: float,
                                  mode: str,
                                  mode_power_ranges: Dict[str, Tuple[float, float]]) -> Tuple[bool, float]:
        if mode in mode_power_ranges:
            low, high = mode_power_ranges[mode]
            if low <= power <= high:
                return True, 0.9
            else:
                return False, 0.8
        
        return True, 0.5


class TopologicalContextualizer:
    def __init__(self):
        self.topology: Dict[str, Dict[str, Any]] = {}
    
    def register_relationship(self,
                               master_id: str,
                               slave_id: str,
                               relationship_type: str = "master_slave",
                               confidence: float = 0.9):
        if master_id not in self.topology:
            self.topology[master_id] = {
                "out_edges": [],
                "in_edges": [],
                "role": "master" if master_id not in [e["target"] for n in self.topology for e in self.topology[n]["out_edges"]] else "none"
            }
        
        if slave_id not in self.topology:
            self.topology[slave_id] = {
                "out_edges": [],
                "in_edges": [],
                "role": "slave"
            }
        
        self.topology[master_id]["out_edges"].append({
            "target": slave_id,
            "type": relationship_type,
            "confidence": confidence
        })
        
        self.topology[slave_id]["in_edges"].append({
            "source": master_id,
            "type": relationship_type,
            "confidence": confidence
        })
    
    def contextualize_alert(self,
                             alert: ShadowAlert,
                             device_states: Dict[str, VirtualDeviceState]) -> Tuple[bool, float]:
        device_id = alert.device_id
        
        if device_id not in self.topology:
            return True, 0.5
        
        topology_info = self.topology[device_id]
        
        masters = []
        for in_edge in topology_info["in_edges"]:
            if in_edge["type"] == "master_slave":
                masters.append({
                    "device_id": in_edge["source"],
                    "confidence": in_edge["confidence"]
                })
        
        if not masters:
            return True, 0.7
        
        for master_info in masters:
            master_id = master_info["device_id"]
            
            if master_id in device_states:
                master_state = device_states[master_id]
                
                if master_state.operating_mode in ["cold_compensation", "startup", "shutdown"]:
                    return False, master_info["confidence"]
                
                if alert.rule_name in ["power_spike", "power_drop"]:
                    if master_state.power > 0.9 * np.max([s.power for s in device_states.values()]):
                        return False, min(master_info["confidence"], 0.8)
        
        return True, 0.6


class ShadowRuleEngine:
    def __init__(self):
        self.rules: Dict[str, ShadowRule] = {}
        self.physical_validator = PhysicalValidator()
        self.topological_contextualizer = TopologicalContextualizer()
        
        self.false_positive_history: Dict[str, List[ShadowAlert]] = {}
        self.true_positive_history: Dict[str, List[ShadowAlert]] = {}
    
    def register_rule(self, rule: ShadowRule):
        self.rules[rule.rule_id] = rule
    
    def register_builtin_rules(self):
        def power_spike_condition(state, ctx):
            upper_threshold = ctx.get("upper_threshold")
            if upper_threshold is None:
                baseline = ctx.get("baseline_power", 0.0)
                if baseline > 0:
                    upper_threshold = baseline * 1.3
                else:
                    return False
            return state.power > upper_threshold
        
        def power_drop_condition(state, ctx):
            lower_threshold = ctx.get("lower_threshold")
            if lower_threshold is None:
                baseline = ctx.get("baseline_power", 0.0)
                if baseline > 0:
                    lower_threshold = baseline * 0.7
                else:
                    return False
            return state.power < lower_threshold and state.is_running
        
        power_spike_rule = ShadowRule(
            rule_id="power_spike_001",
            rule_name="power_spike",
            device_types=["pump", "hvac", "motor", "compressor"],
            condition=power_spike_condition,
            condition_str="power > upper_threshold",
            severity=AlertSeverity.WARNING,
            validation_checks=[
                lambda alert, hist: self.physical_validator.validate_power_spike(
                    alert.raw_value, hist, alert.device_id
                )
            ],
        )
        
        power_drop_rule = ShadowRule(
            rule_id="power_drop_001",
            rule_name="power_drop",
            device_types=["pump", "hvac", "motor", "compressor"],
            condition=power_drop_condition,
            condition_str="power < lower_threshold and is_running",
            severity=AlertSeverity.WARNING,
        )
        
        temp_anomaly_rule = ShadowRule(
            rule_id="temp_anomaly_001",
            rule_name="temperature_anomaly",
            device_types=["hvac", "compressor", "motor"],
            condition=lambda state, ctx: state.temperature > ctx.get("max_temp", 85.0),
            condition_str="temperature > max_temp",
            severity=AlertSeverity.CRITICAL,
        )
        
        self.register_rule(power_spike_rule)
        self.register_rule(power_drop_rule)
        self.register_rule(temp_anomaly_rule)
    
    def evaluate_rules(self,
                        device_state: VirtualDeviceState,
                        context: Dict[str, Any] = None) -> List[ShadowAlert]:
        alerts = []
        context = context or {}
        
        for rule_id, rule in self.rules.items():
            if not rule.is_active:
                continue
            
            if device_state.device_type not in rule.device_types and "*" not in rule.device_types:
                continue
            
            try:
                is_triggered = rule.condition(device_state, context)
            except Exception as e:
                is_triggered = False
            
            if is_triggered:
                alert = ShadowAlert(
                    alert_id=f"alert_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
                    device_id=device_state.device_id,
                    timestamp=device_state.timestamp,
                    severity=rule.severity,
                    message=f"Rule '{rule.rule_name}' triggered for device {device_state.device_id}",
                    rule_name=rule.rule_name,
                    rule_condition=rule.condition_str,
                    raw_value=device_state.power if "power" in rule.condition_str else device_state.temperature,
                    threshold=(
                        context.get("lower_threshold", 0.0),
                        context.get("upper_threshold", float('inf'))
                    ),
                    context={
                        "device_state": {
                            "power": device_state.power,
                            "temperature": device_state.temperature,
                            "is_running": device_state.is_running,
                            "operating_mode": device_state.operating_mode,
                        }
                    }
                )
                
                alerts.append(alert)
        
        return alerts
    
    def validate_alert(self,
                        alert: ShadowAlert,
                        historical_data: Dict[str, Any],
                        device_states: Dict[str, VirtualDeviceState]) -> ShadowAlert:
        is_physically_valid = True
        physical_score = 0.5
        
        if "power" in alert.rule_name.lower():
            power_history = historical_data.get("power_history", [])
            is_physically_valid, physical_score = self.physical_validator.validate_power_spike(
                alert.raw_value, power_history, alert.device_id
            )
        
        alert.is_physical = is_physically_valid
        alert.physical_validation_score = physical_score
        
        is_topologically_valid = True
        topological_score = 0.5
        
        is_topologically_valid, topological_score = self.topological_contextualizer.contextualize_alert(
            alert, device_states
        )
        
        alert.topologically_contextual = is_topologically_valid
        alert.topological_score = topological_score
        
        false_positive_likelihood = 0.0
        
        if not is_physically_valid:
            false_positive_likelihood += physical_score * 0.4
        
        if not is_topologically_valid:
            false_positive_likelihood += topological_score * 0.5
        
        rule_fp_history = self.false_positive_history.get(alert.rule_name, [])
        rule_tp_history = self.true_positive_history.get(alert.rule_name, [])
        
        if rule_fp_history:
            fp_ratio = len(rule_fp_history) / max(len(rule_fp_history) + len(rule_tp_history), 1)
            false_positive_likelihood += fp_ratio * 0.2
        
        alert.false_positive_likelihood = min(1.0, false_positive_likelihood)
        
        if false_positive_likelihood > 0.7:
            alert.validation_result = ValidationResult.FALSE_POSITIVE
            alert.should_suppress = True
        elif false_positive_likelihood < 0.3:
            alert.validation_result = ValidationResult.CONFIRMED
            alert.should_suppress = False
        else:
            alert.validation_result = ValidationResult.NEED_MORE_DATA
            alert.should_suppress = True
        
        return alert
    
    def record_outcome(self, alert: ShadowAlert, is_false_positive: bool):
        history_key = alert.rule_name
        
        if is_false_positive:
            if history_key not in self.false_positive_history:
                self.false_positive_history[history_key] = []
            self.false_positive_history[history_key].append(alert)
        else:
            if history_key not in self.true_positive_history:
                self.true_positive_history[history_key] = []
            self.true_positive_history[history_key].append(alert)
    
    def get_statistics(self) -> Dict[str, Any]:
        stats = {
            "total_rules": len(self.rules),
            "total_false_positives": sum(len(v) for v in self.false_positive_history.values()),
            "total_true_positives": sum(len(v) for v in self.true_positive_history.values()),
            "rules_stats": {},
        }
        
        for rule_name in self.false_positive_history.keys() | self.true_positive_history.keys():
            fp_count = len(self.false_positive_history.get(rule_name, []))
            tp_count = len(self.true_positive_history.get(rule_name, []))
            total = fp_count + tp_count
            
            stats["rules_stats"][rule_name] = {
                "false_positives": fp_count,
                "true_positives": tp_count,
                "precision": tp_count / total if total > 0 else 0.0,
                "false_positive_rate": fp_count / total if total > 0 else 0.0,
            }
        
        return stats


class ShadowModeManager:
    def __init__(self):
        self.rule_engine = ShadowRuleEngine()
        self.rule_engine.register_builtin_rules()
        
        self.virtual_devices: Dict[str, VirtualDeviceState] = {}
        self.historical_data: Dict[str, Dict[str, List[Any]]] = {}
        
        self.state: ShadowModeState = ShadowModeState.IDLE
        self.current_replay: Optional[ShadowReplayResult] = None
        
        self.replay_buffer: List[Tuple[datetime, Dict[str, VirtualDeviceState]]] = []
        
        self.suppression_threshold = 0.6
    
    def register_virtual_device(self,
                                  device_id: str,
                                  device_type: str,
                                  initial_power: float = 0.0,
                                  initial_temp: float = 25.0,
                                  voltage: float = 380.0,
                                  current: float = 0.0):
        state = VirtualDeviceState(
            device_id=device_id,
            device_type=device_type,
            power=initial_power,
            current=current,
            voltage=voltage,
            temperature=initial_temp,
            timestamp=datetime.now(),
        )
        
        self.virtual_devices[device_id] = state
        
        if device_id not in self.historical_data:
            self.historical_data[device_id] = {
                "power": [],
                "temperature": [],
                "timestamps": [],
            }
        
        return state
    
    def register_topology_relationship(self,
                                         master_id: str,
                                         slave_id: str,
                                         relationship_type: str = "master_slave",
                                         confidence: float = 0.9):
        self.rule_engine.topological_contextualizer.register_relationship(
            master_id, slave_id, relationship_type, confidence
        )
    
    def update_device_state(self,
                             device_id: str,
                             power: Optional[float] = None,
                             temperature: Optional[float] = None,
                             current: Optional[float] = None,
                             voltage: Optional[float] = None,
                             is_running: Optional[bool] = None,
                             operating_mode: Optional[str] = None,
                             additional_params: Optional[Dict[str, Any]] = None):
        if device_id not in self.virtual_devices:
            return None
        
        state = self.virtual_devices[device_id]
        state.timestamp = datetime.now()
        
        if power is not None:
            state.power = power
            self.historical_data[device_id]["power"].append(power)
            self.historical_data[device_id]["timestamps"].append(state.timestamp)
        
        if temperature is not None:
            state.temperature = temperature
            self.historical_data[device_id]["temperature"].append(temperature)
        
        if current is not None:
            state.current = current
        if voltage is not None:
            state.voltage = voltage
        if is_running is not None:
            state.is_running = is_running
        if operating_mode is not None:
            state.operating_mode = operating_mode
        if additional_params is not None:
            state.additional_params.update(additional_params)
        
        return state
    
    def check_and_record(self,
                          device_id: str,
                          context: Dict[str, Any] = None,
                          auto_validate: bool = True) -> List[ShadowAlert]:
        if device_id not in self.virtual_devices:
            return []
        
        state = self.virtual_devices[device_id]
        
        alerts = self.rule_engine.evaluate_rules(state, context)
        
        for alert in alerts:
            if auto_validate:
                hist_data = {
                    "power_history": self.historical_data.get(device_id, {}).get("power", [])[-50:],
                    "temperature_history": self.historical_data.get(device_id, {}).get("temperature", [])[-50:],
                }
                
                self.rule_engine.validate_alert(alert, hist_data, self.virtual_devices)
        
        return alerts
    
    def start_replay_session(self) -> str:
        self.state = ShadowModeState.REPLAYING
        
        replay_id = f"replay_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        self.current_replay = ShadowReplayResult(
            replay_id=replay_id,
            start_time=datetime.now(),
            end_time=datetime.now(),
            total_events=0,
            alerts_generated=0,
            false_positive_count=0,
            true_positive_count=0,
            ambiguous_count=0,
            suppressed_alerts=[],
            confirmed_alerts=[],
        )
        
        return replay_id
    
    def replay_single_step(self,
                             device_states: Dict[str, Dict[str, Any]],
                             context: Dict[str, Any] = None) -> List[ShadowAlert]:
        if self.state != ShadowModeState.REPLAYING:
            self.start_replay_session()
        
        all_alerts = []
        
        for device_id, state_data in device_states.items():
            if device_id not in self.virtual_devices:
                self.register_virtual_device(
                    device_id=device_id,
                    device_type=state_data.get("device_type", "generic"),
                    initial_power=state_data.get("power", 0.0),
                    initial_temp=state_data.get("temperature", 25.0),
                )
            
            self.update_device_state(
                device_id=device_id,
                power=state_data.get("power"),
                temperature=state_data.get("temperature"),
                is_running=state_data.get("is_running"),
                operating_mode=state_data.get("operating_mode"),
            )
        
        for device_id in device_states.keys():
            alerts = self.check_and_record(device_id, context, auto_validate=True)
            all_alerts.extend(alerts)
            
            for alert in alerts:
                self.current_replay.alerts_generated += 1
                
                if alert.should_suppress:
                    self.current_replay.suppressed_alerts.append(alert)
                else:
                    self.current_replay.confirmed_alerts.append(alert)
                
                if alert.validation_result == ValidationResult.FALSE_POSITIVE:
                    self.current_replay.false_positive_count += 1
                elif alert.validation_result == ValidationResult.CONFIRMED:
                    self.current_replay.true_positive_count += 1
                else:
                    self.current_replay.ambiguous_count += 1
        
        self.current_replay.total_events += 1
        
        return all_alerts
    
    def replay_batch(self,
                      events: List[Dict[str, Any]],
                      context: Dict[str, Any] = None) -> ShadowReplayResult:
        self.start_replay_session()
        
        for event in events:
            device_states = event.get("device_states", {})
            self.replay_single_step(device_states, context)
        
        self.current_replay.end_time = datetime.now()
        self.current_replay.statistics = self.rule_engine.get_statistics()
        
        self.state = ShadowModeState.COMPLETED
        
        return self.current_replay
    
    def end_replay_session(self) -> Optional[ShadowReplayResult]:
        if self.current_replay:
            self.current_replay.end_time = datetime.now()
            self.current_replay.statistics = self.rule_engine.get_statistics()
        
        self.state = ShadowModeState.IDLE
        
        return self.current_replay
    
    def should_issue_alert(self, alert: ShadowAlert) -> bool:
        if alert.should_suppress:
            return False
        
        if alert.false_positive_likelihood > self.suppression_threshold:
            return False
        
        if not alert.is_physical:
            if alert.physical_validation_score < 0.5:
                return False
        
        return True
    
    def generate_statistics_report(self) -> Dict[str, Any]:
        stats = self.rule_engine.get_statistics()
        
        if self.current_replay:
            stats["current_replay"] = {
                "replay_id": self.current_replay.replay_id,
                "total_events": self.current_replay.total_events,
                "alerts_generated": self.current_replay.alerts_generated,
                "suppressed_alerts": len(self.current_replay.suppressed_alerts),
                "confirmed_alerts": len(self.current_replay.confirmed_alerts),
                "false_positive_count": self.current_replay.false_positive_count,
                "true_positive_count": self.current_replay.true_positive_count,
                "ambiguous_count": self.current_replay.ambiguous_count,
            }
        
        stats["virtual_devices"] = {
            device_id: {
                "device_type": state.device_type,
                "historical_points": len(self.historical_data.get(device_id, {}).get("power", [])),
                "current_power": state.power,
                "current_temp": state.temperature,
                "operating_mode": state.operating_mode,
            }
            for device_id, state in self.virtual_devices.items()
        }
        
        return stats
    
    def export_micropython_shadow_rules(self) -> str:
        topology = self.rule_engine.topological_contextualizer.topology
        
        topology_relationships = []
        for master_id, info in topology.items():
            for edge in info["out_edges"]:
                topology_relationships.append({
                    "master": master_id,
                    "slave": edge["target"],
                    "type": edge["type"],
                    "confidence": edge["confidence"]
                })
        
        stats = self.rule_engine.get_statistics()
        false_positive_rates = {
            rule_name: rule_stats["false_positive_rate"]
            for rule_name, rule_stats in stats.get("rules_stats", {}).items()
        }
        
        topology_json = json.dumps(topology_relationships, ensure_ascii=False)
        fp_history_json = json.dumps(false_positive_rates, ensure_ascii=False)
        
        code = f'''
# ============================================
# 影子模式规则引擎 - MicroPython版本
# Shadow Mode Virtual Deduplication Engine
# ============================================

import math

TOPOLOGY_RELATIONSHIPS = {topology_json}

FALSE_POSITIVE_HISTORY = {fp_history_json}

SUPPRESSION_THRESHOLD = {self.suppression_threshold}

class ShadowRuleEngine:
    def __init__(self):
        self.topology = {{}}
        self._build_topology()
        
        self.false_positive_rates = FALSE_POSITIVE_HISTORY
        
        self.device_states = {{}}
    
    def _build_topology(self):
        for rel in TOPOLOGY_RELATIONSHIPS:
            master = rel["master"]
            slave = rel["slave"]
            
            if master not in self.topology:
                self.topology[master] = {{"out_edges": [], "in_edges": []}}
            if slave not in self.topology:
                self.topology[slave] = {{"out_edges": [], "in_edges": []}}
            
            self.topology[master]["out_edges"].append({{
                "target": slave,
                "confidence": rel["confidence"]
            }})
            self.topology[slave]["in_edges"].append({{
                "source": master,
                "confidence": rel["confidence"]
            }})
    
    def update_device(self, device_id, power, temperature, 
                       is_running=True, operating_mode="normal"):
        if device_id not in self.device_states:
            self.device_states[device_id] = {{
                "power_history": [],
                "temperature_history": [],
            }}
        
        state = self.device_states[device_id]
        state["power"] = power
        state["temperature"] = temperature
        state["is_running"] = is_running
        state["operating_mode"] = operating_mode
        
        state["power_history"].append(power)
        if len(state["power_history"]) > 50:
            state["power_history"] = state["power_history"][-50:]
        
        state["temperature_history"].append(temperature)
        if len(state["temperature_history"]) > 50:
            state["temperature_history"] = state["temperature_history"][-50:]
    
    def validate_power_spike(self, device_id, current_power):
        state = self.device_states.get(device_id, {{}})
        history = state.get("power_history", [])
        
        if len(history) < 10:
            return True, 0.5
        
        recent = history[-10:]
        mean = sum(recent) / len(recent)
        
        variance = sum((x - mean) ** 2 for x in recent) / len(recent)
        std = math.sqrt(variance) if variance > 0 else 1.0
        
        if std == 0:
            std = 1.0
        
        z_score = abs(current_power - mean) / std
        
        if z_score > 5.0:
            if current_power > mean * 2.0:
                return True, 0.9
            elif current_power < mean * 0.1:
                return False, 0.8
        
        if z_score < 3.0:
            return False, 0.7
        
        return True, 0.5
    
    def check_topology_context(self, device_id):
        if device_id not in self.topology:
            return True, 0.5
        
        device_info = self.topology[device_id]
        masters = []
        
        for in_edge in device_info.get("in_edges", []):
            masters.append(in_edge)
        
        if not masters:
            return True, 0.7
        
        for master_info in masters:
            master_id = master_info["source"]
            
            if master_id in self.device_states:
                master_state = self.device_states[master_id]
                mode = master_state.get("operating_mode", "normal")
                
                if mode in ["cold_compensation", "startup", "shutdown"]:
                    return False, master_info["confidence"]
        
        return True, 0.6
    
    def should_suppress_alert(self, device_id, power, rule_name="power_spike"):
        phys_valid, phys_score = self.validate_power_spike(device_id, power)
        
        topo_valid, topo_score = self.check_topology_context(device_id)
        
        fp_likelihood = 0.0
        
        if not phys_valid:
            fp_likelihood += (1.0 - phys_score) * 0.5
        
        if not topo_valid:
            fp_likelihood += (1.0 - topo_score) * 0.5
        
        rule_fp_rate = self.false_positive_rates.get(rule_name, 0.0)
        fp_likelihood += rule_fp_rate * 0.2
        
        fp_likelihood = min(1.0, fp_likelihood)
        
        if fp_likelihood > SUPPRESSION_THRESHOLD:
            return True, fp_likelihood
        
        return False, fp_likelihood
    
    def process_alert_candidate(self, device_id, power, threshold_low, threshold_high):
        if threshold_low < power < threshold_high:
            return False, 0.0, "within_threshold"
        
        should_suppress, fp_likelihood = self.should_suppress_alert(device_id, power)
        
        if should_suppress:
            return False, fp_likelihood, "suppressed_shadow_mode"
        else:
            return True, fp_likelihood, "confirmed"

# 使用示例:
# engine = ShadowRuleEngine()
# engine.update_device("PUMP_001", 300.0, 25.0, operating_mode="normal")
# engine.update_device("COOLING_TOWER_001", 200.0, 30.0, operating_mode="normal")
# 
# 模拟水泵启动时冷却塔功率上升
# engine.update_device("PUMP_001", 400.0, 26.0, operating_mode="startup")
# engine.update_device("COOLING_TOWER_001", 280.0, 35.0, operating_mode="normal")
# 
# 检测冷却塔功率异常
# should_alert, fp_rate, reason = engine.process_alert_candidate(
#     "COOLING_TOWER_001", 280.0, 150.0, 250.0
# )
# 
# if should_alert:
#     print("触发报警")
# else:
#     print(f"抑制报警: {{reason}}, 误报率: {{fp_rate}}")
'''
        
        return code


def print_shadow_mode_demo():
    print("\n" + "=" * 70)
    print("影子模式演示 - Shadow Mode Virtual Deduplication")
    print("边缘端虚拟推演规则，验证有效后再报警以降低误报")
    print("=" * 70)
    
    print("\n[1] 初始化影子模式管理器...")
    manager = ShadowModeManager()
    
    print("  注册虚拟设备...")
    manager.register_virtual_device("PUMP_001", "pump", initial_power=300.0, initial_temp=25.0)
    manager.register_virtual_device("COOLING_TOWER_001", "hvac", initial_power=200.0, initial_temp=30.0)
    
    print("  注册拓扑关系...")
    manager.register_topology_relationship("PUMP_001", "COOLING_TOWER_001", "master_slave", 0.98)
    
    print(f"  虚拟设备数量: {len(manager.virtual_devices)}")
    
    print("\n[2] 第一步：填充历史基线数据（正常运行状态）...")
    
    baseline_pump = 300.0
    baseline_tower = 200.0
    
    for i in range(15):
        pump_power = baseline_pump + np.random.normal(0, 5)
        tower_power = baseline_tower + np.random.normal(0, 3)
        
        manager.update_device_state(
            "PUMP_001",
            power=pump_power,
            temperature=25.0,
            operating_mode="normal"
        )
        manager.update_device_state(
            "COOLING_TOWER_001",
            power=tower_power,
            temperature=30.0,
            operating_mode="normal"
        )
    
    print(f"  已填充15个历史数据点")
    print(f"  PUMP_001 基线功率: {baseline_pump} kW")
    print(f"  COOLING_TOWER_001 基线功率: {baseline_tower} kW")
    
    print("\n[3] 测试场景1：主控设备正常运行时，从属设备功率异常...")
    print("  场景: PUMP_001 正常运行，COOLING_TOWER_001 功率异常升高")
    
    spike_power_tower = 350.0
    print(f"  COOLING_TOWER_001 当前功率: {spike_power_tower} kW (基线: {baseline_tower} kW)")
    
    context_normal = {
        "baseline_power": baseline_tower,
        "upper_threshold": baseline_tower * 1.3,
    }
    
    manager.update_device_state(
        "PUMP_001",
        power=baseline_pump,
        temperature=25.0,
        operating_mode="normal"
    )
    manager.update_device_state(
        "COOLING_TOWER_001",
        power=spike_power_tower,
        temperature=35.0,
        operating_mode="normal"
    )
    
    alerts = manager.check_and_record("COOLING_TOWER_001", context=context_normal, auto_validate=True)
    
    if alerts:
        print(f"\n  检测到 {len(alerts)} 个警报候选:")
        for alert in alerts:
            should_issue = manager.should_issue_alert(alert)
            status = "✓ 确认报警" if should_issue else "✗ 抑制报警"
            print(f"    - [{alert.rule_name}] {alert.device_id}: {status}")
            print(f"      当前功率: {alert.raw_value} kW, 阈值: {alert.threshold}")
            print(f"      误报可能性: {alert.false_positive_likelihood:.0%}")
            print(f"      物理验证: {'有效' if alert.is_physical else '异常'} (分数: {alert.physical_validation_score:.0%})")
            print(f"      拓扑上下文: {'有效' if alert.topologically_contextual else '异常'} (分数: {alert.topological_score:.0%})")
    else:
        print("  未检测到警报")
    
    print("\n[4] 测试场景2：主控设备进入低温补偿模式，从属设备功率异常...")
    print("  场景: PUMP_001 进入 cold_compensation 模式，COOLING_TOWER_001 功率异常升高")
    print("  预期: 由于主控设备处于特殊模式，从属设备报警应该被抑制")
    
    print(f"  PUMP_001 模式: cold_compensation (低温补偿)")
    print(f"  COOLING_TOWER_001 当前功率: {spike_power_tower} kW (基线: {baseline_tower} kW)")
    
    manager.update_device_state(
        "PUMP_001",
        power=baseline_pump * 1.2,
        temperature=26.0,
        operating_mode="cold_compensation"
    )
    manager.update_device_state(
        "COOLING_TOWER_001",
        power=spike_power_tower,
        temperature=35.0,
        operating_mode="normal"
    )
    
    alerts_cold = manager.check_and_record("COOLING_TOWER_001", context=context_normal, auto_validate=True)
    
    if alerts_cold:
        print(f"\n  检测到 {len(alerts_cold)} 个警报候选:")
        for alert in alerts_cold:
            should_issue = manager.should_issue_alert(alert)
            status = "✓ 确认报警" if should_issue else "✗ 抑制报警 (影子模式)"
            print(f"    - [{alert.rule_name}] {alert.device_id}: {status}")
            print(f"      当前功率: {alert.raw_value} kW, 阈值: {alert.threshold}")
            print(f"      误报可能性: {alert.false_positive_likelihood:.0%}")
            print(f"      物理验证: {'有效' if alert.is_physical else '异常'}")
            print(f"      拓扑上下文: {'有效' if alert.topologically_contextual else '异常'}")
            if not alert.topologically_contextual:
                print(f"      原因: 主控设备 PUMP_001 处于 cold_compensation 模式")
    else:
        print("  未检测到警报")
    
    print("\n[5] 测试场景3：重放会话完整演示...")
    print("  模拟完整的事件序列，验证影子模式批量处理能力")
    
    manager2 = ShadowModeManager()
    manager2.register_virtual_device("PUMP_002", "pump", initial_power=300.0)
    manager2.register_virtual_device("TOWER_002", "hvac", initial_power=200.0)
    manager2.register_topology_relationship("PUMP_002", "TOWER_002", "master_slave", 0.95)
    
    replay_id = manager2.start_replay_session()
    print(f"  重放会话ID: {replay_id}")
    
    events_for_replay = []
    
    for i in range(10):
        events_for_replay.append({
            "device_states": {
                "PUMP_002": {
                    "power": 300.0 + np.random.normal(0, 3),
                    "temperature": 25.0,
                    "is_running": True,
                    "operating_mode": "normal" if i < 5 else "cold_compensation",
                },
                "TOWER_002": {
                    "power": 200.0 + np.random.normal(0, 2),
                    "temperature": 30.0,
                    "is_running": True,
                    "operating_mode": "normal",
                }
            }
        })
    
    for i in range(10, 15):
        power_spike = 200.0 + (i - 10) * 20
        events_for_replay.append({
            "device_states": {
                "PUMP_002": {
                    "power": 350.0,
                    "temperature": 28.0,
                    "is_running": True,
                    "operating_mode": "cold_compensation",
                },
                "TOWER_002": {
                    "power": power_spike,
                    "temperature": 35.0,
                    "is_running": True,
                    "operating_mode": "normal",
                }
            }
        })
    
    replay_context = {
        "PUMP_002": {"baseline_power": 300.0},
        "TOWER_002": {"baseline_power": 200.0, "upper_threshold": 260.0},
    }
    
    all_replay_alerts = []
    for i, event in enumerate(events_for_replay):
        per_device_context = replay_context.get("TOWER_002", {})
        alerts = manager2.replay_single_step(event["device_states"], context=per_device_context)
        all_replay_alerts.extend(alerts)
    
    result = manager2.end_replay_session()
    
    print(f"\n  重放结果摘要:")
    print(f"    总事件数: {result.total_events}")
    print(f"    生成警报数: {result.alerts_generated}")
    print(f"    确认报警: {result.true_positive_count}")
    print(f"    抑制报警: {result.false_positive_count}")
    print(f"    需要更多数据: {result.ambiguous_count}")
    
    if result.suppressed_alerts:
        print(f"\n  被抑制的警报（影子模式）:")
        for alert in result.suppressed_alerts[:3]:
            print(f"    - {alert.device_id}: {alert.rule_name}, 误报率: {alert.false_positive_likelihood:.0%}")
    
    print("\n[6] 生成MicroPython影子规则代码...")
    mp_code = manager2.export_micropython_shadow_rules()
    
    print(f"  代码行数: {len(mp_code.split(chr(10)))}")
    print(f"  代码大小: {len(mp_code) / 1024:.2f} KB")
    print(f"  拓扑关系数: {len(manager2.rule_engine.topological_contextualizer.topology)}")
    
    print("\n" + "=" * 70)
    print("关键特性:")
    print("=" * 70)
    print("  1. ✓ 虚拟推演: 在影子模式中验证规则，不直接触发报警")
    print("  2. ✓ 物理验证: 基于历史数据验证功率尖峰的物理合理性")
    print("  3. ✓ 拓扑上下文: 考虑主控-从属关系，减少联动误报")
    print("  4. ✓ 历史学习: 记录误报历史，动态调整抑制阈值")
    print("  5. ✓ 多重验证: 物理+拓扑+历史三维验证")
    print("  6. ✓ 可配置阈值: 可调节的误报抑制阈值")
    print("  7. ✓ MicroPython导出: 边缘设备直接部署")
    
    print("\n" + "=" * 70)
    print("✅ 影子模式演示完成")
    print("=" * 70)


if __name__ == "__main__":
    print_shadow_mode_demo()
