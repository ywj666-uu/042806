import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union, Set
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import warnings
from collections import defaultdict, deque


class RelationshipType(Enum):
    MASTER_SLAVE = "master_slave"
    COUPLED = "coupled"
    INDEPENDENT = "independent"
    FEEDBACK = "feedback"


class DeviceRole(Enum):
    MASTER = "master"
    SLAVE = "slave"
    BOTH = "both"
    NONE = "none"


@dataclass
class CausalRelationship:
    source_device: str
    target_device: str
    
    relationship_type: RelationshipType
    confidence: float
    p_value: float
    
    lag: int
    direction: str
    
    correlation: float
    time_lagged_correlation: List[Tuple[int, float]] = field(default_factory=list)
    
    detected_pattern: str = ""
    pattern_examples: List[str] = field(default_factory=list)
    
    edge_weight: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source_device,
            "target": self.target_device,
            "relationship_type": self.relationship_type.value,
            "confidence": self.confidence,
            "p_value": self.p_value,
            "lag": self.lag,
            "direction": self.direction,
            "correlation": self.correlation,
            "detected_pattern": self.detected_pattern,
            "edge_weight": self.edge_weight,
        }


@dataclass
class DeviceNode:
    device_id: str
    device_type: str
    role: DeviceRole = DeviceRole.NONE
    
    in_edges: List[str] = field(default_factory=list)
    out_edges: List[str] = field(default_factory=list)
    
    metrics: Dict[str, float] = field(default_factory=dict)
    
    is_critical: bool = False
    priority_level: int = 1
    
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "device_id": self.device_id,
            "device_type": self.device_type,
            "role": self.role.value,
            "in_edges": self.in_edges,
            "out_edges": self.out_edges,
            "is_critical": self.is_critical,
            "priority_level": self.priority_level,
            "tags": self.tags,
        }


@dataclass
class TopologyRule:
    rule_id: str
    source_device: str
    target_devices: List[str]
    
    condition: str
    action: str
    
    master_state_condition: Optional[str] = None
    slave_action: Optional[str] = None
    
    confidence: float = 1.0
    priority: int = 1
    
    is_active: bool = True
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "source": self.source_device,
            "targets": self.target_devices,
            "condition": self.condition,
            "action": self.action,
            "master_state_condition": self.master_state_condition,
            "slave_action": self.slave_action,
            "confidence": self.confidence,
            "priority": self.priority,
            "is_active": self.is_active,
            "description": self.description,
        }


@dataclass
class DeviceTopology:
    nodes: Dict[str, DeviceNode] = field(default_factory=dict)
    edges: Dict[Tuple[str, str], CausalRelationship] = field(default_factory=dict)
    rules: List[TopologyRule] = field(default_factory=list)
    
    created_at: datetime = field(default_factory=datetime.now)
    
    def get_relationships_from(self, device_id: str) -> List[CausalRelationship]:
        results = []
        for (source, target), rel in self.edges.items():
            if source == device_id:
                results.append(rel)
        return results
    
    def get_relationships_to(self, device_id: str) -> List[CausalRelationship]:
        results = []
        for (source, target), rel in self.edges.items():
            if target == device_id:
                results.append(rel)
        return results
    
    def get_masters(self, slave_device: str) -> List[str]:
        node = self.nodes.get(slave_device)
        if node:
            return node.in_edges
        return []
    
    def get_slaves(self, master_device: str) -> List[str]:
        node = self.nodes.get(master_device)
        if node:
            return node.out_edges
        return []
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": [v.to_dict() for v in self.edges.values()],
            "rules": [r.to_dict() for r in self.rules],
            "created_at": self.created_at.isoformat(),
        }


class LightweightGrangerTester:
    def __init__(self, max_lag: int = 10, significance_level: float = 0.05):
        self.max_lag = max_lag
        self.significance_level = significance_level
        
    def _normalize(self, data: np.ndarray) -> np.ndarray:
        mean = np.mean(data)
        std = np.std(data, ddof=0)
        if std < 1e-8:
            return data - mean
        return (data - mean) / std
    
    def _differentiate(self, data: np.ndarray, order: int = 1) -> np.ndarray:
        for _ in range(order):
            data = np.diff(data)
        return data
    
    def _compute_sse(self, residuals: np.ndarray) -> float:
        return float(np.sum(residuals ** 2))
    
    def _linear_regress(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        
        X_with_const = np.column_stack([np.ones(X.shape[0]), X])
        
        try:
            XtX = X_with_const.T @ X_with_const
            XtX_inv = np.linalg.inv(XtX + 1e-8 * np.eye(XtX.shape[0]))
            coeffs = XtX_inv @ (X_with_const.T @ y)
            predictions = X_with_const @ coeffs
            residuals = y - predictions
            return coeffs, residuals
        except Exception:
            return np.zeros(X.shape[1] + 1), y
    
    def _f_test(self, sse_restricted: float, sse_unrestricted: float,
                df_restricted: int, df_unrestricted: int) -> Tuple[float, float]:
        if df_restricted <= df_unrestricted:
            return 0.0, 1.0
        
        num = (sse_restricted - sse_unrestricted) / (df_restricted - df_unrestricted)
        den = sse_unrestricted / df_unrestricted
        
        if den < 1e-8:
            f_stat = 0.0
        else:
            f_stat = num / den
        
        p_value = self._approx_f_pvalue(f_stat, df_restricted - df_unrestricted, df_unrestricted)
        
        return float(f_stat), float(p_value)
    
    def _approx_f_pvalue(self, f_stat: float, df1: int, df2: int) -> float:
        if f_stat <= 0:
            return 1.0
        
        if f_stat > 10:
            return 0.001
        
        if df2 > 100:
            df2 = 100
        
        critical_values = {
            (1, 10): 4.96, (1, 20): 4.35, (1, 30): 4.17, (1, 50): 4.03, (1, 100): 3.94,
            (2, 10): 4.10, (2, 20): 3.49, (2, 30): 3.32, (2, 50): 3.18, (2, 100): 3.09,
            (5, 10): 3.33, (5, 20): 2.71, (5, 30): 2.53, (5, 50): 2.40, (5, 100): 2.31,
            (10, 10): 2.98, (10, 20): 2.35, (10, 30): 2.16, (10, 50): 2.03, (10, 100): 1.93,
        }
        
        df1_clamp = min(max(df1, 1), 10)
        df2_clamp = min(max(df2, 10), 100)
        
        df2_bins = [10, 20, 30, 50, 100]
        df2_key = min(df2_bins, key=lambda x: abs(x - df2_clamp))
        
        key = (df1_clamp, df2_key)
        crit = critical_values.get(key, 4.0)
        
        if f_stat > crit * 1.5:
            p_value = 0.001
        elif f_stat > crit:
            p_value = 0.025
        elif f_stat > crit * 0.7:
            p_value = 0.1
        else:
            p_value = 0.5
        
        return p_value
    
    def granger_causality_test(self, x: np.ndarray, y: np.ndarray,
                                 lag: Optional[int] = None) -> Dict[str, Any]:
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        
        if lag is None:
            lag = min(self.max_lag, len(x) // 5)
        
        if len(x) < lag * 4:
            return {
                "f_statistic": 0.0,
                "p_value": 1.0,
                "granger_causes": False,
                "lag": lag,
                "valid": False,
                "reason": "insufficient_data",
            }
        
        x_norm = self._normalize(x)
        y_norm = self._normalize(y)
        
        x_lagged = self._create_lagged_matrix(x_norm, lag)
        y_lagged = self._create_lagged_matrix(y_norm, lag)
        
        y_target = y_norm[lag:]
        
        X_restricted = y_lagged[:-1, :] if len(y_lagged) > 1 else y_lagged
        
        _, resid_restricted = self._linear_regress(y_lagged, y_target)
        sse_restricted = self._compute_sse(resid_restricted)
        
        X_unrestricted = np.column_stack([y_lagged, x_lagged])
        _, resid_unrestricted = self._linear_regress(X_unrestricted, y_target)
        sse_unrestricted = self._compute_sse(resid_unrestricted)
        
        df_restricted = len(y_target) - lag - 1
        df_unrestricted = len(y_target) - 2 * lag - 1
        
        if df_unrestricted <= 0:
            return {
                "f_statistic": 0.0,
                "p_value": 1.0,
                "granger_causes": False,
                "lag": lag,
                "valid": False,
                "reason": "insufficient_df",
            }
        
        f_stat, p_value = self._f_test(
            sse_restricted, sse_unrestricted, df_restricted, df_unrestricted
        )
        
        granger_causes = p_value < self.significance_level
        
        return {
            "f_statistic": f_stat,
            "p_value": p_value,
            "granger_causes": granger_causes,
            "lag": lag,
            "valid": True,
            "sse_restricted": sse_restricted,
            "sse_unrestricted": sse_unrestricted,
        }
    
    def _create_lagged_matrix(self, data: np.ndarray, lag: int) -> np.ndarray:
        n = len(data)
        if n <= lag:
            return np.zeros((1, 1))
        
        result = np.zeros((n - lag, lag))
        for i in range(lag):
            result[:, i] = data[lag - i - 1 : n - i - 1]
        
        return result


class CrossCorrelationAnalyzer:
    def __init__(self, max_lag: int = 20):
        self.max_lag = max_lag
    
    def analyze(self, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        
        x_norm = (x - np.mean(x)) / (np.std(x, ddof=0) + 1e-8)
        y_norm = (y - np.mean(y)) / (np.std(y, ddof=0) + 1e-8)
        
        n = len(x_norm)
        
        correlations = []
        for lag in range(-self.max_lag, self.max_lag + 1):
            if lag < 0:
                x_slice = x_norm[-lag:]
                y_slice = y_norm[:lag]
            elif lag > 0:
                x_slice = x_norm[:-lag]
                y_slice = y_norm[lag:]
            else:
                x_slice = x_norm
                y_slice = y_norm
            
            if len(x_slice) > 1:
                corr = np.corrcoef(x_slice, y_slice)[0, 1]
                if not np.isnan(corr):
                    correlations.append((lag, corr))
                else:
                    correlations.append((lag, 0.0))
            else:
                correlations.append((lag, 0.0))
        
        abs_correlations = [(abs(c), l, c) for l, c in correlations]
        abs_correlations.sort(reverse=True)
        
        max_abs_corr, best_lag, best_corr = abs_correlations[0]
        
        direction = "none"
        if best_lag < 0:
            direction = "y_leads_x"
        elif best_lag > 0:
            direction = "x_leads_y"
        
        return {
            "correlations": correlations,
            "max_abs_correlation": max_abs_corr,
            "best_lag": best_lag,
            "best_correlation": best_corr,
            "direction": direction,
            "contemporaneous_correlation": correlations[self.max_lag][1],
        }


class PatternDetector:
    def __init__(self):
        pass
    
    def detect_step_response(self, master: np.ndarray, slave: np.ndarray,
                             threshold_factor: float = 1.5) -> Dict[str, Any]:
        master_mean = np.mean(master)
        master_std = np.std(master, ddof=0)
        
        master_normalized = (master - master_mean) / (master_std + 1e-8)
        
        peaks = self._find_peaks(master_normalized, threshold_factor)
        valleys = self._find_peaks(-master_normalized, threshold_factor)
        
        events = peaks + valleys
        
        if not events:
            return {
                "detected": False,
                "events": [],
                "avg_response_lag": 0,
                "avg_response_magnitude": 0,
            }
        
        responses = []
        for event_idx, event_type in events:
            window_start = max(0, event_idx)
            window_end = min(len(slave), event_idx + 30)
            
            if window_end - window_start < 5:
                continue
            
            event_window = slave[window_start:window_end]
            baseline = np.mean(event_window[:5]) if len(event_window) >= 5 else np.mean(event_window)
            
            max_change = 0.0
            response_lag = 0
            for i in range(5, len(event_window)):
                change = abs(event_window[i] - baseline)
                if change > max_change:
                    max_change = change
                    response_lag = i
            
            if max_change > 0:
                responses.append({
                    "event_idx": event_idx,
                    "event_type": event_type,
                    "response_lag": response_lag,
                    "response_magnitude": max_change,
                    "baseline": baseline,
                })
        
        if not responses:
            return {
                "detected": False,
                "events": events,
                "responses": [],
            }
        
        avg_lag = np.mean([r["response_lag"] for r in responses])
        avg_magnitude = np.mean([r["response_magnitude"] for r in responses])
        
        return {
            "detected": True,
            "events": events,
            "responses": responses,
            "avg_response_lag": avg_lag,
            "avg_response_magnitude": avg_magnitude,
            "n_events": len(events),
            "n_responses": len(responses),
        }
    
    def _find_peaks(self, data: np.ndarray, threshold: float) -> List[Tuple[int, str]]:
        peaks = []
        for i in range(2, len(data) - 2):
            if data[i] > data[i-1] and data[i] > data[i+1]:
                if data[i] > data[i-2] and data[i] > data[i+2]:
                    if data[i] > threshold:
                        peaks.append((i, "rise"))
        return peaks


class RelationshipAnalyzer:
    def __init__(self, 
                 granger_max_lag: int = 10,
                 corr_max_lag: int = 20,
                 significance_level: float = 0.05,
                 correlation_threshold: float = 0.5,
                 confidence_threshold: float = 0.7):
        
        self.granger_tester = LightweightGrangerTester(granger_max_lag, significance_level)
        self.corr_analyzer = CrossCorrelationAnalyzer(corr_max_lag)
        self.pattern_detector = PatternDetector()
        
        self.significance_level = significance_level
        self.correlation_threshold = correlation_threshold
        self.confidence_threshold = confidence_threshold
    
    def analyze_pairwise(self, 
                          df: pd.DataFrame,
                          device_col: str = "device_id",
                          value_col: str = "power",
                          timestamp_col: str = "timestamp") -> DeviceTopology:
        device_data = {}
        
        for device_id, group in df.groupby(device_col):
            if timestamp_col in group.columns:
                group = group.sort_values(timestamp_col)
            
            device_data[device_id] = group[value_col].values
        
        devices = list(device_data.keys())
        
        topology = DeviceTopology()
        
        for device_id in devices:
            device_type = 'generic'
            if 'device_type' in df.columns:
                device_rows = df[df[device_col] == device_id]
                if len(device_rows) > 0:
                    device_type = str(device_rows['device_type'].iloc[0])
            
            node = DeviceNode(
                device_id=device_id,
                device_type=device_type,
            )
            topology.nodes[device_id] = node
        
        relationships: Dict[Tuple[str, str], CausalRelationship] = {}
        
        for i, source in enumerate(devices):
            for j, target in enumerate(devices):
                if i == j:
                    continue
                
                x = device_data[source]
                y = device_data[target]
                
                min_len = min(len(x), len(y))
                x = x[:min_len]
                y = y[:min_len]
                
                corr_result = self.corr_analyzer.analyze(x, y)
                
                granger_result = self.granger_tester.granger_causality_test(x, y)
                
                pattern_result = self.pattern_detector.detect_step_response(x, y)
                
                confidence = self._compute_confidence(
                    corr_result, granger_result, pattern_result
                )
                
                relationship = self._classify_relationship(
                    source, target, corr_result, granger_result, 
                    pattern_result, confidence
                )
                
                if confidence > self.confidence_threshold:
                    relationships[(source, target)] = relationship
        
        relationships = self._resolve_bidirectional(relationships)
        
        topology.edges = relationships
        self._update_node_roles(topology)
        self._generate_topology_rules(topology)
        
        return topology
    
    def _compute_confidence(self,
                              corr_result: Dict[str, Any],
                              granger_result: Dict[str, Any],
                              pattern_result: Dict[str, Any]) -> float:
        confidence = 0.0
        
        if corr_result["max_abs_correlation"] > self.correlation_threshold:
            confidence += 0.3 * min(1.0, corr_result["max_abs_correlation"])
        
        if granger_result.get("valid", False):
            if granger_result["granger_causes"]:
                p_value = granger_result["p_value"]
                if p_value < 0.01:
                    confidence += 0.4
                elif p_value < 0.05:
                    confidence += 0.3
        
        if pattern_result.get("detected", False):
            n_responses = pattern_result.get("n_responses", 0)
            n_events = pattern_result.get("n_events", 0)
            if n_events > 0 and n_responses >= n_events * 0.5:
                confidence += 0.3
        
        return min(1.0, confidence)
    
    def _classify_relationship(self,
                                 source: str,
                                 target: str,
                                 corr_result: Dict[str, Any],
                                 granger_result: Dict[str, Any],
                                 pattern_result: Dict[str, Any],
                                 confidence: float) -> CausalRelationship:
        rel_type = RelationshipType.INDEPENDENT
        direction = "none"
        
        if corr_result["direction"] == "x_leads_y":
            direction = f"{source} leads {target}"
        elif corr_result["direction"] == "y_leads_x":
            direction = f"{target} leads {source}"
        
        has_pattern = pattern_result.get("detected", False) and pattern_result.get("n_responses", 0) >= 2
        
        granger_causes = granger_result.get("granger_causes", False)
        high_corr = corr_result["max_abs_correlation"] > self.correlation_threshold
        
        if granger_causes and has_pattern:
            rel_type = RelationshipType.MASTER_SLAVE
        elif granger_causes or high_corr:
            rel_type = RelationshipType.COUPLED
        else:
            rel_type = RelationshipType.INDEPENDENT
        
        detected_pattern = ""
        if has_pattern:
            avg_lag = pattern_result.get("avg_response_lag", 0)
            detected_pattern = f"Step response detected (avg lag {avg_lag:.0f} samples)"
        
        time_lagged_corr = corr_result.get("correlations", [])
        
        edge_weight = confidence * (0.5 + corr_result["max_abs_correlation"] * 0.5)
        
        return CausalRelationship(
            source_device=source,
            target_device=target,
            relationship_type=rel_type,
            confidence=confidence,
            p_value=granger_result.get("p_value", 1.0),
            lag=corr_result.get("best_lag", 0),
            direction=direction,
            correlation=corr_result.get("max_abs_correlation", 0.0),
            time_lagged_correlation=time_lagged_corr[:10],
            detected_pattern=detected_pattern,
            edge_weight=edge_weight,
        )
    
    def _resolve_bidirectional(self,
                                relationships: Dict[Tuple[str, str], CausalRelationship]
                                ) -> Dict[Tuple[str, str], CausalRelationship]:
        devices = set()
        for (src, tgt) in relationships.keys():
            devices.add(src)
            devices.add(tgt)
        
        resolved = {}
        
        for (source, target), rel in relationships.items():
            reverse_key = (target, source)
            reverse_rel = relationships.get(reverse_key)
            
            if reverse_rel is not None and reverse_rel.relationship_type in [RelationshipType.MASTER_SLAVE, RelationshipType.COUPLED]:
                if rel.confidence > reverse_rel.confidence + 0.1:
                    resolved[(source, target)] = rel
                elif reverse_rel.confidence > rel.confidence + 0.1:
                    resolved[(target, source)] = reverse_rel
                else:
                    rel.relationship_type = RelationshipType.FEEDBACK
                    rel.direction = f"{source} <-> {target}"
                    resolved[(source, target)] = rel
            else:
                if rel.relationship_type != RelationshipType.INDEPENDENT:
                    resolved[(source, target)] = rel
        
        return resolved
    
    def _update_node_roles(self, topology: DeviceTopology):
        for (source, target), rel in topology.edges.items():
            if rel.relationship_type == RelationshipType.MASTER_SLAVE:
                if source not in topology.nodes[target].in_edges:
                    topology.nodes[target].in_edges.append(source)
                if target not in topology.nodes[source].out_edges:
                    topology.nodes[source].out_edges.append(target)
        
        for device_id, node in topology.nodes.items():
            has_out = len(node.out_edges) > 0
            has_in = len(node.in_edges) > 0
            
            if has_out and has_in:
                node.role = DeviceRole.BOTH
            elif has_out:
                node.role = DeviceRole.MASTER
            elif has_in:
                node.role = DeviceRole.SLAVE
            else:
                node.role = DeviceRole.NONE
    
    def _generate_topology_rules(self, topology: DeviceTopology):
        rules = []
        rule_counter = 1
        
        master_devices = [
            did for did, node in topology.nodes.items() 
            if node.role in [DeviceRole.MASTER, DeviceRole.BOTH]
        ]
        
        for master_id in master_devices:
            slaves = topology.nodes[master_id].out_edges
            
            if not slaves:
                continue
            
            rels = topology.get_relationships_from(master_id)
            
            avg_confidence = np.mean([r.confidence for r in rels]) if rels else 0.0
            
            rule = TopologyRule(
                rule_id=f"TOPO_RULE_{rule_counter:03d}",
                source_device=master_id,
                target_devices=slaves,
                condition="master_in_special_mode",
                action="suppress_slave_alerts",
                master_state_condition="low_temperature_compensation OR high_load",
                slave_action="downgrade_to_log",
                confidence=avg_confidence,
                priority=2,
                is_active=True,
                description=(
                    f"当主控设备 {master_id} 处于低温补偿或高负载模式时，"
                    f"从属设备 {', '.join(slaves)} 的异常报警自动降级为日志记录"
                ),
            )
            
            rules.append(rule)
            rule_counter += 1
        
        topology.rules = rules


def generate_micropython_topology_rules(topology: DeviceTopology) -> str:
    rules_code = """
# ============================================
# 设备拓扑规则 - MicroPython版本
# 用于边缘设备的协同决策
# ============================================

class DeviceRole:
    MASTER = 0
    SLAVE = 1
    BOTH = 2
    NONE = 3

class TopologyRuleEngine:
    def __init__(self):
        self.device_roles = {}
        self.master_slave_map = {}
        self.rules = []
        
        self.slave_alert_suppressed = {}
        self.master_special_mode = {}
    
    def register_device(self, device_id, role):
        self.device_roles[device_id] = role
        self.slave_alert_suppressed[device_id] = False
        self.master_special_mode[device_id] = False
    
    def register_relationship(self, master_id, slave_ids):
        self.master_slave_map[master_id] = slave_ids
        
        for slave_id in slave_ids:
            if slave_id not in self.slave_alert_suppressed:
                self.slave_alert_suppressed[slave_id] = False
    
    def set_master_mode(self, master_id, is_special_mode):
        self.master_special_mode[master_id] = is_special_mode
        
        if master_id in self.master_slave_map:
            for slave_id in self.master_slave_map[master_id]:
                self.slave_alert_suppressed[slave_id] = is_special_mode
    
    def should_suppress_alert(self, device_id):
        return self.slave_alert_suppressed.get(device_id, False)
    
    def get_masters_for_slave(self, slave_id):
        masters = []
        for master_id, slaves in self.master_slave_map.items():
            if slave_id in slaves:
                masters.append(master_id)
        return masters
    
    def check_and_apply_rules(self, device_states):
        for master_id, is_special in device_states.items():
            if master_id in self.master_slave_map:
                self.set_master_mode(master_id, is_special)
        
        return {
            did: suppressed 
            for did, suppressed in self.slave_alert_suppressed.items()
        }

# ============================================
# 拓扑配置 (自动生成)
# ============================================

def create_topology_engine():
    engine = TopologyRuleEngine()
    
"""
    
    master_slave_configs = []
    
    for master_id, node in topology.nodes.items():
        if node.role.value in ["master", "both"] and node.out_edges:
            role_macro = "DeviceRole.BOTH" if node.role.value == "both" else "DeviceRole.MASTER"
            
            slaves_list = ", ".join([f"'{s}'" for s in node.out_edges])
            
            master_slave_configs.append(f"""
    engine.register_device('{master_id}', {role_macro})
    engine.register_relationship('{master_id}', [{slaves_list}])
""")
    
    rules_code += "".join(master_slave_configs)
    
    rules_code += """
    return engine

# 使用示例:
# engine = create_topology_engine()
# 
# # 检测到主控设备处于低温补偿模式
# engine.set_master_mode('PUMP_001', True)
# 
# # 检查从属设备是否应该抑制报警
# if engine.should_suppress_alert('COOLING_TOWER_001'):
#     # 只记录日志，不触发警报
#     log_anomaly('COOLING_TOWER_001', value)
# else:
#     # 触发警报
#     send_alert('COOLING_TOWER_001', value)
"""
    
    return rules_code


def print_relationship_analyzer_demo():
    print("\n" + "=" * 70)
    print("格兰杰因果检验与设备拓扑图谱演示")
    print("=" * 70)
    
    print("\n[1] 准备模拟工业场景数据...")
    print("  场景: 冷冻水系统 - 冷冻水泵启动 -> 冷却塔功率上升")
    
    np.random.seed(42)
    n_samples = 1000
    timestamps = pd.date_range('2026-04-25 08:00:00', periods=n_samples, freq='min')
    
    pump_power = np.ones(n_samples) * 300.0
    tower_power = np.ones(n_samples) * 200.0
    
    event_points = [100, 250, 400, 600, 800]
    for start in event_points:
        duration = 50
        end = min(start + duration, n_samples)
        
        pump_power[start:end] = 300 + np.linspace(0, 100, end - start) + np.random.normal(0, 10, end - start)
        
        lag = 5
        tower_start = min(start + lag, n_samples)
        tower_end = min(end + lag, n_samples)
        tower_duration = tower_end - tower_start
        tower_power[tower_start:tower_end] = 200 + np.linspace(0, 80, tower_duration) + np.random.normal(0, 8, tower_duration)
    
    pump_power += np.random.normal(0, 5, n_samples)
    tower_power += np.random.normal(0, 3, n_samples)
    
    motor_power = np.random.normal(400, 20, n_samples)
    lighting_power = np.random.normal(150, 10, n_samples)
    
    df = pd.DataFrame({
        'timestamp': np.tile(timestamps, 4),
        'device_id': (['PUMP_001'] * n_samples) + (['COOLING_TOWER_001'] * n_samples) +
                      (['MOTOR_001'] * n_samples) + (['LIGHTING_001'] * n_samples),
        'device_type': (['pump'] * n_samples) + (['hvac'] * n_samples) +
                       (['motor'] * n_samples) + (['lighting'] * n_samples),
        'power': np.concatenate([pump_power, tower_power, motor_power, lighting_power]),
    })
    
    print(f"  数据样本数: {len(df)}")
    print(f"  设备数量: {df['device_id'].nunique()}")
    print(f"  模拟事件数: {len(event_points)}")
    print(f"    - 水泵功率提升 -> 5个样本延迟后冷却塔功率上升")
    
    print("\n[2] 初始化关系分析器...")
    analyzer = RelationshipAnalyzer(
        granger_max_lag=10,
        corr_max_lag=20,
        significance_level=0.05,
        correlation_threshold=0.5,
        confidence_threshold=0.7,
    )
    
    print("\n[3] 执行因果关系分析...")
    topology = analyzer.analyze_pairwise(
        df=df,
        device_col='device_id',
        value_col='power',
        timestamp_col='timestamp',
    )
    
    print(f"\n  分析结果:")
    print(f"  节点数量: {len(topology.nodes)}")
    print(f"  边数量: {len(topology.edges)}")
    print(f"  规则数量: {len(topology.rules)}")
    
    print("\n[4] 设备角色分配:")
    for device_id, node in topology.nodes.items():
        role_desc = {
            "master": "主控设备",
            "slave": "从属设备",
            "both": "双向交互",
            "none": "独立设备",
        }.get(node.role.value, "未知")
        
        print(f"    {device_id} ({node.device_type}): {role_desc}")
        if node.out_edges:
            print(f"      -> 控制: {', '.join(node.out_edges)}")
        if node.in_edges:
            print(f"      <- 被控制: {', '.join(node.in_edges)}")
    
    print("\n[5] 因果关系详情:")
    for (source, target), rel in topology.edges.items():
        rel_desc = {
            "master_slave": "主控-从属",
            "coupled": "耦合关联",
            "feedback": "反馈回路",
            "independent": "独立",
        }.get(rel.relationship_type.value, "未知")
        
        print(f"\n    {source} -> {target}")
        print(f"      关系类型: {rel_desc}")
        print(f"      置信度: {rel.confidence:.1%}")
        print(f"      相关系数: {rel.correlation:.3f}")
        print(f"      最佳延迟: {rel.lag} 样本")
        if rel.detected_pattern:
            print(f"      检测模式: {rel.detected_pattern}")
    
    print("\n[6] 自动生成的拓扑规则:")
    for rule in topology.rules:
        print(f"\n    规则ID: {rule.rule_id}")
        print(f"    主控设备: {rule.source_device}")
        print(f"    从属设备: {', '.join(rule.target_devices)}")
        print(f"    条件: {rule.master_state_condition}")
        print(f"    动作: {rule.slave_action}")
        print(f"    置信度: {rule.confidence:.1%}")
        print(f"    描述: {rule.description}")
    
    print("\n[7] 生成MicroPython拓扑规则代码...")
    mp_rules_code = generate_micropython_topology_rules(topology)
    print(f"  代码行数: {len(mp_rules_code.split(chr(10)))}")
    print(f"  代码大小: {len(mp_rules_code) / 1024:.2f} KB")
    
    print("\n" + "=" * 70)
    print("关键特性:")
    print("=" * 70)
    print("  1. ✓ 格兰杰因果检验: 轻量级实现，适合边缘设备")
    print("  2. ✓ 交叉相关分析: 检测时间序列领先/滞后关系")
    print("  3. ✓ 模式检测: 识别阶跃响应模式 (水泵启动->冷却塔响应)")
    print("  4. ✓ 角色分配: 自动识别主控/从属设备")
    print("  5. ✓ 双向处理: 正确处理反馈回路关系")
    print("  6. ✓ 规则生成: 自动生成边缘协同决策规则")
    print("  7. ✓ MicroPython代码: 生成可部署的边缘规则引擎")
    
    print("\n" + "=" * 70)
    print("✅ 格兰杰因果检验与设备拓扑图谱演示完成")
    print("=" * 70)


if __name__ == "__main__":
    print_relationship_analyzer_demo()
