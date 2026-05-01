import json
from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import asdict
from pathlib import Path

from generator.state_machine import AnomalyLabel, AnomalyType


class AnomalyRecorder:
    def __init__(self):
        self.labels: List[AnomalyLabel] = []
        self.device_labels: Dict[str, List[AnomalyLabel]] = {}
        self.ground_truth: Dict[int, Dict[str, Any]] = {}
        
        self.anomaly_stats = {
            anomaly_type.value: {"count": 0, "devices": set()}
            for anomaly_type in AnomalyType
        }
    
    def add_label(self, label: AnomalyLabel):
        self.labels.append(label)
        
        device_id = label.device_id
        if device_id not in self.device_labels:
            self.device_labels[device_id] = []
        self.device_labels[device_id].append(label)
        
        anomaly_type = label.anomaly_type.value
        self.anomaly_stats[anomaly_type]["count"] += 1
        self.anomaly_stats[anomaly_type]["devices"].add(device_id)
    
    def record_anomaly_at_step(self, step: int, device_id: str, 
                                anomaly_type: AnomalyType, value: float,
                                metadata: Optional[Dict[str, Any]] = None,
                                is_cascade: bool = False,
                                source_device: Optional[str] = None):
        if step not in self.ground_truth:
            self.ground_truth[step] = {}
        
        if device_id not in self.ground_truth[step]:
            self.ground_truth[step][device_id] = []
        
        anomaly_info = {
            "anomaly_type": anomaly_type.value,
            "value": value,
            "is_cascade": is_cascade,
            "source_device": source_device,
            "metadata": metadata or {},
        }
        
        self.ground_truth[step][device_id].append(anomaly_info)
    
    def get_ground_truth_array(self, total_steps: int, devices: List[str]) -> Dict[str, List[int]]:
        ground_truth_arrays = {}
        
        for device_id in devices:
            is_anomaly = [0] * total_steps
            
            for step in range(total_steps):
                if step in self.ground_truth:
                    if device_id in self.ground_truth[step]:
                        is_anomaly[step] = 1
            
            ground_truth_arrays[device_id] = is_anomaly
        
        return ground_truth_arrays
    
    def get_labels_by_device(self, device_id: str) -> List[AnomalyLabel]:
        return self.device_labels.get(device_id, [])
    
    def get_labels_by_type(self, anomaly_type: AnomalyType) -> List[AnomalyLabel]:
        return [label for label in self.labels if label.anomaly_type == anomaly_type]
    
    def get_statistics(self) -> Dict[str, Any]:
        stats = {
            "total_anomalies": len(self.labels),
            "total_devices_affected": len(self.device_labels),
            "anomaly_types": {},
        }
        
        for anomaly_type, type_stats in self.anomaly_stats.items():
            stats["anomaly_types"][anomaly_type] = {
                "count": type_stats["count"],
                "devices_affected": len(type_stats["devices"]),
            }
        
        return stats
    
    def export_to_json(self, file_path: str):
        export_data = {
            "metadata": {
                "export_time": datetime.now().isoformat(),
                "total_anomalies": len(self.labels),
                "total_devices": len(self.device_labels),
            },
            "statistics": self.get_statistics(),
            "labels": [label.to_dict() for label in self.labels],
            "ground_truth_by_step": {
                str(step): device_data
                for step, device_data in self.ground_truth.items()
            },
        }
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        return str(file_path)
    
    def import_from_json(self, file_path: str) -> Dict[str, Any]:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.labels = []
        self.device_labels = {}
        self.ground_truth = {}
        
        for step_str, device_data in data.get("ground_truth_by_step", {}).items():
            step = int(step_str)
            self.ground_truth[step] = device_data
        
        return data
    
    def clear(self):
        self.labels.clear()
        self.device_labels.clear()
        self.ground_truth.clear()
        
        for anomaly_type in AnomalyType:
            self.anomaly_stats[anomaly_type.value] = {"count": 0, "devices": set()}
