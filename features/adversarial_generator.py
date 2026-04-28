import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import json
from copy import deepcopy


@dataclass
class AdversarialAnomaly:
    anomaly_id: str
    anomaly_type: str
    start_index: int
    end_index: int
    injected_values: np.ndarray
    original_values: np.ndarray
    is_detected: bool = False
    detection_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "anomaly_id": self.anomaly_id,
            "anomaly_type": self.anomaly_type,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "is_detected": self.is_detected,
            "detection_score": self.detection_score,
            "metadata": self.metadata,
        }


@dataclass
class DetectorProfile:
    detector_type: str
    sensitivity_profile: Dict[str, float] = field(default_factory=dict)
    weakness_patterns: List[str] = field(default_factory=list)
    detection_thresholds: Dict[str, Any] = field(default_factory=dict)
    historical_performance: Dict[str, Any] = field(default_factory=dict)


STANDARD_ANOMALY_TYPES = {
    "spike": {
        "name": "峰值异常",
        "description": "突然的功率尖峰",
        "detectability": "high",
        "typical_magnitude": 2.5,
    },
    "drop": {
        "name": "跌落异常",
        "description": "突然的功率跌落",
        "detectability": "high",
        "typical_magnitude": 0.3,
    },
    "step_increase": {
        "name": "阶梯上升",
        "description": "功率阶梯式上升",
        "detectability": "medium",
        "typical_magnitude": 1.5,
    },
    "step_decrease": {
        "name": "阶梯下降",
        "description": "功率阶梯式下降",
        "detectability": "medium",
        "typical_magnitude": 0.5,
    },
    "gradual_drift": {
        "name": "渐进漂移",
        "description": "缓慢的功率漂移",
        "detectability": "low",
        "typical_magnitude": 1.2,
    },
    "oscillation": {
        "name": "振荡异常",
        "description": "周期性功率波动",
        "detectability": "medium",
        "typical_magnitude": 1.3,
    },
    "noise_masked": {
        "name": "噪声掩盖",
        "description": "被噪声掩盖的异常",
        "detectability": "very_low",
        "typical_magnitude": 1.15,
    },
    "boundary_hugging": {
        "name": "边界贴靠",
        "description": "刚好在检测阈值边缘的异常",
        "detectability": "very_low",
        "typical_magnitude": 1.05,
    },
}


class DetectorInterface:
    def __init__(self, 
                 detect_function: Optional[Callable] = None,
                 fit_function: Optional[Callable] = None,
                 detector_type: str = "generic"):
        self.detect_function = detect_function
        self.fit_function = fit_function
        self.detector_type = detector_type
        self.profile = DetectorProfile(detector_type=detector_type)
    
    def fit(self, data: np.ndarray):
        if self.fit_function:
            self.fit_function(data)
    
    def detect(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.detect_function:
            return self.detect_function(data)
        else:
            return np.zeros(len(data), dtype=int), np.zeros(len(data))
    
    def get_profile(self) -> DetectorProfile:
        return self.profile


class AdversarialAttackEngine:
    def __init__(self, 
                 detector_interface: DetectorInterface,
                 random_seed: int = 42):
        self.detector = detector_interface
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.attack_history: List[AdversarialAnomaly] = []
        self.successful_attacks: List[AdversarialAnomaly] = []
        
        self._init_attack_strategies()
    
    def _init_attack_strategies(self):
        self.attack_strategies = {
            "gradual_drift": self._attack_gradual_drift,
            "noise_masked": self._attack_noise_masked,
            "boundary_hugging": self._attack_boundary_hugging,
            "slow_step": self._attack_slow_step,
            "mini_spikes": self._attack_mini_spikes,
        }
    
    def profile_detector(self, 
                          normal_data: np.ndarray,
                          n_test_rounds: int = 5) -> DetectorProfile:
        print(f"Profiling detector: {self.detector.detector_type}")
        
        profile = self.detector.profile
        
        self.detector.fit(normal_data)
        
        sensitivity_scores = {}
        
        for anomaly_type, info in STANDARD_ANOMALY_TYPES.items():
            success_rate = self._test_anomaly_type(
                normal_data, anomaly_type, n_rounds=3
            )
            sensitivity_scores[anomaly_type] = 1.0 - success_rate
        
        profile.sensitivity_profile = sensitivity_scores
        
        weakness_patterns = []
        for anomaly_type, score in sensitivity_scores.items():
            if score < 0.5:
                weakness_patterns.append(anomaly_type)
        
        profile.weakness_patterns = weakness_patterns
        
        print(f"  Detector sensitivity profile:")
        for anomaly_type, score in sensitivity_scores.items():
            detectability = "易检测" if score > 0.7 else "中等" if score > 0.4 else "难检测"
            print(f"    {anomaly_type}: 敏感度={score:.2f} ({detectability})")
        
        if weakness_patterns:
            print(f"  Detected weaknesses: {', '.join(weakness_patterns)}")
        else:
            print(f"  No significant weaknesses detected")
        
        return profile
    
    def _test_anomaly_type(self, 
                            normal_data: np.ndarray,
                            anomaly_type: str,
                            n_rounds: int = 3) -> float:
        successful_attacks = 0
        
        for _ in range(n_rounds):
            test_data = normal_data.copy()
            
            inject_func = self.attack_strategies.get(anomaly_type)
            if inject_func is None:
                inject_func = self._attack_spike
            
            anomaly = inject_func(test_data, 0.5)
            
            if anomaly is None:
                continue
            
            predictions, scores = self.detector.detect(anomaly.injected_values)
            
            anomaly_window = predictions[anomaly.start_index:anomaly.end_index]
            if np.sum(anomaly_window) == 0:
                successful_attacks += 1
                anomaly.is_detected = False
            else:
                anomaly.is_detected = True
            
            self.attack_history.append(anomaly)
        
        return successful_attacks / n_rounds if n_rounds > 0 else 0.0
    
    def generate_adversarial_dataset(self,
                                       base_data: np.ndarray,
                                       n_anomalies: int = 10,
                                       target_strategy: Optional[str] = None,
                                       optimize_for_evasion: bool = True) -> Tuple[np.ndarray, List[AdversarialAnomaly]]:
        adversarial_data = base_data.copy()
        generated_anomalies = []
        
        profile = self.detector.get_profile()
        
        if target_strategy:
            strategies = [target_strategy]
        elif profile.weakness_patterns:
            strategies = profile.weakness_patterns
        else:
            strategies = ["gradual_drift", "noise_masked", "boundary_hugging"]
        
        data_length = len(base_data)
        used_regions = []
        
        for i in range(n_anomalies):
            strategy = strategies[i % len(strategies)]
            inject_func = self.attack_strategies.get(strategy)
            
            if inject_func is None:
                continue
            
            max_attempts = 20
            anomaly = None
            
            for attempt in range(max_attempts):
                start_idx = np.random.randint(100, data_length - 500)
                
                overlap = False
                for used_start, used_end in used_regions:
                    if not (start_idx < used_start - 50 or start_idx + 200 > used_end + 50):
                        overlap = True
                        break
                
                if not overlap:
                    anomaly = inject_func(
                        adversarial_data,
                        0.3 + (i * 0.05) % 0.4,
                        start_idx=start_idx,
                    )
                    break
            
            if anomaly is None:
                continue
            
            used_regions.append((anomaly.start_index, anomaly.end_index))
            
            predictions, scores = self.detector.detect(adversarial_data)
            
            anomaly_window = predictions[anomaly.start_index:anomaly.end_index]
            if np.sum(anomaly_window) == 0:
                anomaly.is_detected = False
                anomaly.detection_score = 0.0
                self.successful_attacks.append(anomaly)
            else:
                anomaly.is_detected = True
                anomaly.detection_score = np.mean(scores[anomaly.start_index:anomaly.end_index])
            
            generated_anomalies.append(anomaly)
            self.attack_history.append(anomaly)
        
        return adversarial_data, generated_anomalies
    
    def _attack_spike(self, 
                       data: np.ndarray,
                       magnitude: float,
                       start_idx: Optional[int] = None) -> Optional[AdversarialAnomaly]:
        if len(data) < 10:
            return None
        
        if start_idx is None:
            start_idx = np.random.randint(10, len(data) - 10)
        
        original_value = data[start_idx]
        spike_value = original_value * (1 + magnitude * 2)
        
        data[start_idx] = spike_value
        
        return AdversarialAnomaly(
            anomaly_id=f"spike_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
            anomaly_type="spike",
            start_index=start_idx,
            end_index=start_idx + 1,
            injected_values=np.array([spike_value]),
            original_values=np.array([original_value]),
            metadata={"magnitude": magnitude, "multiplier": (1 + magnitude * 2)},
        )
    
    def _attack_gradual_drift(self,
                                data: np.ndarray,
                                magnitude: float,
                                start_idx: Optional[int] = None,
                                duration: int = 200) -> Optional[AdversarialAnomaly]:
        if len(data) < duration + 100:
            return None
        
        if start_idx is None:
            start_idx = np.random.randint(50, len(data) - duration - 50)
        
        end_idx = start_idx + duration
        
        original_values = data[start_idx:end_idx].copy()
        
        drift_rate = magnitude * 0.001
        drift = np.cumsum(np.full(duration, drift_rate))
        drift = drift * np.mean(original_values)
        
        data[start_idx:end_idx] = original_values + drift
        
        return AdversarialAnomaly(
            anomaly_id=f"gradual_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
            anomaly_type="gradual_drift",
            start_index=start_idx,
            end_index=end_idx,
            injected_values=data[start_idx:end_idx].copy(),
            original_values=original_values,
            metadata={
                "magnitude": magnitude,
                "duration": duration,
                "total_drift": drift[-1],
                "drift_rate": drift_rate,
            },
        )
    
    def _attack_noise_masked(self,
                               data: np.ndarray,
                               magnitude: float,
                               start_idx: Optional[int] = None,
                               duration: int = 50) -> Optional[AdversarialAnomaly]:
        if len(data) < duration + 100:
            return None
        
        if start_idx is None:
            start_idx = np.random.randint(50, len(data) - duration - 50)
        
        end_idx = start_idx + duration
        
        original_values = data[start_idx:end_idx].copy()
        
        noise_level = np.std(original_values)
        
        anomaly_signal = original_values * magnitude
        
        masking_noise = np.random.normal(0, noise_level * 0.8, duration)
        
        data[start_idx:end_idx] = original_values + anomaly_signal + masking_noise
        
        return AdversarialAnomaly(
            anomaly_id=f"noise_masked_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
            anomaly_type="noise_masked",
            start_index=start_idx,
            end_index=end_idx,
            injected_values=data[start_idx:end_idx].copy(),
            original_values=original_values,
            metadata={
                "magnitude": magnitude,
                "duration": duration,
                "noise_level": noise_level,
                "signal_to_noise": magnitude / (noise_level / np.mean(original_values)) if noise_level > 0 else 0,
            },
        )
    
    def _attack_boundary_hugging(self,
                                   data: np.ndarray,
                                   magnitude: float,
                                   start_idx: Optional[int] = None,
                                   duration: int = 100) -> Optional[AdversarialAnomaly]:
        if len(data) < duration + 100:
            return None
        
        if start_idx is None:
            start_idx = np.random.randint(50, len(data) - duration - 50)
        
        end_idx = start_idx + duration
        
        original_values = data[start_idx:end_idx].copy()
        
        mean_val = np.mean(original_values)
        std_val = np.std(original_values)
        
        boundary_factor = 1.0 + magnitude * 0.15
        
        data[start_idx:end_idx] = mean_val + std_val * 2.8 * np.sign(np.random.randn(duration))
        
        return AdversarialAnomaly(
            anomaly_id=f"boundary_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
            anomaly_type="boundary_hugging",
            start_index=start_idx,
            end_index=end_idx,
            injected_values=data[start_idx:end_idx].copy(),
            original_values=original_values,
            metadata={
                "magnitude": magnitude,
                "duration": duration,
                "boundary_factor": boundary_factor,
                "mean": mean_val,
                "std": std_val,
            },
        )
    
    def _attack_slow_step(self,
                            data: np.ndarray,
                            magnitude: float,
                            start_idx: Optional[int] = None,
                            transition_duration: int = 50,
                            hold_duration: int = 150) -> Optional[AdversarialAnomaly]:
        total_duration = transition_duration + hold_duration
        
        if len(data) < total_duration + 100:
            return None
        
        if start_idx is None:
            start_idx = np.random.randint(50, len(data) - total_duration - 50)
        
        end_idx = start_idx + total_duration
        
        original_values = data[start_idx:end_idx].copy()
        
        step_value = np.mean(original_values) * magnitude * 0.3
        
        transition = np.linspace(0, step_value, transition_duration)
        hold = np.full(hold_duration, step_value)
        step_profile = np.concatenate([transition, hold])
        
        data[start_idx:end_idx] = original_values + step_profile
        
        return AdversarialAnomaly(
            anomaly_id=f"slow_step_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
            anomaly_type="step_increase",
            start_index=start_idx,
            end_index=end_idx,
            injected_values=data[start_idx:end_idx].copy(),
            original_values=original_values,
            metadata={
                "magnitude": magnitude,
                "transition_duration": transition_duration,
                "hold_duration": hold_duration,
                "step_value": step_value,
                "is_slow_transition": True,
            },
        )
    
    def _attack_mini_spikes(self,
                              data: np.ndarray,
                              magnitude: float,
                              start_idx: Optional[int] = None,
                              n_spikes: int = 5,
                              duration: int = 100) -> Optional[AdversarialAnomaly]:
        if len(data) < duration + 100:
            return None
        
        if start_idx is None:
            start_idx = np.random.randint(50, len(data) - duration - 50)
        
        end_idx = start_idx + duration
        
        original_values = data[start_idx:end_idx].copy()
        
        spike_positions = np.random.choice(duration, size=n_spikes, replace=False)
        spike_magnitudes = magnitude * (0.8 + np.random.rand(n_spikes) * 0.4)
        
        for pos, mag in zip(spike_positions, spike_magnitudes):
            data[start_idx + pos] *= (1 + mag * 0.5)
        
        return AdversarialAnomaly(
            anomaly_id=f"mini_spikes_{datetime.now().strftime('%Y%m%d%H%M%S')}_{np.random.randint(1000)}",
            anomaly_type="spike",
            start_index=start_idx,
            end_index=end_idx,
            injected_values=data[start_idx:end_idx].copy(),
            original_values=original_values,
            metadata={
                "magnitude": magnitude,
                "n_spikes": n_spikes,
                "spike_positions": spike_positions.tolist(),
                "is_sequence": True,
            },
        )
    
    def get_attack_statistics(self) -> Dict[str, Any]:
        total_attacks = len(self.attack_history)
        successful = len(self.successful_attacks)
        failed = total_attacks - successful
        
        by_type = {}
        for anomaly in self.attack_history:
            atype = anomaly.anomaly_type
            if atype not in by_type:
                by_type[atype] = {"total": 0, "successful": 0}
            by_type[atype]["total"] += 1
            if anomaly.is_detected == False:
                by_type[atype]["successful"] += 1
        
        return {
            "summary": {
                "total_attacks": total_attacks,
                "successful_attacks": successful,
                "failed_attacks": failed,
                "evasion_rate": successful / total_attacks if total_attacks > 0 else 0.0,
            },
            "by_anomaly_type": by_type,
            "detector_profile": self.detector.get_profile().__dict__,
        }
    
    def export_attack_report(self, file_path: str):
        report = {
            "timestamp": datetime.now().isoformat(),
            "detector_type": self.detector.detector_type,
            "statistics": self.get_attack_statistics(),
            "attack_history": [a.to_dict() for a in self.attack_history],
            "successful_attacks": [a.to_dict() for a in self.successful_attacks],
            "recommendations": self._generate_recommendations(),
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return file_path
    
    def _generate_recommendations(self) -> List[str]:
        recommendations = []
        
        stats = self.get_attack_statistics()
        profile = self.detector.get_profile()
        
        evasion_rate = stats["summary"]["evasion_rate"]
        
        if evasion_rate > 0.5:
            recommendations.append(
                f"高逃避率 ({evasion_rate:.1%})：检测器需要重大改进"
            )
        elif evasion_rate > 0.2:
            recommendations.append(
                f"中等逃避率 ({evasion_rate:.1%})：建议优化检测参数"
            )
        
        by_type = stats["by_anomaly_type"]
        for atype, type_stats in by_type.items():
            type_evasion = type_stats["successful"] / type_stats["total"] if type_stats["total"] > 0 else 0
            if type_evasion > 0.5:
                recommendations.append(
                    f"针对'{atype}'类型异常检测能力弱：逃避率 {type_evasion:.1%}"
                )
        
        if "gradual_drift" in profile.weakness_patterns:
            recommendations.append(
                "建议增加趋势分析或累积和(CUSUM)算法来检测渐进漂移"
            )
        
        if "noise_masked" in profile.weakness_patterns:
            recommendations.append(
                "建议增加信号处理（如小波变换）来提取被噪声掩盖的异常"
            )
        
        if "boundary_hugging" in profile.weakness_patterns:
            recommendations.append(
                "建议优化阈值设置或使用自适应阈值方法"
            )
        
        if not recommendations:
            recommendations.append(
                "检测器表现良好，无明显弱点需要改进"
            )
        
        return recommendations


class RedTeamMode:
    def __init__(self, 
                 base_data_generator: Callable,
                 detectors: Dict[str, DetectorInterface],
                 random_seed: int = 42):
        self.base_data_generator = base_data_generator
        self.detectors = detectors
        self.random_seed = random_seed
        
        self.results: Dict[str, Any] = {}
    
    def run_red_team_evaluation(self,
                                  n_rounds: int = 3,
                                  n_anomalies_per_round: int = 5) -> Dict[str, Any]:
        print("=" * 60)
        print("红队对抗评估模式启动")
        print("=" * 60)
        
        all_results = {}
        
        for detector_name, detector in self.detectors.items():
            print(f"\n【评估检测器: {detector_name}】")
            
            attack_engine = AdversarialAttackEngine(
                detector_interface=detector,
                random_seed=self.random_seed
            )
            
            base_data = self.base_data_generator()
            
            print(f"\n  阶段1: 检测器分析...")
            profile = attack_engine.profile_detector(base_data, n_test_rounds=3)
            
            print(f"\n  阶段2: 生成对抗样本...")
            
            round_results = []
            for round_idx in range(n_rounds):
                print(f"    轮次 {round_idx + 1}/{n_rounds}...", end=" ")
                
                round_data = base_data.copy()
                
                adv_data, anomalies = attack_engine.generate_adversarial_dataset(
                    round_data,
                    n_anomalies=n_anomalies_per_round,
                    optimize_for_evasion=True
                )
                
                successful = sum(1 for a in anomalies if not a.is_detected)
                evasion_rate = successful / len(anomalies) if anomalies else 0
                
                print(f"逃避率: {evasion_rate:.1%}")
                
                round_results.append({
                    "round": round_idx + 1,
                    "n_anomalies": len(anomalies),
                    "successful_evasions": successful,
                    "evasion_rate": evasion_rate,
                })
            
            stats = attack_engine.get_attack_statistics()
            
            all_results[detector_name] = {
                "profile": profile.__dict__,
                "round_results": round_results,
                "statistics": stats,
                "recommendations": attack_engine._generate_recommendations(),
            }
            
            print(f"\n  {detector_name} 整体结果:")
            print(f"    总攻击数: {stats['summary']['total_attacks']}")
            print(f"    成功逃避: {stats['summary']['successful_attacks']}")
            print(f"    逃避率: {stats['summary']['evasion_rate']:.1%}")
        
        self.results = all_results
        return all_results
    
    def print_comparative_report(self):
        if not self.results:
            print("没有结果可显示")
            return
        
        print("\n" + "=" * 60)
        print("检测器对比报告")
        print("=" * 60)
        
        print("\n{:<20} {:>12} {:>12} {:>12}".format(
            "检测器", "逃避率", "弱点数量", "推荐改进"
        ))
        print("-" * 60)
        
        for detector_name, result in self.results.items():
            stats = result["statistics"]
            profile = result["profile"]
            
            evasion_rate = stats["summary"]["evasion_rate"]
            n_weaknesses = len(profile.get("weakness_patterns", []))
            n_recommendations = len(result.get("recommendations", []))
            
            print("{:<20} {:>11.1%} {:>11d} {:>11d}".format(
                detector_name, evasion_rate, n_weaknesses, n_recommendations
            ))
        
        print("=" * 60)


def print_red_team_demo():
    print("=" * 60)
    print("算法红队对抗模式")
    print("=" * 60)
    
    print("\n【功能说明】")
    print("  红队模式可以:")
    print("  1. 分析目标检测器的弱点")
    print("  2. 生成针对弱点的隐蔽异常")
    print("  3. 计算逃避率和检测漏洞")
    print("  4. 生成算法改进建议")
    
    print("\n【典型隐蔽异常类型】")
    anomaly_types = [
        ("gradual_drift", "渐进漂移", "设备磨损导致的缓慢功率爬升", "最难检测"),
        ("noise_masked", "噪声掩盖", "被正常噪声掩盖的异常信号", "难检测"),
        ("boundary_hugging", "边界贴靠", "刚好在检测阈值边缘的异常", "难检测"),
        ("slow_step", "缓慢阶梯", "超长时间平滑过渡的阶梯变化", "中等难度"),
        ("mini_spikes", "微型尖峰", "一系列小幅度尖峰序列", "中等难度"),
    ]
    
    for code, name, desc, difficulty in anomaly_types:
        print(f"  {code}: {name}")
        print(f"    描述: {desc}")
        print(f"    难度: {difficulty}")
    
    print("\n【工作流程】")
    print("  1. 生成正常基线数据")
    print("  2. 使用简单异常初步分析检测器敏感度")
    print("  3. 识别检测器弱点模式")
    print("  4. 针对弱点生成优化的对抗样本")
    print("  5. 评估逃避率并生成改进建议")
    
    print("\n【输出内容】")
    print("  - 检测器敏感度配置文件")
    print("  - 各异常类型逃避率统计")
    print("  - 成功逃避的异常详细信息")
    print("  - 针对性算法改进建议")
    
    print("=" * 60)


if __name__ == "__main__":
    print_red_team_demo()
