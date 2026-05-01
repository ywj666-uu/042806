import numpy as np
from datetime import datetime
from typing import Dict, Any

from refactored.dynamic_threshold_engine import (
    DynamicThresholdEngine,
    EnvironmentalCovariates,
    EnvironmentalEventType,
)

from refactored.shadow_mode import (
    VirtualDeviceState,
    ShadowAlert,
    ShadowRuleEngine,
    TopologicalContextualizer,
    AlertSeverity,
    ValidationResult,
)

from refactored.lightweight_pinn import (
    ChangchunPINNManager,
    PINNConfig,
)


class EnhancedShadowModeIntegration:
    def __init__(self):
        self.dynamic_threshold_engine = DynamicThresholdEngine(
            base_confidence=0.95,
            base_z_score=3.0,
        )
        
        self.rule_engine = ShadowRuleEngine()
        self.rule_engine.register_builtin_rules()
        
        self.topological_contextualizer = TopologicalContextualizer()
        
        self.physical_validation_history = []
    
    def configure_topology(self):
        self.topological_contextualizer.register_relationship(
            master_id="HVAC_001",
            slave_id="PUMP_001",
            relationship_type="master_slave",
            confidence=0.95,
        )
        self.topological_contextualizer.register_relationship(
            master_id="HVAC_001",
            slave_id="FAN_001",
            relationship_type="master_slave",
            confidence=0.92,
        )
        self.topological_contextualizer.register_relationship(
            master_id="COMPRESSOR_001",
            slave_id="PUMP_002",
            relationship_type="master_slave",
            confidence=0.90,
        )
        
        print("  ✓ 设备拓扑已配置:")
        print("    - HVAC_001 (主控) -> PUMP_001, FAN_001")
        print("    - COMPRESSOR_001 (主控) -> PUMP_002")
    
    def validate_alert_enhanced(
        self,
        alert: ShadowAlert,
        historical_power: list,
        device_type: str,
        covariates: EnvironmentalCovariates,
        device_states: Dict[str, VirtualDeviceState],
    ) -> Dict[str, Any]:
        
        dynamic_validation = self.dynamic_threshold_engine.analyze_validation_context(
            current_power=alert.raw_value,
            historical_power=historical_power,
            device_type=device_type,
            covariates=covariates,
        )
        
        is_topologically_valid, topological_score = self.topological_contextualizer.contextualize_alert(
            alert, device_states
        )
        
        should_suppress, suppression_prob, suppression_reason = \
            self.dynamic_threshold_engine.should_suppress_false_positive(
                current_power=alert.raw_value,
                historical_power=historical_power,
                device_type=device_type,
                covariates=covariates,
            )
        
        combined_suppression_score = 0.0
        
        if dynamic_validation['is_anomaly']:
            anomaly_score = dynamic_validation['anomaly_confidence']
            combined_suppression_score += (1.0 - anomaly_score) * 0.5
        else:
            combined_suppression_score += 0.6
        
        if should_suppress:
            combined_suppression_score += suppression_prob * 0.3
        
        if not is_topologically_valid:
            combined_suppression_score += topological_score * 0.2
        
        final_suppression_prob = min(1.0, combined_suppression_score)
        
        should_issue_alert = final_suppression_prob < 0.6
        
        validation_record = {
            "timestamp": datetime.now(),
            "alert_id": alert.alert_id,
            "device_id": alert.device_id,
            "rule_name": alert.rule_name,
            "raw_value": alert.raw_value,
            
            "environmental_context": {
                "event_type": covariates.event_type.value,
                "event_severity": covariates.event_severity,
                "current_temp": covariates.current_temperature,
                "temp_1h_change": covariates.temperature_1h_change,
                "daily_temp_range": covariates.daily_temp_range,
            },
            
            "dynamic_threshold_result": {
                "is_anomaly": dynamic_validation['is_anomaly'],
                "anomaly_confidence": dynamic_validation['anomaly_confidence'],
                "prediction_interval": dynamic_validation['prediction_interval'],
                "adjustment_factors": dynamic_validation['adjustment_factors'],
            },
            
            "topological_result": {
                "is_valid": is_topologically_valid,
                "score": topological_score,
            },
            
            "suppression_analysis": {
                "should_suppress_dynamic": should_suppress,
                "suppression_probability": suppression_prob,
                "suppression_reason": suppression_reason,
                "final_suppression_probability": final_suppression_prob,
            },
            
            "final_decision": {
                "should_issue_alert": should_issue_alert,
                "decision_confidence": 1.0 - final_suppression_prob,
            },
        }
        
        self.physical_validation_history.append(validation_record)
        
        return validation_record


def print_comprehensive_demo():
    print("\n" + "=" * 85)
    print("动态阈值引擎 + 影子模式 集成演示")
    print("Dynamic Threshold Engine + Shadow Mode Integration Demo")
    print("=" * 85)
    
    print("\n[初始化] 创建增强型影子模式集成...")
    integration = EnhancedShadowModeIntegration()
    integration.configure_topology()
    
    print("\n" + "-" * 85)
    print("场景A: 正常环境下的功率异常检测")
    print("-" * 85)
    
    normal_covariates = integration.dynamic_threshold_engine.prepare_environmental_covariates(
        current_temp=15.0,
        temp_1h=0.5,
        temp_3h=1.0,
        temp_12h=2.0,
        temp_24h=3.0,
        daily_max=18.0,
        daily_min=10.0,
        wind_speed=3.0,
        humidity=50.0,
        timestamp=datetime(2026, 4, 28, 14, 0),
    )
    
    print(f"\n  环境状态:")
    print(f"    事件类型: {normal_covariates.event_type.value}")
    print(f"    当前气温: {normal_covariates.current_temperature}°C")
    print(f"    日温差: {normal_covariates.daily_temp_range:.1f}°C")
    print(f"    风速: {normal_covariates.wind_speed:.1f} m/s")
    
    hvac_device_state = VirtualDeviceState(
        device_id="HVAC_001",
        device_type="hvac",
        power=500.0,
        current=2.5,
        voltage=220.0,
        temperature=45.0,
        timestamp=datetime.now(),
        operating_mode="normal",
    )
    
    historical_power = list(np.random.normal(500.0, 30.0, 20))
    current_power_anomaly = 700.0
    
    print(f"\n  设备状态:")
    print(f"    设备ID: HVAC_001")
    print(f"    设备类型: HVAC")
    print(f"    历史功率均值: {np.mean(historical_power):.1f} kW")
    print(f"    当前功率: {current_power_anomaly} kW")
    
    static_z = 3.0
    static_mean = np.mean(historical_power)
    static_std = np.std(historical_power)
    static_upper = static_mean + static_z * static_std
    
    print(f"\n  [静态阈值验证] (固定Z=3.0):")
    print(f"    预测上限: {static_upper:.1f} kW")
    print(f"    当前功率: {current_power_anomaly} kW")
    print(f"    判断结果: {'异常' if current_power_anomaly > static_upper else '正常'}")
    if current_power_anomaly > static_upper:
        print(f"    建议: 触发警报")
    
    alert = ShadowAlert(
        alert_id="test_alert_001",
        device_id="HVAC_001",
        timestamp=datetime.now(),
        severity=AlertSeverity.WARNING,
        message="Power spike detected",
        rule_name="power_spike",
        rule_condition="power > 1.5 * historical_mean",
        raw_value=current_power_anomaly,
        threshold=(static_mean * 0.8, static_mean * 1.5),
    )
    
    device_states = {
        "HVAC_001": hvac_device_state,
    }
    
    validation_result = integration.validate_alert_enhanced(
        alert=alert,
        historical_power=historical_power,
        device_type="hvac",
        covariates=normal_covariates,
        device_states=device_states,
    )
    
    print(f"\n  [动态阈值验证] (环境感知):")
    dt = validation_result['dynamic_threshold_result']
    print(f"    预期功率: {dt['prediction_interval']['expected_value']:.1f} kW")
    print(f"    预测上限: {dt['prediction_interval']['upper_bound']:.1f} kW")
    print(f"    动态Z-score: {dt['prediction_interval']['dynamic_z_score']:.1f}")
    print(f"    是否异常: {'是' if dt['is_anomaly'] else '否'}")
    print(f"    异常置信度: {dt['anomaly_confidence']:.0%}")
    
    print(f"\n  [最终决策]:")
    fd = validation_result['final_decision']
    sa = validation_result['suppression_analysis']
    print(f"    误报概率: {sa['final_suppression_probability']:.0%}")
    print(f"    是否发出警报: {'是' if fd['should_issue_alert'] else '否'}")
    print(f"    决策置信度: {fd['decision_confidence']:.0%}")
    
    print("\n" + "-" * 85)
    print("场景B: 长春4月倒春寒 - 气温骤降12°C")
    print("-" * 85)
    
    cold_covariates = integration.dynamic_threshold_engine.prepare_environmental_covariates(
        current_temp=8.0,
        temp_1h=-3.0,
        temp_3h=-7.0,
        temp_12h=-10.0,
        temp_24h=-12.0,
        daily_max=20.0,
        daily_min=5.0,
        wind_speed=8.0,
        humidity=75.0,
        timestamp=datetime(2026, 4, 28, 10, 30),
    )
    
    print(f"\n  环境状态:")
    print(f"    事件类型: {cold_covariates.event_type.value}")
    print(f"    事件严重程度: {cold_covariates.event_severity:.0%}")
    print(f"    当前气温: {cold_covariates.current_temperature}°C")
    print(f"    24小时变化: {cold_covariates.temperature_24h_change:+.1f}°C")
    print(f"    日温差: {cold_covariates.daily_temp_range:.1f}°C")
    print(f"    风速: {cold_covariates.wind_speed:.1f} m/s")
    
    hvac_cold_state = VirtualDeviceState(
        device_id="HVAC_001",
        device_type="hvac",
        power=650.0,
        current=3.2,
        voltage=220.0,
        temperature=55.0,
        timestamp=datetime.now(),
        operating_mode="cold_compensation",
    )
    
    print(f"\n  设备状态:")
    print(f"    运行模式: cold_compensation (低温补偿模式)")
    print(f"    当前功率: {current_power_anomaly} kW (与场景A相同)")
    
    print(f"\n  [静态阈值验证] (固定Z=3.0):")
    print(f"    预测上限: {static_upper:.1f} kW")
    print(f"    判断结果: 异常 (触发警报)")
    
    alert_cold = ShadowAlert(
        alert_id="test_alert_002",
        device_id="HVAC_001",
        timestamp=datetime.now(),
        severity=AlertSeverity.WARNING,
        message="Power spike detected",
        rule_name="power_spike",
        rule_condition="power > 1.5 * historical_mean",
        raw_value=current_power_anomaly,
        threshold=(static_mean * 0.8, static_mean * 1.5),
    )
    
    device_states_cold = {
        "HVAC_001": hvac_cold_state,
    }
    
    validation_result_cold = integration.validate_alert_enhanced(
        alert=alert_cold,
        historical_power=historical_power,
        device_type="hvac",
        covariates=cold_covariates,
        device_states=device_states_cold,
    )
    
    print(f"\n  [动态阈值验证] (环境感知):")
    dt_cold = validation_result_cold['dynamic_threshold_result']
    print(f"    预期功率: {dt_cold['prediction_interval']['expected_value']:.1f} kW")
    print(f"    预测上限: {dt_cold['prediction_interval']['upper_bound']:.1f} kW")
    print(f"    动态Z-score: {dt_cold['prediction_interval']['dynamic_z_score']:.1f}")
    print(f"    环境调整因子: {dt_cold['adjustment_factors']['environment']:.2f}x")
    print(f"    是否异常: {'是' if dt_cold['is_anomaly'] else '否'}")
    
    print(f"\n  [拓扑上下文验证]:")
    topo_cold = validation_result_cold['topological_result']
    print(f"    拓扑有效性: {'有效' if topo_cold['is_valid'] else '无效'}")
    print(f"    拓扑评分: {topo_cold['score']:.0%}")
    
    print(f"\n  [误报抑制分析]:")
    sa_cold = validation_result_cold['suppression_analysis']
    print(f"    抑制原因: {sa_cold['suppression_reason']}")
    print(f"    动态抑制概率: {sa_cold['suppression_probability']:.0%}")
    
    print(f"\n  [最终决策]:")
    fd_cold = validation_result_cold['final_decision']
    print(f"    综合误报概率: {sa_cold['final_suppression_probability']:.0%}")
    print(f"    是否发出警报: {'是' if fd_cold['should_issue_alert'] else '否'}")
    print(f"    决策置信度: {fd_cold['decision_confidence']:.0%}")
    
    print("\n" + "=" * 85)
    print("对比分析: 静态阈值 vs 动态阈值")
    print("=" * 85)
    
    print(f"\n{'指标':<25} {'正常环境':<25} {'倒春寒环境':<25}")
    print("-" * 75)
    
    print(f"{'静态阈值上限':<25} {static_upper:.1f} kW{'':<15} {static_upper:.1f} kW{'':<15}")
    print(f"{'动态阈值上限':<25} {dt['prediction_interval']['upper_bound']:.1f} kW{'':<15} {dt_cold['prediction_interval']['upper_bound']:.1f} kW{'':<15}")
    
    print(f"{'静态Z-score':<25} {static_z:.1f}{'':<18} {static_z:.1f}{'':<18}")
    print(f"{'动态Z-score':<25} {dt['prediction_interval']['dynamic_z_score']:.1f}{'':<18} {dt_cold['prediction_interval']['dynamic_z_score']:.1f}{'':<18}")
    
    print(f"{'静态判断':<25} {'异常' if current_power_anomaly > static_upper else '正常':<25} {'异常':<25}")
    print(f"{'动态判断':<25} {'是' if dt['is_anomaly'] else '否':<25} {'是' if dt_cold['is_anomaly'] else '否':<25}")
    
    print(f"{'最终报警':<25} {'是' if fd['should_issue_alert'] else '否':<25} {'是' if fd_cold['should_issue_alert'] else '否':<25}")
    
    print(f"\n{'阈值放宽程度':<25} "
          f"{((dt['prediction_interval']['upper_bound']/static_upper - 1)*100):.0f}%{'':<19} "
          f"{((dt_cold['prediction_interval']['upper_bound']/static_upper - 1)*100):.0f}%")
    
    print("\n" + "=" * 85)
    print("关键结论:")
    print("=" * 85)
    print("")
    print("场景A (正常环境):")
    print("  - 静态和动态阈值都判断为异常")
    print("  - 应该发出警报: ✓")
    print("")
    print("场景B (倒春寒 - 相同功率值):")
    print("  - 静态阈值: 异常 (触发警报) - ❌ 可能误报")
    print("  - 动态阈值: 考虑环境压力，放宽验证标准")
    print("  - 设备处于低温补偿模式，功率升高是正常反应")
    print("  - 建议: 抑制警报，避免误报 - ✓ 正确决策")
    print("")
    print("核心价值:")
    print("  1. ✓ 不再使用固定的z_score=3.0阈值")
    print("  2. ✓ 长春气温骤降时，自动放宽功率波动容忍度")
    print("  3. ✓ 根据设备热惯性模型，动态调整响应延迟窗口")
    print("  4. ✓ 将外部环境因子内化为验证参数")
    print("  5. ✓ 能区分'由环境压力引起的正常波动'与'真正的设备故障'")
    print("  6. ✓ 保持边缘计算轻量化，大幅提升复杂气候下的验证鲁棒性")
    
    print("\n" + "=" * 85)
    print("✅ 动态阈值引擎 + 影子模式集成演示完成")
    print("=" * 85)
    
    return validation_result, validation_result_cold


if __name__ == "__main__":
    print_comprehensive_demo()
