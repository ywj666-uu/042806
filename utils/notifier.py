import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd

from utils.config import config


class ConsoleNotifier:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self._setup_logger()
    
    def _setup_logger(self):
        log_level = self.config.get('log_level', 'INFO')
        log_format = self.config.get(
            'log_format',
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        self.logger = logging.getLogger('EnergyAlert')
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(getattr(logging, log_level.upper()))
            formatter = logging.Formatter(log_format)
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def notify(self, message: str, level: str = 'INFO') -> None:
        log_method = getattr(self.logger, level.lower(), self.logger.info)
        log_method(message)
    
    def alert_anomaly(self, device_id: str, timestamp: datetime, 
                       value: float, anomaly_details: Dict[str, Any]) -> None:
        message = (
            f"[能耗异常预警] 设备: {device_id} | "
            f"时间: {timestamp.strftime('%Y-%m-%d %H:%M:%S')} | "
            f"功率值: {value:.2f} | "
            f"详情: {anomaly_details}"
        )
        self.notify(message, level='WARNING')


class EmailNotifier:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        
        self.smtp_server = self.config.get('smtp_server', 'smtp.example.com')
        self.smtp_port = self.config.get('smtp_port', 587)
        self.sender = self.config.get('sender', 'alert@example.com')
        self.recipients = self.config.get('recipients', [])
        self.password = self.config.get('password', '')
        self.use_tls = self.config.get('use_tls', True)
        self.subject = self.config.get('subject', '[能耗预警] 检测到异常能耗模式')
    
    def send_email(self, subject: str, body: str) -> bool:
        if not self.recipients:
            return False
        
        msg = MIMEMultipart()
        msg['From'] = self.sender
        msg['To'] = ', '.join(self.recipients)
        msg['Subject'] = subject
        
        msg.attach(MIMEText(body, 'plain', 'utf-8'))
        
        try:
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                if self.use_tls:
                    server.starttls()
                if self.password:
                    server.login(self.sender, self.password)
                server.send_message(msg)
            return True
        except Exception as e:
            print(f"邮件发送失败: {e}")
            return False
    
    def alert_anomaly(self, device_id: str, timestamp: datetime,
                       value: float, anomaly_details: Dict[str, Any]) -> bool:
        subject = self.subject
        
        body = f"""
能耗异常预警通知

检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

异常详情:
- 设备ID: {device_id}
- 异常时间: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}
- 异常功率值: {value:.2f}

异常指标:
"""
        for key, val in anomaly_details.items():
            if isinstance(val, float):
                body += f"- {key}: {val:.4f}\n"
            else:
                body += f"- {key}: {val}\n"
        
        body += """
请及时检查设备运行状态，排查能耗异常原因。

此致
智能能耗预警系统
"""
        
        return self.send_email(subject, body.strip())


class AlertManager:
    def __init__(self, config_path: Optional[str] = None):
        if not config._initialized:
            config.load(config_path)
        
        alert_config = config.alert
        
        console_config = alert_config.get('console', {})
        self.console_enabled = console_config.get('enabled', True)
        self.console_notifier = ConsoleNotifier(console_config) if self.console_enabled else None
        
        email_config = alert_config.get('email', {})
        self.email_enabled = email_config.get('enabled', False)
        self.email_notifier = EmailNotifier(email_config) if self.email_enabled else None
        
        self._alert_history: List[Dict[str, Any]] = []
    
    def alert(self, device_id: str, timestamp: datetime,
              value: float, anomaly_details: Dict[str, Any]) -> None:
        alert_record = {
            'device_id': device_id,
            'timestamp': timestamp,
            'value': value,
            'details': anomaly_details,
            'alert_time': datetime.now()
        }
        self._alert_history.append(alert_record)
        
        if self.console_enabled and self.console_notifier:
            self.console_notifier.alert_anomaly(device_id, timestamp, value, anomaly_details)
        
        if self.email_enabled and self.email_notifier:
            self.email_notifier.alert_anomaly(device_id, timestamp, value, anomaly_details)
    
    def alert_batch(self, anomalies: pd.DataFrame, device_id: str = 'unknown') -> int:
        alert_count = 0
        for idx, row in anomalies.iterrows():
            timestamp = idx if hasattr(idx, 'strftime') else pd.to_datetime(idx)
            value = row.get('value', 0.0)
            
            details = {}
            for col in ['z_score', 'deviation', 'anomaly_score', 'moving_average', 
                       'upper_bound', 'lower_bound']:
                if col in row.index:
                    details[col] = row[col]
            
            self.alert(device_id, timestamp, value, details)
            alert_count += 1
        
        return alert_count
    
    @property
    def alert_history(self) -> List[Dict[str, Any]]:
        return self._alert_history.copy()
    
    def get_alert_count(self) -> int:
        return len(self._alert_history)
    
    def clear_history(self) -> None:
        self._alert_history.clear()
