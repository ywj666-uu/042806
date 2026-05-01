import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from scipy import stats
from scipy.fft import fft, fftfreq
import warnings

warnings.filterwarnings('ignore')

try:
    from tsfresh import extract_features
    from tsfresh.utilities.dataframe_functions import impute
    HAS_TSFRESH = True
except ImportError:
    HAS_TSFRESH = False


@dataclass
class TimeDomainFeatures:
    mean: float = 0.0
    median: float = 0.0
    std: float = 0.0
    variance: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0
    range_val: float = 0.0
    
    skewness: float = 0.0
    kurtosis: float = 0.0
    
    cv: float = 0.0
    rms: float = 0.0
    
    crest_factor: float = 0.0
    shape_factor: float = 0.0
    impulse_factor: float = 0.0
    margin_factor: float = 0.0
    
    volatility: float = 0.0
    trend_slope: float = 0.0
    autocorrelation_lag1: float = 0.0
    
    n_zero_crossings: int = 0
    n_mean_crossings: int = 0
    
    p25: float = 0.0
    p50: float = 0.0
    p75: float = 0.0
    iqr: float = 0.0
    
    energy: float = 0.0
    entropy: float = 0.0


@dataclass
class FrequencyDomainFeatures:
    dominant_frequency: float = 0.0
    dominant_amplitude: float = 0.0
    total_energy: float = 0.0
    
    low_freq_energy: float = 0.0
    mid_freq_energy: float = 0.0
    high_freq_energy: float = 0.0
    
    low_freq_ratio: float = 0.0
    mid_freq_ratio: float = 0.0
    high_freq_ratio: float = 0.0
    
    spectral_centroid: float = 0.0
    spectral_bandwidth: float = 0.0
    spectral_flatness: float = 0.0
    spectral_rolloff: float = 0.0
    
    spectral_entropy: float = 0.0
    spectral_kurtosis: float = 0.0
    spectral_skewness: float = 0.0
    
    peak_count: int = 0
    harmonic_ratio: float = 0.0


@dataclass
class ComprehensiveFeatures:
    time_domain: TimeDomainFeatures = field(default_factory=TimeDomainFeatures)
    frequency_domain: FrequencyDomainFeatures = field(default_factory=FrequencyDomainFeatures)
    
    stationarity_score: float = 0.0
    stationarity_label: str = "unknown"
    
    complexity_score: float = 0.0
    periodicity_score: float = 0.0
    
    recommended_algorithm: str = "threshold"
    algorithm_confidence: float = 0.0
    
    raw_features: Dict[str, float] = field(default_factory=dict)


class TimeDomainFeatureExtractor:
    def __init__(self):
        pass
    
    def extract(self, data: np.ndarray, 
                sampling_rate: float = 1.0) -> TimeDomainFeatures:
        if len(data) < 2:
            return TimeDomainFeatures()
        
        features = TimeDomainFeatures()
        
        n = len(data)
        
        features.mean = float(np.mean(data))
        features.median = float(np.median(data))
        features.std = float(np.std(data, ddof=0))
        features.variance = float(np.var(data, ddof=0))
        features.min_val = float(np.min(data))
        features.max_val = float(np.max(data))
        features.range_val = features.max_val - features.min_val
        
        if len(data) >= 3:
            features.skewness = float(stats.skew(data))
            features.kurtosis = float(stats.kurtosis(data))
        else:
            features.skewness = 0.0
            features.kurtosis = 0.0
        
        if features.mean != 0:
            features.cv = float(features.std / abs(features.mean))
        else:
            features.cv = 0.0
        
        features.rms = float(np.sqrt(np.mean(data ** 2)))
        
        if features.rms > 0:
            features.crest_factor = float(abs(features.max_val) / features.rms)
            features.shape_factor = float(features.rms / (abs(features.mean) + 1e-8))
            features.impulse_factor = float(abs(features.max_val) / (abs(features.mean) + 1e-8))
            features.margin_factor = float(abs(features.max_val) / (np.mean(np.sqrt(abs(data))) ** 2 + 1e-8))
        else:
            features.crest_factor = 0.0
            features.shape_factor = 0.0
            features.impulse_factor = 0.0
            features.margin_factor = 0.0
        
        if n > 1:
            diff = np.diff(data)
            features.volatility = float(np.std(diff, ddof=0))
        
        if n > 1:
            x = np.arange(n)
            try:
                slope, _, _, _, _ = stats.linregress(x, data)
                features.trend_slope = float(slope)
            except Exception:
                features.trend_slope = 0.0
        
        if n > 1:
            autocorr = np.corrcoef(data[:-1], data[1:])[0, 1]
            features.autocorrelation_lag1 = float(autocorr) if not np.isnan(autocorr) else 0.0
        
        if n > 1:
            zero_crossings = np.where(np.diff(np.signbit(data)))[0]
            features.n_zero_crossings = len(zero_crossings)
            
            mean_centered = data - features.mean
            mean_crossings = np.where(np.diff(np.signbit(mean_centered)))[0]
            features.n_mean_crossings = len(mean_crossings)
        
        features.p25 = float(np.percentile(data, 25))
        features.p50 = float(np.percentile(data, 50))
        features.p75 = float(np.percentile(data, 75))
        features.iqr = features.p75 - features.p25
        
        features.energy = float(np.sum(data ** 2))
        
        try:
            normalized = np.abs(data) / (np.sum(np.abs(data)) + 1e-8)
            normalized = normalized[normalized > 0]
            features.entropy = float(-np.sum(normalized * np.log2(normalized)))
        except Exception:
            features.entropy = 0.0
        
        return features


class FrequencyDomainFeatureExtractor:
    def __init__(self):
        pass
    
    def extract(self, data: np.ndarray,
                sampling_rate: float = 1.0) -> FrequencyDomainFeatures:
        if len(data) < 4:
            return FrequencyDomainFeatures()
        
        features = FrequencyDomainFeatures()
        
        n = len(data)
        fft_vals = fft(data)
        fft_freqs = fftfreq(n, 1.0 / sampling_rate)
        
        positive_freq_mask = fft_freqs >= 0
        fft_mag = np.abs(fft_vals[positive_freq_mask])
        fft_freqs_pos = fft_freqs[positive_freq_mask]
        
        if len(fft_mag) > 0:
            dominant_idx = np.argmax(fft_mag)
            features.dominant_frequency = float(fft_freqs_pos[dominant_idx])
            features.dominant_amplitude = float(fft_mag[dominant_idx])
        
        features.total_energy = float(np.sum(fft_mag ** 2))
        
        if len(fft_freqs_pos) > 0:
            nyquist = sampling_rate / 2
            
            low_mask = fft_freqs_pos < nyquist * 0.1
            mid_mask = (fft_freqs_pos >= nyquist * 0.1) & (fft_freqs_pos < nyquist * 0.5)
            high_mask = fft_freqs_pos >= nyquist * 0.5
            
            features.low_freq_energy = float(np.sum(fft_mag[low_mask] ** 2))
            features.mid_freq_energy = float(np.sum(fft_mag[mid_mask] ** 2))
            features.high_freq_energy = float(np.sum(fft_mag[high_mask] ** 2))
            
            total = features.total_energy + 1e-8
            features.low_freq_ratio = features.low_freq_energy / total
            features.mid_freq_ratio = features.mid_freq_energy / total
            features.high_freq_ratio = features.high_freq_energy / total
        
        if len(fft_mag) > 1 and np.sum(fft_mag) > 0:
            normalized_mag = fft_mag / (np.sum(fft_mag) + 1e-8)
            
            features.spectral_centroid = float(np.sum(fft_freqs_pos * normalized_mag))
            
            deviation = np.sqrt(np.sum(((fft_freqs_pos - features.spectral_centroid) ** 2) * normalized_mag))
            features.spectral_bandwidth = float(deviation)
            
            geometric_mean = np.exp(np.mean(np.log(normalized_mag + 1e-10)))
            arithmetic_mean = np.mean(normalized_mag)
            features.spectral_flatness = float(geometric_mean / (arithmetic_mean + 1e-8))
            
            cumsum = np.cumsum(normalized_mag)
            rolloff_threshold = 0.85 * np.sum(normalized_mag)
            rolloff_idx = np.where(cumsum >= rolloff_threshold)[0]
            if len(rolloff_idx) > 0:
                features.spectral_rolloff = float(fft_freqs_pos[rolloff_idx[0]])
            else:
                features.spectral_rolloff = float(fft_freqs_pos[-1]) if len(fft_freqs_pos) > 0 else 0.0
            
            prob = normalized_mag + 1e-10
            prob = prob / np.sum(prob)
            features.spectral_entropy = float(-np.sum(prob * np.log2(prob)))
            
            if len(fft_mag) >= 4:
                features.spectral_skewness = float(stats.skew(fft_mag))
                features.spectral_kurtosis = float(stats.kurtosis(fft_mag))
            else:
                features.spectral_skewness = 0.0
                features.spectral_kurtosis = 0.0
        
        if len(fft_mag) > 2:
            peaks = []
            for i in range(1, len(fft_mag) - 1):
                if fft_mag[i] > fft_mag[i-1] and fft_mag[i] > fft_mag[i+1]:
                    if fft_mag[i] > np.mean(fft_mag) * 1.5:
                        peaks.append(i)
            features.peak_count = len(peaks)
        
        return features


class StationarityAnalyzer:
    def __init__(self):
        pass
    
    def analyze(self, data: np.ndarray, 
                window_size: int = 50) -> Tuple[float, str]:
        if len(data) < window_size * 2:
            return 0.5, "unknown"
        
        n_windows = len(data) // window_size
        window_means = []
        window_stds = []
        
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            window = data[start:end]
            window_means.append(np.mean(window))
            window_stds.append(np.std(window, ddof=0))
        
        if len(window_means) < 2:
            return 0.5, "unknown"
        
        mean_variation = np.std(window_means, ddof=0) / (np.mean(window_means) + 1e-8)
        std_variation = np.std(window_stds, ddof=0) / (np.mean(window_stds) + 1e-8)
        
        adf_stat = self._simple_adf(data)
        
        stationarity_score = 1.0 - (mean_variation + std_variation) / 2.0
        stationarity_score = max(0.0, min(1.0, stationarity_score))
        
        if adf_stat < -2.5:
            stationarity_score = min(1.0, stationarity_score + 0.2)
        
        if stationarity_score > 0.8:
            label = "stationary"
        elif stationarity_score > 0.5:
            label = "weakly_stationary"
        else:
            label = "non_stationary"
        
        return float(stationarity_score), label
    
    def _simple_adf(self, data: np.ndarray) -> float:
        if len(data) < 10:
            return 0.0
        
        diff = np.diff(data)
        lagged = data[:-1]
        
        try:
            slope, _, _, _, _ = stats.linregress(lagged, diff)
            return float(slope)
        except Exception:
            return 0.0


class ComplexityAnalyzer:
    def __init__(self):
        pass
    
    def analyze(self, data: np.ndarray) -> float:
        if len(data) < 10:
            return 0.5
        
        normalized = (data - np.mean(data)) / (np.std(data, ddof=0) + 1e-8)
        
        symbolic = self._symbolize(normalized, n_bins=4)
        
        lz_complexity = self._lempel_ziv_complexity(symbolic)
        
        n = len(symbolic)
        if n > 0:
            normalized_complexity = lz_complexity / (n / np.log2(n + 1e-8) + 1e-8)
        else:
            normalized_complexity = 0.0
        
        diff = np.diff(normalized)
        n_changes = np.sum(np.abs(np.diff(np.signbit(diff))))
        
        change_ratio = n_changes / len(diff) if len(diff) > 0 else 0.0
        
        complexity_score = (normalized_complexity + change_ratio) / 2.0
        complexity_score = max(0.0, min(1.0, complexity_score))
        
        return float(complexity_score)
    
    def _symbolize(self, data: np.ndarray, n_bins: int = 4) -> str:
        percentiles = np.percentile(data, np.linspace(0, 100, n_bins + 1))
        
        symbols = []
        for val in data:
            for i in range(n_bins):
                if percentiles[i] <= val <= percentiles[i + 1]:
                    symbols.append(chr(ord('A') + i))
                    break
        
        return ''.join(symbols)
    
    def _lempel_ziv_complexity(self, sequence: str) -> int:
        if not sequence:
            return 0
        
        n = len(sequence)
        i = 0
        complexity = 1
        
        while i < n - 1:
            for j in range(i + 1, n):
                substring = sequence[i:j]
                remaining = sequence[j:]
                if substring not in remaining:
                    complexity += 1
                    i = j - 1
                    break
            i += 1
        
        return complexity


class PeriodicityAnalyzer:
    def __init__(self):
        pass
    
    def analyze(self, data: np.ndarray,
                sampling_rate: float = 1.0) -> float:
        if len(data) < 20:
            return 0.0
        
        n = len(data)
        fft_vals = fft(data)
        fft_mag = np.abs(fft_vals[:n // 2])
        
        if len(fft_mag) < 2:
            return 0.0
        
        dominant_idx = np.argmax(fft_mag)
        dominant_amplitude = fft_mag[dominant_idx]
        total_energy = np.sum(fft_mag)
        
        if total_energy > 0:
            periodicity_score = dominant_amplitude / (total_energy / len(fft_mag))
            periodicity_score = periodicity_score / 10.0
            periodicity_score = max(0.0, min(1.0, periodicity_score))
        else:
            periodicity_score = 0.0
        
        return float(periodicity_score)


class AlgorithmSelector:
    ALGORITHM_THRESHOLD = "threshold"
    ALGORITHM_ZSCORE = "zscore"
    ALGORITHM_MOVING_AVERAGE = "moving_average"
    ALGORITHM_ISOLATION_FOREST = "lightweight_iforest"
    
    def __init__(self):
        pass
    
    def select(self, features: ComprehensiveFeatures) -> Tuple[str, float]:
        stationarity = features.stationarity_score
        complexity = features.complexity_score
        periodicity = features.periodicity_score
        
        time_features = features.time_domain
        
        cv = time_features.cv
        volatility = time_features.volatility
        trend_slope = abs(time_features.trend_slope)
        
        confidence = 0.5
        
        if stationarity > 0.8:
            if cv < 0.1 and volatility < time_features.mean * 0.05:
                algorithm = self.ALGORITHM_THRESHOLD
                confidence = 0.9
            elif cv < 0.3:
                algorithm = self.ALGORITHM_MOVING_AVERAGE
                confidence = 0.8
            else:
                algorithm = self.ALGORITHM_ZSCORE
                confidence = 0.7
        
        elif stationarity > 0.5:
            if periodicity > 0.3:
                algorithm = self.ALGORITHM_MOVING_AVERAGE
                confidence = 0.75
            else:
                algorithm = self.ALGORITHM_ZSCORE
                confidence = 0.65
        
        else:
            if trend_slope > 0.01 or complexity > 0.6:
                algorithm = self.ALGORITHM_ISOLATION_FOREST
                confidence = 0.6
            else:
                algorithm = self.ALGORITHM_ZSCORE
                confidence = 0.55
        
        return algorithm, confidence


class ComprehensiveFeatureExtractor:
    def __init__(self, use_tsfresh: bool = False):
        self.use_tsfresh = use_tsfresh and HAS_TSFRESH
        
        self.time_extractor = TimeDomainFeatureExtractor()
        self.freq_extractor = FrequencyDomainFeatureExtractor()
        self.stationarity_analyzer = StationarityAnalyzer()
        self.complexity_analyzer = ComplexityAnalyzer()
        self.periodicity_analyzer = PeriodicityAnalyzer()
        self.algorithm_selector = AlgorithmSelector()
    
    def extract_from_series(self, data: np.ndarray,
                             sampling_rate: float = 1.0) -> ComprehensiveFeatures:
        features = ComprehensiveFeatures()
        
        features.time_domain = self.time_extractor.extract(data, sampling_rate)
        features.frequency_domain = self.freq_extractor.extract(data, sampling_rate)
        
        features.stationarity_score, features.stationarity_label = \
            self.stationarity_analyzer.analyze(data)
        
        features.complexity_score = self.complexity_analyzer.analyze(data)
        features.periodicity_score = self.periodicity_analyzer.analyze(data, sampling_rate)
        
        features.recommended_algorithm, features.algorithm_confidence = \
            self.algorithm_selector.select(features)
        
        features.raw_features = self._to_flat_dict(features)
        
        return features
    
    def extract_from_dataframe(self, df: pd.DataFrame,
                                value_col: str = "power",
                                timestamp_col: str = "timestamp",
                                device_col: str = "device_id",
                                sampling_rate: float = 1.0) -> Dict[str, ComprehensiveFeatures]:
        if device_col not in df.columns:
            raise ValueError(f"Required column '{device_col}' not found in DataFrame")
        
        if value_col not in df.columns:
            raise ValueError(f"Required column '{value_col}' not found in DataFrame")
        
        results = {}
        
        for device_id, group in df.groupby(device_col):
            if timestamp_col in group.columns:
                group = group.sort_values(timestamp_col)
            
            data = group[value_col].values
            
            if len(data) >= 10:
                features = self.extract_from_series(data, sampling_rate)
                results[device_id] = features
        
        return results
    
    def _to_flat_dict(self, features: ComprehensiveFeatures) -> Dict[str, float]:
        flat = {}
        
        for attr_name in dir(features.time_domain):
            if not attr_name.startswith('_') and not callable(getattr(features.time_domain, attr_name)):
                val = getattr(features.time_domain, attr_name)
                if isinstance(val, (int, float, np.integer, np.floating)):
                    flat[f"time_{attr_name}"] = float(val)
        
        for attr_name in dir(features.frequency_domain):
            if not attr_name.startswith('_') and not callable(getattr(features.frequency_domain, attr_name)):
                val = getattr(features.frequency_domain, attr_name)
                if isinstance(val, (int, float, np.integer, np.floating)):
                    flat[f"freq_{attr_name}"] = float(val)
        
        flat["stationarity_score"] = features.stationarity_score
        flat["complexity_score"] = features.complexity_score
        flat["periodicity_score"] = features.periodicity_score
        flat["algorithm_confidence"] = features.algorithm_confidence
        
        return flat


def validate_dataframe(df: pd.DataFrame,
                        required_cols: List[str] = None,
                        timestamp_col: str = "timestamp",
                        power_col: str = "power") -> bool:
    if required_cols is None:
        required_cols = [timestamp_col, power_col]
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if timestamp_col in df.columns:
        try:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="raise")
        except Exception as e:
            raise ValueError(f"Invalid timestamp format: {e}")
    
    if power_col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[power_col]):
            raise ValueError(f"Power column '{power_col}' must be numeric")
    
    return True


def print_feature_summary(features: ComprehensiveFeatures, device_id: str = "Unknown"):
    print("\n" + "=" * 60)
    print(f"特征提取结果 - 设备: {device_id}")
    print("=" * 60)
    
    tf = features.time_domain
    print("\n【时域特征】")
    print(f"  均值: {tf.mean:.2f} | 标准差: {tf.std:.2f} | CV: {tf.cv:.3f}")
    print(f"  偏度: {tf.skewness:.3f} | 峰度: {tf.kurtosis:.3f}")
    print(f"  波动率: {tf.volatility:.3f} | 趋势斜率: {tf.trend_slope:.6f}")
    print(f"  自相关系数(lag1): {tf.autocorrelation_lag1:.3f}")
    
    ff = features.frequency_domain
    print("\n【频域特征】")
    print(f"  主频率: {ff.dominant_frequency:.3f} Hz | 幅值: {ff.dominant_amplitude:.3f}")
    print(f"  低频占比: {ff.low_freq_ratio:.2%} | 中频: {ff.mid_freq_ratio:.2%} | 高频: {ff.high_freq_ratio:.2%}")
    print(f"  谱中心: {ff.spectral_centroid:.3f} | 谱平坦度: {ff.spectral_flatness:.3f}")
    
    print("\n【高级分析】")
    print(f"  平稳性: {features.stationarity_score:.3f} ({features.stationarity_label})")
    print(f"  复杂度: {features.complexity_score:.3f}")
    print(f"  周期性: {features.periodicity_score:.3f}")
    
    print("\n【算法推荐】")
    print(f"  推荐算法: {features.recommended_algorithm}")
    print(f"  置信度: {features.algorithm_confidence:.2%}")
    
    print("=" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print("时序特征提取模块测试")
    print("=" * 60)
    
    np.random.seed(42)
    
    print("\n[1] 生成测试数据...")
    
    n = 500
    t = np.arange(n)
    
    stationary_data = np.random.normal(100, 5, n)
    
    trend_data = 100 + 0.1 * t + np.random.normal(0, 3, n)
    
    periodic_data = 100 + 20 * np.sin(2 * np.pi * t / 50) + np.random.normal(0, 3, n)
    
    complex_data = np.zeros(n)
    current = 100
    for i in range(n):
        if np.random.random() < 0.1:
            current += np.random.choice([-20, 20])
        current += np.random.normal(0, 2)
        complex_data[i] = current
    
    extractor = ComprehensiveFeatureExtractor()
    
    print("\n[2] 平稳数据分析...")
    stationary_features = extractor.extract_from_series(stationary_data)
    print_feature_summary(stationary_features, "Stationary Data")
    
    print("\n[3] 趋势数据分析...")
    trend_features = extractor.extract_from_series(trend_data)
    print_feature_summary(trend_features, "Trend Data")
    
    print("\n[4] 周期数据分析...")
    periodic_features = extractor.extract_from_series(periodic_data)
    print_feature_summary(periodic_features, "Periodic Data")
    
    print("\n[5] 复杂数据分析...")
    complex_features = extractor.extract_from_series(complex_data)
    print_feature_summary(complex_features, "Complex Data")
    
    print("\n" + "=" * 60)
    print("✅ 时序特征提取模块测试完成")
    print("=" * 60)
