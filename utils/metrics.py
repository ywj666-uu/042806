from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class ClassificationMetrics:
    true_positives: int = 0
    false_positives: int = 0
    true_negatives: int = 0
    false_negatives: int = 0
    
    @property
    def total_samples(self) -> int:
        return self.true_positives + self.false_positives + self.true_negatives + self.false_negatives
    
    @property
    def accuracy(self) -> float:
        total = self.total_samples
        if total == 0:
            return 0.0
        return (self.true_positives + self.true_negatives) / total
    
    @property
    def precision(self) -> float:
        denominator = self.true_positives + self.false_positives
        if denominator == 0:
            return 0.0
        return self.true_positives / denominator
    
    @property
    def recall(self) -> float:
        denominator = self.true_positives + self.false_negatives
        if denominator == 0:
            return 0.0
        return self.true_positives / denominator
    
    @property
    def f1_score(self) -> float:
        precision = self.precision
        recall = self.recall
        denominator = precision + recall
        if denominator == 0:
            return 0.0
        return 2 * (precision * recall) / denominator
    
    @property
    def specificity(self) -> float:
        denominator = self.true_negatives + self.false_positives
        if denominator == 0:
            return 0.0
        return self.true_negatives / denominator
    
    @property
    def false_positive_rate(self) -> float:
        return 1.0 - self.specificity
    
    @property
    def confusion_matrix(self) -> List[List[int]]:
        return [
            [self.true_negatives, self.false_positives],
            [self.false_negatives, self.true_positives]
        ]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "total_samples": self.total_samples,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "specificity": self.specificity,
            "false_positive_rate": self.false_positive_rate,
            "confusion_matrix": self.confusion_matrix,
        }


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationMetrics:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have the same length. "
                         f"Got {len(y_true)} and {len(y_pred)}.")
    
    true_positives = int(np.sum((y_true == 1) & (y_pred == 1)))
    false_positives = int(np.sum((y_true == 0) & (y_pred == 1)))
    true_negatives = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_negatives = int(np.sum((y_true == 1) & (y_pred == 0)))
    
    return ClassificationMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
    )


def calculate_metrics_from_dataframe(
    df: pd.DataFrame,
    ground_truth_col: str = "is_anomaly",
    prediction_col: str = "is_anomaly_pred",
) -> ClassificationMetrics:
    if ground_truth_col not in df.columns:
        raise ValueError(f"Ground truth column '{ground_truth_col}' not found in DataFrame")
    if prediction_col not in df.columns:
        raise ValueError(f"Prediction column '{prediction_col}' not found in DataFrame")
    
    y_true = df[ground_truth_col].values
    y_pred = df[prediction_col].values
    
    return calculate_metrics(y_true, y_pred)


def aggregate_metrics(metrics_list: List[ClassificationMetrics]) -> ClassificationMetrics:
    total_tp = sum(m.true_positives for m in metrics_list)
    total_fp = sum(m.false_positives for m in metrics_list)
    total_tn = sum(m.true_negatives for m in metrics_list)
    total_fn = sum(m.false_negatives for m in metrics_list)
    
    return ClassificationMetrics(
        true_positives=total_tp,
        false_positives=total_fp,
        true_negatives=total_tn,
        false_negatives=total_fn,
    )


def calculate_per_device_metrics(
    df: pd.DataFrame,
    device_col: str = "device_id",
    ground_truth_col: str = "is_anomaly",
    prediction_col: str = "is_anomaly_pred",
) -> Dict[str, ClassificationMetrics]:
    devices = df[device_col].unique()
    per_device_metrics = {}
    
    for device_id in devices:
        device_df = df[df[device_col] == device_id]
        metrics = calculate_metrics_from_dataframe(
            device_df, ground_truth_col, prediction_col
        )
        per_device_metrics[device_id] = metrics
    
    return per_device_metrics


def print_metrics_report(metrics: ClassificationMetrics, title: str = "Metrics Report"):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    
    print(f"\nConfusion Matrix:")
    print(f"  TN: {metrics.true_negatives}  FP: {metrics.false_positives}")
    print(f"  FN: {metrics.false_negatives}  TP: {metrics.true_positives}")
    
    print(f"\nClassification Metrics:")
    print(f"  Total Samples: {metrics.total_samples}")
    print(f"  Accuracy:      {metrics.accuracy:.4f}")
    print(f"  Precision:     {metrics.precision:.4f}")
    print(f"  Recall:        {metrics.recall:.4f}")
    print(f"  F1-Score:      {metrics.f1_score:.4f}")
    print(f"  Specificity:   {metrics.specificity:.4f}")
    
    print("=" * 50)


def generate_evaluation_report(
    overall_metrics: ClassificationMetrics,
    per_device_metrics: Dict[str, ClassificationMetrics],
    dataset_info: Dict[str, Any] = None,
) -> Dict[str, Any]:
    report = {
        "dataset_info": dataset_info or {},
        "overall_metrics": overall_metrics.to_dict(),
        "per_device_metrics": {
            device_id: metrics.to_dict()
            for device_id, metrics in per_device_metrics.items()
        },
    }
    
    return report
