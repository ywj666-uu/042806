import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')

try:
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.figure import Figure
    from matplotlib.axes import Axes
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


@dataclass
class VisualizationConfig:
    figsize: Tuple[int, int] = (14, 8)
    dpi: int = 100
    style: str = 'seaborn-v0_8'
    colors: Dict[str, str] = None
    
    def __post_init__(self):
        if self.colors is None:
            self.colors = {
                'normal': '#1f77b4',
                'anomaly_true': '#ff4b5c',
                'anomaly_pred': '#ffa500',
                'anomaly_both': '#9400d3',
                'grid': '#e0e0e0',
                'text': '#333333',
            }


class EnergyVisualizer:
    def __init__(self, config: Optional[VisualizationConfig] = None):
        if not HAS_MATPLOTLIB:
            raise ImportError("matplotlib is required for visualization. "
                            "Install with: pip install matplotlib")
        
        self.config = config or VisualizationConfig()
        plt.style.use(self.config.style)
        
        self.fig: Optional[Figure] = None
        self.axes: Optional[Dict[str, Axes]] = None
        self.anim: Optional[animation.FuncAnimation] = None
    
    def _setup_figure(self, n_devices: int) -> Tuple[Figure, Dict[str, Axes]]:
        n_rows = min(n_devices + 1, 6)
        
        fig = plt.figure(figsize=self.config.figsize, dpi=self.config.dpi)
        
        axes = {}
        
        gs = fig.add_gridspec(n_rows, 2, height_ratios=[1] * n_rows, width_ratios=[3, 1])
        
        for i in range(n_devices):
            axes[f'device_{i}'] = fig.add_subplot(gs[i, 0])
        
        axes['metrics'] = fig.add_subplot(gs[0, 1])
        
        if n_devices > 1:
            axes['overview'] = fig.add_subplot(gs[1:, 1])
        
        fig.tight_layout()
        
        return fig, axes
    
    def plot_comparison(
        self,
        timestamps: np.ndarray,
        power_values: np.ndarray,
        true_anomalies: np.ndarray,
        pred_anomalies: np.ndarray,
        device_name: str = "Device",
        ax: Optional[Axes] = None,
        show: bool = True,
    ) -> Axes:
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = self.config.colors
        
        normal_mask = (true_anomalies == 0) & (pred_anomalies == 0)
        true_only_mask = (true_anomalies == 1) & (pred_anomalies == 0)
        pred_only_mask = (true_anomalies == 0) & (pred_anomalies == 1)
        both_mask = (true_anomalies == 1) & (pred_anomalies == 1)
        
        ax.plot(timestamps, power_values, color=colors['normal'], 
                alpha=0.6, linewidth=1, label='Power')
        
        if np.any(true_only_mask):
            ax.scatter(timestamps[true_only_mask], power_values[true_only_mask],
                      color=colors['anomaly_true'], s=60, marker='o', zorder=5,
                      label='True Anomaly (Not Detected)')
        
        if np.any(pred_only_mask):
            ax.scatter(timestamps[pred_only_mask], power_values[pred_only_mask],
                      color=colors['anomaly_pred'], s=60, marker='^', zorder=5,
                      label='False Positive')
        
        if np.any(both_mask):
            ax.scatter(timestamps[both_mask], power_values[both_mask],
                      color=colors['anomaly_both'], s=80, marker='*', zorder=6,
                      label='True Positive (Correctly Detected)')
        
        ax.set_xlabel('Time Step', fontsize=10)
        ax.set_ylabel('Power', fontsize=10)
        ax.set_title(f'{device_name} - Power vs Anomalies', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return ax
    
    def plot_metrics_barchart(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        ax: Optional[Axes] = None,
        show: bool = True,
    ) -> Axes:
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        devices = list(metrics_dict.keys())
        metrics = ['precision', 'recall', 'f1_score']
        
        x = np.arange(len(devices))
        width = 0.25
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for i, metric in enumerate(metrics):
            values = [metrics_dict[device].get(metric, 0) for device in devices]
            ax.bar(x + i * width, values, width, label=metric.replace('_', ' ').title(),
                  color=colors[i], alpha=0.7)
        
        ax.set_xlabel('Devices', fontsize=10)
        ax.set_ylabel('Score', fontsize=10)
        ax.set_title('Detection Performance by Device', fontsize=12, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(devices, rotation=45, ha='right')
        ax.set_ylim(0, 1.1)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        for i, device in enumerate(devices):
            f1 = metrics_dict[device].get('f1_score', 0)
            ax.annotate(f'F1: {f1:.2f}',
                       xy=(i + width, f1 + 0.02),
                       ha='center', fontsize=8, fontweight='bold')
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return ax
    
    def plot_confusion_matrix_heatmap(
        self,
        tp: int,
        fp: int,
        tn: int,
        fn: int,
        ax: Optional[Axes] = None,
        show: bool = True,
    ) -> Axes:
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 5))
        
        cm = np.array([[tn, fp], [fn, tp]])
        
        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Normal', 'Anomaly'])
        ax.set_yticklabels(['Normal', 'Anomaly'])
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, format(cm[i, j], 'd'),
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black",
                       fontsize=14, fontweight='bold')
        
        labels = [['TN', 'FP'], ['FN', 'TP']]
        for i in range(2):
            for j in range(2):
                ax.annotate(f'\n({labels[i][j]})',
                           xy=(j, i),
                           ha="center", va="center",
                           color="white" if cm[i, j] > thresh else "black",
                           fontsize=8)
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return ax
    
    def create_dashboard(
        self,
        devices_data: Dict[str, Dict[str, Any]],
        overall_metrics: Optional[Dict[str, Any]] = None,
        show: bool = True,
        save_path: Optional[str] = None,
    ) -> Figure:
        n_devices = len(devices_data)
        
        fig = plt.figure(figsize=(16, 4 + n_devices * 3), dpi=self.config.dpi)
        
        main_gs = fig.add_gridspec(2, 2, height_ratios=[1, 2], width_ratios=[3, 1], hspace=0.3)
        
        metrics_ax = fig.add_subplot(main_gs[0, 1])
        cm_ax = fig.add_subplot(main_gs[1, 1])
        
        devices_gs = main_gs[0:2, 0].subgridspec(n_devices, 1, hspace=0.4)
        
        device_axes = {}
        metrics_dict = {}
        
        for i, (device_name, data) in enumerate(devices_data.items()):
            device_ax = fig.add_subplot(devices_gs[i, 0])
            device_axes[device_name] = device_ax
            
            self.plot_comparison(
                timestamps=data.get('timestamps', np.arange(len(data['power']))),
                power_values=data['power'],
                true_anomalies=data['true_anomalies'],
                pred_anomalies=data['pred_anomalies'],
                device_name=device_name,
                ax=device_ax,
                show=False,
            )
            
            metrics_dict[device_name] = {
                'precision': data.get('precision', 0),
                'recall': data.get('recall', 0),
                'f1_score': data.get('f1_score', 0),
            }
        
        self.plot_metrics_barchart(metrics_dict, ax=metrics_ax, show=False)
        
        if overall_metrics:
            self.plot_confusion_matrix_heatmap(
                tp=overall_metrics.get('true_positives', 0),
                fp=overall_metrics.get('false_positives', 0),
                tn=overall_metrics.get('true_negatives', 0),
                fn=overall_metrics.get('false_negatives', 0),
                ax=cm_ax,
                show=False,
            )
        
        fig.suptitle('Energy Anomaly Detection Dashboard', fontsize=16, fontweight='bold', y=0.995)
        
        if save_path:
            plt.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            print(f"Dashboard saved to: {save_path}")
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return fig
    
    def create_animation(
        self,
        timestamps: np.ndarray,
        power_values: np.ndarray,
        true_anomalies: np.ndarray,
        pred_anomalies: np.ndarray,
        device_name: str = "Device",
        window_size: int = 100,
        interval: int = 50,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> animation.FuncAnimation:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        colors = self.config.colors
        
        line_normal, = ax.plot([], [], color=colors['normal'], 
                               alpha=0.6, linewidth=1.5, label='Power')
        
        scatter_true = ax.scatter([], [], color=colors['anomaly_true'], 
                                  s=60, marker='o', zorder=5, label='True Anomaly')
        scatter_pred = ax.scatter([], [], color=colors['anomaly_pred'], 
                                  s=60, marker='^', zorder=5, label='Predicted')
        scatter_both = ax.scatter([], [], color=colors['anomaly_both'], 
                                  s=80, marker='*', zorder=6, label='Correct')
        
        ax.set_xlabel('Time Step', fontsize=10)
        ax.set_ylabel('Power', fontsize=10)
        ax.set_title(f'{device_name} - Real-time Anomaly Detection', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        text_info = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                           fontsize=9)
        
        n_total = len(timestamps)
        
        def init():
            ax.set_xlim(0, window_size)
            ax.set_ylim(np.min(power_values) * 0.9, np.max(power_values) * 1.1)
            line_normal.set_data([], [])
            scatter_true.set_offsets(np.empty((0, 2)))
            scatter_pred.set_offsets(np.empty((0, 2)))
            scatter_both.set_offsets(np.empty((0, 2)))
            text_info.set_text('')
            return line_normal, scatter_true, scatter_pred, scatter_both, text_info
        
        def update(frame):
            start_idx = max(0, frame - window_size // 2)
            end_idx = min(start_idx + window_size, n_total)
            
            if end_idx - start_idx < window_size:
                start_idx = max(0, end_idx - window_size)
            
            x_data = timestamps[start_idx:end_idx]
            y_data = power_values[start_idx:end_idx]
            true_data = true_anomalies[start_idx:end_idx]
            pred_data = pred_anomalies[start_idx:end_idx]
            
            line_normal.set_data(x_data, y_data)
            
            true_only = (true_data == 1) & (pred_data == 0)
            pred_only = (true_data == 0) & (pred_data == 1)
            both = (true_data == 1) & (pred_data == 1)
            
            if np.any(true_only):
                scatter_true.set_offsets(np.column_stack([x_data[true_only], y_data[true_only]]))
            else:
                scatter_true.set_offsets(np.empty((0, 2)))
            
            if np.any(pred_only):
                scatter_pred.set_offsets(np.column_stack([x_data[pred_only], y_data[pred_only]]))
            else:
                scatter_pred.set_offsets(np.empty((0, 2)))
            
            if np.any(both):
                scatter_both.set_offsets(np.column_stack([x_data[both], y_data[both]]))
            else:
                scatter_both.set_offsets(np.empty((0, 2)))
            
            ax.set_xlim(x_data[0], x_data[-1])
            
            tp = np.sum(both)
            fp = np.sum(pred_only)
            fn = np.sum(true_only)
            tn = len(x_data) - tp - fp - fn
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            info_text = (
                f"Step: {frame}/{n_total-1}\n"
                f"TP: {tp} | FP: {fp} | FN: {fn} | TN: {tn}\n"
                f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}"
            )
            text_info.set_text(info_text)
            
            return line_normal, scatter_true, scatter_pred, scatter_both, text_info
        
        self.anim = animation.FuncAnimation(
            fig, update, init_func=init,
            frames=n_total, interval=interval, blit=False, repeat=True
        )
        
        if save_path:
            writer = animation.FFMpegWriter(fps=30, metadata=dict(artist='EnergyBenchmark'), bitrate=1800)
            self.anim.save(save_path, writer=writer)
            print(f"Animation saved to: {save_path}")
        
        if show:
            plt.tight_layout()
            plt.show()
        
        return self.anim


def quick_visualize(
    power: np.ndarray,
    true_anomalies: np.ndarray,
    pred_anomalies: np.ndarray,
    title: str = "Anomaly Detection Results",
    save_path: Optional[str] = None,
):
    if not HAS_MATPLOTLIB:
        print("matplotlib is required for visualization. Install with: pip install matplotlib")
        return
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    ax1 = axes[0]
    steps = np.arange(len(power))
    
    ax1.plot(steps, power, 'b-', alpha=0.5, label='Power')
    
    true_idx = np.where(true_anomalies == 1)[0]
    pred_idx = np.where(pred_anomalies == 1)[0]
    both_idx = np.where((true_anomalies == 1) & (pred_anomalies == 1))[0]
    
    if len(true_idx) > 0:
        ax1.scatter(true_idx, power[true_idx], c='red', s=50, marker='o', 
                   label='True Anomaly', zorder=5)
    if len(pred_idx) > 0:
        ax1.scatter(pred_idx, power[pred_idx], c='orange', s=40, marker='^', 
                   label='Predicted', zorder=4)
    if len(both_idx) > 0:
        ax1.scatter(both_idx, power[both_idx], c='purple', s=70, marker='*', 
                   label='Correct', zorder=6)
    
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Power')
    ax1.set_title(f'{title} - Power vs Anomalies', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    
    tp = np.sum((true_anomalies == 1) & (pred_anomalies == 1))
    fp = np.sum((true_anomalies == 0) & (pred_anomalies == 1))
    tn = np.sum((true_anomalies == 0) & (pred_anomalies == 0))
    fn = np.sum((true_anomalies == 1) & (pred_anomalies == 0))
    
    cm = np.array([[tn, fp], [fn, tp]])
    
    im = ax2.imshow(cm, interpolation='nearest', cmap='Blues')
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(['Normal', 'Anomaly'])
    ax2.set_yticklabels(['Normal', 'Anomaly'])
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('True')
    ax2.set_title('Confusion Matrix', fontweight='bold')
    
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f'{cm[i, j]}\n({["TN", "FP"][j] if i==0 else ["FN", "TP"][j]})',
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
    
    metrics_text = (
        f"Accuracy:  {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall:    {recall:.4f}\n"
        f"F1-Score:  {f1:.4f}"
    )
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax2.text(1.5, 0.5, metrics_text, transform=ax2.transAxes,
            fontsize=12, verticalalignment='center', bbox=props)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn}
    }
