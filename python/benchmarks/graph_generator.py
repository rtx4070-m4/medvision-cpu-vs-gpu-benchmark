"""
AI Medical Imaging - Graph Generation
=======================================
Generates publication-quality benchmark visualization graphs:
  - Execution Time vs Batch Size
  - Memory Usage Comparison
  - Throughput Comparison
  - Latency Distribution
  - Training History
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

logger = logging.getLogger(__name__)

# Style configuration
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "text.color": "#e6edf3",
    "grid.color": "#21262d",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "legend.facecolor": "#21262d",
    "legend.edgecolor": "#30363d",
    "font.family": "monospace",
    "font.size": 10,
})

CPU_COLOR  = "#58a6ff"   # Blue
GPU_COLOR  = "#3fb950"   # Green
ACCENT     = "#d29922"   # Yellow
DANGER     = "#f85149"   # Red


class BenchmarkVisualizer:
    """
    Creates all benchmark visualization graphs and saves them as PNG files.
    """

    def __init__(self, results_path: str = "results/benchmark_results.json",
                 output_dir: str = "graphs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if Path(results_path).exists():
            with open(results_path) as f:
                self.results = json.load(f)
        else:
            logger.warning(f"Results file not found: {results_path}. Using demo data.")
            self.results = self._generate_demo_data()

    def _generate_demo_data(self) -> Dict:
        """Generate realistic demo benchmark data for visualization."""
        batch_sizes = [1, 2, 4, 8, 16, 32, 64]

        cpu_results = []
        gpu_results = []

        for bs in batch_sizes:
            # Realistic CPU timings (ms) - increases with batch size
            cpu_time = 85 * bs + np.random.normal(0, 5)
            cpu_throughput = (bs / (cpu_time / 1000))

            cpu_results.append({
                "batch_size": bs,
                "avg_inference_time_ms": max(cpu_time, 10),
                "std_inference_time_ms": cpu_time * 0.05,
                "throughput_imgs_per_sec": cpu_throughput,
                "total_ram_mb": 450 + bs * 12,
                "p50_ms": cpu_time,
                "p95_ms": cpu_time * 1.1,
                "p99_ms": cpu_time * 1.2,
            })

            # Realistic GPU timings (ms) - much faster, scales better
            gpu_time = 12 + bs * 0.8 + np.random.normal(0, 0.5)
            gpu_throughput = bs / (gpu_time / 1000)

            gpu_results.append({
                "batch_size": bs,
                "avg_inference_time_ms": max(gpu_time, 5),
                "std_inference_time_ms": gpu_time * 0.03,
                "throughput_imgs_per_sec": gpu_throughput,
                "gpu_peak_memory_mb": 300 + bs * 28,
                "p50_ms": gpu_time,
                "p95_ms": gpu_time * 1.05,
                "p99_ms": gpu_time * 1.1,
            })

        speedup = [{
            "batch_size": bs,
            "cpu_time_ms": cpu["avg_inference_time_ms"],
            "gpu_time_ms": gpu["avg_inference_time_ms"],
            "speedup_factor": cpu["avg_inference_time_ms"] / gpu["avg_inference_time_ms"],
            "cpu_throughput": cpu["throughput_imgs_per_sec"],
            "gpu_throughput": gpu["throughput_imgs_per_sec"],
        } for bs, cpu, gpu in zip(batch_sizes, cpu_results, gpu_results)]

        return {
            "cpu_results": cpu_results,
            "gpu_results": gpu_results,
            "speedup_analysis": speedup,
            "system_info": {
                "cpu_brand": "Intel Core i9-13900K",
                "gpu_name": "NVIDIA RTX 4090",
            },
        }

    def plot_inference_time(self):
        """Plot inference time vs batch size for CPU and GPU."""
        fig, ax = plt.subplots(figsize=(12, 7))

        cpu_data = self.results.get("cpu_results", [])
        gpu_data = self.results.get("gpu_results", [])

        if cpu_data:
            bs  = [r["batch_size"] for r in cpu_data]
            t   = [r["avg_inference_time_ms"] for r in cpu_data]
            std = [r.get("std_inference_time_ms", 0) for r in cpu_data]
            ax.errorbar(bs, t, yerr=std, fmt="o-", color=CPU_COLOR,
                        linewidth=2.5, markersize=8, capsize=5,
                        label="CPU Inference Time", zorder=3)
            ax.fill_between(bs,
                            [t_-s for t_, s in zip(t, std)],
                            [t_+s for t_, s in zip(t, std)],
                            alpha=0.15, color=CPU_COLOR)

        if gpu_data:
            bs  = [r["batch_size"] for r in gpu_data]
            t   = [r["avg_inference_time_ms"] for r in gpu_data]
            std = [r.get("std_inference_time_ms", 0) for r in gpu_data]
            ax.errorbar(bs, t, yerr=std, fmt="s-", color=GPU_COLOR,
                        linewidth=2.5, markersize=8, capsize=5,
                        label="GPU Inference Time", zorder=3)
            ax.fill_between(bs,
                            [t_-s for t_, s in zip(t, std)],
                            [t_+s for t_, s in zip(t, std)],
                            alpha=0.15, color=GPU_COLOR)

        ax.set_xlabel("Batch Size", fontsize=13, labelpad=10)
        ax.set_ylabel("Inference Time (ms)", fontsize=13, labelpad=10)
        ax.set_title("Inference Time vs Batch Size\nCPU vs GPU Comparison",
                     fontsize=15, pad=20, fontweight="bold")
        ax.legend(fontsize=11, loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)

        self._add_watermark(ax)
        fig.tight_layout()

        path = self.output_dir / "01_inference_time.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)

    def plot_throughput(self):
        """Plot throughput (images/second) comparison."""
        fig, ax = plt.subplots(figsize=(12, 7))

        cpu_data = self.results.get("cpu_results", [])
        gpu_data = self.results.get("gpu_results", [])

        if cpu_data:
            bs = [r["batch_size"] for r in cpu_data]
            tp = [r["throughput_imgs_per_sec"] for r in cpu_data]
            ax.plot(bs, tp, "o-", color=CPU_COLOR, linewidth=2.5, markersize=8, label="CPU")
            ax.fill_between(bs, 0, tp, alpha=0.1, color=CPU_COLOR)

        if gpu_data:
            bs = [r["batch_size"] for r in gpu_data]
            tp = [r["throughput_imgs_per_sec"] for r in gpu_data]
            ax.plot(bs, tp, "s-", color=GPU_COLOR, linewidth=2.5, markersize=8, label="GPU")
            ax.fill_between(bs, 0, tp, alpha=0.1, color=GPU_COLOR)

        ax.set_xlabel("Batch Size", fontsize=13, labelpad=10)
        ax.set_ylabel("Throughput (images/second)", fontsize=13, labelpad=10)
        ax.set_title("Throughput vs Batch Size\nHigher is Better",
                     fontsize=15, pad=20, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)

        self._add_watermark(ax)
        fig.tight_layout()

        path = self.output_dir / "02_throughput.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)

    def plot_memory_usage(self):
        """Plot memory usage comparison."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        cpu_data = self.results.get("cpu_results", [])
        gpu_data = self.results.get("gpu_results", [])

        # CPU RAM
        if cpu_data:
            bs  = [r["batch_size"] for r in cpu_data]
            mem = [r.get("total_ram_mb", 0) for r in cpu_data]
            bars = ax1.bar(range(len(bs)), mem, color=CPU_COLOR, alpha=0.8,
                           width=0.6, edgecolor=CPU_COLOR, linewidth=0.5)
            ax1.set_xticks(range(len(bs)))
            ax1.set_xticklabels([str(b) for b in bs])
            ax1.set_xlabel("Batch Size", fontsize=12)
            ax1.set_ylabel("RAM Usage (MB)", fontsize=12)
            ax1.set_title("CPU RAM Usage", fontsize=13, fontweight="bold")
            for bar, val in zip(bars, mem):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                         f"{val:.0f}", ha="center", va="bottom", fontsize=9, color=CPU_COLOR)

        # GPU Memory
        if gpu_data:
            bs  = [r["batch_size"] for r in gpu_data]
            mem = [r.get("gpu_peak_memory_mb", 0) for r in gpu_data]
            bars = ax2.bar(range(len(bs)), mem, color=GPU_COLOR, alpha=0.8,
                           width=0.6, edgecolor=GPU_COLOR, linewidth=0.5)
            ax2.set_xticks(range(len(bs)))
            ax2.set_xticklabels([str(b) for b in bs])
            ax2.set_xlabel("Batch Size", fontsize=12)
            ax2.set_ylabel("GPU VRAM Usage (MB)", fontsize=12)
            ax2.set_title("GPU VRAM Usage", fontsize=13, fontweight="bold")
            for bar, val in zip(bars, mem):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                         f"{val:.0f}", ha="center", va="bottom", fontsize=9, color=GPU_COLOR)
        else:
            ax2.text(0.5, 0.5, "GPU not available", transform=ax2.transAxes,
                     ha="center", va="center", fontsize=14, color=ACCENT)

        for ax in [ax1, ax2]:
            ax.grid(True, alpha=0.3, axis="y")

        fig.suptitle("Memory Usage Comparison", fontsize=16, fontweight="bold", y=1.02)
        fig.tight_layout()

        path = self.output_dir / "03_memory_usage.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)

    def plot_speedup(self):
        """Plot GPU speedup factor over CPU."""
        speedup_data = self.results.get("speedup_analysis", [])
        if not speedup_data:
            logger.warning("No speedup data available")
            return None

        fig, ax = plt.subplots(figsize=(12, 7))

        bs = [r["batch_size"] for r in speedup_data]
        sf = [r["speedup_factor"] for r in speedup_data]
        colors = [GPU_COLOR if s > 1 else DANGER for s in sf]

        bars = ax.bar(range(len(bs)), sf, color=colors, alpha=0.85,
                      width=0.6, edgecolor="none")

        # Reference line at 1x
        ax.axhline(y=1.0, color=ACCENT, linestyle="--", linewidth=1.5,
                   label="1x (no speedup)", alpha=0.8)

        ax.set_xticks(range(len(bs)))
        ax.set_xticklabels([f"BS={b}" for b in bs])
        ax.set_xlabel("Batch Size", fontsize=13, labelpad=10)
        ax.set_ylabel("Speedup Factor (GPU / CPU)", fontsize=13, labelpad=10)
        ax.set_title("GPU Speedup Over CPU\nHigher = GPU is Faster",
                     fontsize=15, pad=20, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, sf):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f"{val:.1f}x", ha="center", va="bottom", fontsize=11,
                    color=GPU_COLOR, fontweight="bold")

        self._add_watermark(ax)
        fig.tight_layout()

        path = self.output_dir / "04_speedup.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)

    def plot_latency_percentiles(self):
        """Plot latency distribution (p50, p95, p99) for CPU and GPU."""
        cpu_data = self.results.get("cpu_results", [])
        gpu_data = self.results.get("gpu_results", [])

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        for ax, data, color, title in [
            (axes[0], cpu_data, CPU_COLOR, "CPU Latency Percentiles"),
            (axes[1], gpu_data, GPU_COLOR, "GPU Latency Percentiles"),
        ]:
            if not data:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                        ha="center", va="center", fontsize=14)
                continue

            bs   = [r["batch_size"] for r in data]
            p50  = [r.get("p50_ms", r["avg_inference_time_ms"]) for r in data]
            p95  = [r.get("p95_ms", r["avg_inference_time_ms"]*1.1) for r in data]
            p99  = [r.get("p99_ms", r["avg_inference_time_ms"]*1.2) for r in data]

            x = range(len(bs))
            width = 0.25

            ax.bar([xi - width for xi in x], p50, width, label="p50", color=color, alpha=0.9)
            ax.bar(x, p95, width, label="p95", color=color, alpha=0.6)
            ax.bar([xi + width for xi in x], p99, width, label="p99", color=color, alpha=0.4)

            ax.set_xticks(list(x))
            ax.set_xticklabels([str(b) for b in bs])
            ax.set_xlabel("Batch Size", fontsize=12)
            ax.set_ylabel("Latency (ms)", fontsize=12)
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis="y")

        fig.suptitle("Latency Percentile Distribution", fontsize=16, fontweight="bold")
        fig.tight_layout()

        path = self.output_dir / "05_latency_percentiles.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)

    def plot_dashboard(self):
        """Generate a single combined dashboard figure."""
        fig = plt.figure(figsize=(20, 15))
        fig.suptitle("AI Medical Imaging — CPU vs GPU Performance Dashboard",
                     fontsize=18, fontweight="bold", y=0.98, color="#e6edf3")

        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

        cpu_data = self.results.get("cpu_results", [])
        gpu_data = self.results.get("gpu_results", [])
        speedup  = self.results.get("speedup_analysis", [])

        # --- Plot 1: Inference Time ---
        ax1 = fig.add_subplot(gs[0, 0])
        if cpu_data:
            bs = [r["batch_size"] for r in cpu_data]
            t  = [r["avg_inference_time_ms"] for r in cpu_data]
            ax1.plot(bs, t, "o-", color=CPU_COLOR, linewidth=2, label="CPU")
        if gpu_data:
            bs = [r["batch_size"] for r in gpu_data]
            t  = [r["avg_inference_time_ms"] for r in gpu_data]
            ax1.plot(bs, t, "s-", color=GPU_COLOR, linewidth=2, label="GPU")
        ax1.set_title("Inference Time (ms)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Batch Size"); ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

        # --- Plot 2: Throughput ---
        ax2 = fig.add_subplot(gs[0, 1])
        if cpu_data:
            bs = [r["batch_size"] for r in cpu_data]
            tp = [r["throughput_imgs_per_sec"] for r in cpu_data]
            ax2.plot(bs, tp, "o-", color=CPU_COLOR, linewidth=2, label="CPU")
        if gpu_data:
            bs = [r["batch_size"] for r in gpu_data]
            tp = [r["throughput_imgs_per_sec"] for r in gpu_data]
            ax2.plot(bs, tp, "s-", color=GPU_COLOR, linewidth=2, label="GPU")
        ax2.set_title("Throughput (img/s)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Batch Size"); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

        # --- Plot 3: Speedup ---
        ax3 = fig.add_subplot(gs[1, 0])
        if speedup:
            bs = [r["batch_size"] for r in speedup]
            sf = [r["speedup_factor"] for r in speedup]
            colors = [GPU_COLOR if s >= 1 else DANGER for s in sf]
            ax3.bar(range(len(bs)), sf, color=colors, alpha=0.85)
            ax3.set_xticks(range(len(bs)))
            ax3.set_xticklabels([str(b) for b in bs])
            ax3.axhline(1.0, color=ACCENT, linestyle="--", linewidth=1)
            ax3.set_title("GPU Speedup Factor", fontsize=11, fontweight="bold")
            ax3.set_xlabel("Batch Size"); ax3.grid(True, alpha=0.3, axis="y")

        # --- Plot 4: Memory ---
        ax4 = fig.add_subplot(gs[1, 1])
        if cpu_data:
            bs  = [r["batch_size"] for r in cpu_data]
            mem = [r.get("total_ram_mb", 0) for r in cpu_data]
            ax4.plot(bs, mem, "o-", color=CPU_COLOR, linewidth=2, label="CPU RAM")
        if gpu_data:
            bs  = [r["batch_size"] for r in gpu_data]
            mem = [r.get("gpu_peak_memory_mb", 0) for r in gpu_data]
            ax4.plot(bs, mem, "s-", color=GPU_COLOR, linewidth=2, label="GPU VRAM")
        ax4.set_title("Memory Usage (MB)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Batch Size"); ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)

        # --- Plot 5: System Info ---
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis("off")
        si = self.results.get("system_info", {})
        info_text = (
            f"System: {si.get('platform', 'N/A')} | "
            f"CPU: {si.get('cpu_brand', 'N/A')} | "
            f"GPU: {si.get('gpu_name', 'N/A')} | "
            f"RAM: {si.get('total_ram_gb', 'N/A')} GB | "
            f"CUDA: {si.get('cuda_available', False)}"
        )
        ax5.text(0.5, 0.5, info_text, transform=ax5.transAxes,
                 ha="center", va="center", fontsize=10,
                 color="#8b949e", style="italic",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#21262d", edgecolor="#30363d"))

        path = self.output_dir / "00_dashboard.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)

    def _add_watermark(self, ax):
        ax.text(0.99, 0.01, "AI Medical Imaging v1.0",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color="#8b949e", alpha=0.6)

    def generate_all(self) -> List[str]:
        """Generate all benchmark graphs."""
        paths = []
        for fn in [self.plot_dashboard, self.plot_inference_time,
                   self.plot_throughput, self.plot_memory_usage,
                   self.plot_speedup, self.plot_latency_percentiles]:
            try:
                p = fn()
                if p:
                    paths.append(p)
            except Exception as e:
                logger.error(f"Failed to generate {fn.__name__}: {e}")
        return paths


class TrainingVisualizer:
    """Visualize model training history."""

    def __init__(self, history_path: str = "results/training_history.json",
                 output_dir: str = "graphs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if Path(history_path).exists():
            with open(history_path) as f:
                self.history = json.load(f)
        else:
            # Demo history
            n = 30
            self.history = {
                "train_loss": [1.2 - 0.03*i + np.random.normal(0, 0.02) for i in range(n)],
                "val_loss":   [1.3 - 0.025*i + np.random.normal(0, 0.03) for i in range(n)],
                "train_acc":  [0.5 + 0.016*i + np.random.normal(0, 0.01) for i in range(n)],
                "val_acc":    [0.48 + 0.014*i + np.random.normal(0, 0.015) for i in range(n)],
            }

    def plot_training_history(self):
        """Plot training and validation loss/accuracy curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        epochs = range(1, len(self.history["train_loss"]) + 1)

        # Loss
        ax1.plot(epochs, self.history["train_loss"], "-", color=CPU_COLOR, linewidth=2, label="Train Loss")
        ax1.plot(epochs, self.history["val_loss"], "--", color=GPU_COLOR, linewidth=2, label="Val Loss")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
        ax1.set_title("Training & Validation Loss", fontweight="bold")
        ax1.legend(); ax1.grid(True, alpha=0.3)

        # Accuracy
        ax2.plot(epochs, [a*100 for a in self.history["train_acc"]], "-",
                 color=CPU_COLOR, linewidth=2, label="Train Acc")
        ax2.plot(epochs, [a*100 for a in self.history["val_acc"]], "--",
                 color=GPU_COLOR, linewidth=2, label="Val Acc")
        ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Training & Validation Accuracy", fontweight="bold")
        ax2.legend(); ax2.grid(True, alpha=0.3)

        fig.suptitle("Model Training History", fontsize=14, fontweight="bold")
        fig.tight_layout()

        path = self.output_dir / "06_training_history.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info(f"Saved: {path}")
        return str(path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    viz = BenchmarkVisualizer()
    paths = viz.generate_all()
    print(f"\nGenerated {len(paths)} graphs:")
    for p in paths:
        print(f"  {p}")

    tv = TrainingVisualizer()
    tv.plot_training_history()
    print("Training history graph saved.")
