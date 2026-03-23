"""
AI Medical Imaging - CPU vs GPU Benchmarking
=============================================
Comprehensive performance benchmarking of model inference
across different batch sizes, measuring:
  - Execution time
  - Memory usage
  - Throughput (images/second)
  - Latency distribution
"""

import time
import json
import os
import gc
import platform
import psutil
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.cnn_model import get_model
from utils.logger import setup_logger, PerformanceLogger
from utils.data_utils import create_synthetic_dataset

logger = setup_logger("benchmark", "logs/benchmark.log")
perf_logger = PerformanceLogger("logs/performance.log")


@contextmanager
def timer(label: str = ""):
    """Context manager to time a block of code."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.debug(f"{label}: {elapsed*1000:.2f}ms")


def get_memory_usage_mb() -> float:
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def get_gpu_memory_mb() -> Optional[float]:
    """Get GPU memory usage in MB (returns None if no CUDA)."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return None


def get_system_info() -> Dict:
    """Collect system hardware information."""
    info = {
        "platform": platform.system(),
        "platform_version": platform.version(),
        "python_version": platform.python_version(),
        "cpu_brand": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "available_ram_gb": round(psutil.virtual_memory().available / 1e9, 2),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
        info["cuda_version"] = torch.version.cuda
        props = torch.cuda.get_device_properties(0)
        info["gpu_total_memory_gb"] = round(props.total_memory / 1e9, 2)

    return info


class BenchmarkRunner:
    """
    Runs systematic CPU vs GPU benchmarks across multiple configurations.
    """

    def __init__(self, model_name: str = "resnet", num_classes: int = 2,
                 img_size: int = 224, num_warmup: int = 5):
        self.model_name = model_name
        self.num_classes = num_classes
        self.img_size = img_size
        self.num_warmup = num_warmup
        self.results: List[Dict] = []

    def _run_single_benchmark(self, model: nn.Module, device: torch.device,
                              batch_size: int, n_runs: int = 50) -> Dict:
        """
        Run inference benchmark for a single configuration.
        Returns timing and memory statistics.
        """
        model.eval()
        times = []
        mem_before = get_memory_usage_mb()

        # Warmup runs
        dummy = torch.randn(batch_size, 3, self.img_size, self.img_size).to(device)

        with torch.no_grad():
            for _ in range(self.num_warmup):
                _ = model(dummy)
                if device.type == "cuda":
                    torch.cuda.synchronize()

        # Actual benchmark runs
        gpu_mem_peak = 0.0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for _ in range(n_runs):
            dummy = torch.randn(batch_size, 3, self.img_size, self.img_size).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            t_start = time.perf_counter()
            with torch.no_grad():
                _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()

            t_end = time.perf_counter()
            times.append(t_end - t_start)

        if device.type == "cuda":
            gpu_mem_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)

        times = np.array(times)
        avg_time = times.mean()
        mem_after = get_memory_usage_mb()

        stats = {
            "device": device.type,
            "model": self.model_name,
            "batch_size": batch_size,
            "n_runs": n_runs,
            "avg_inference_time_ms": round(avg_time * 1000, 4),
            "std_inference_time_ms": round(times.std() * 1000, 4),
            "min_inference_time_ms": round(times.min() * 1000, 4),
            "max_inference_time_ms": round(times.max() * 1000, 4),
            "p50_ms": round(np.percentile(times, 50) * 1000, 4),
            "p95_ms": round(np.percentile(times, 95) * 1000, 4),
            "p99_ms": round(np.percentile(times, 99) * 1000, 4),
            "throughput_imgs_per_sec": round(batch_size / avg_time, 2),
            "ram_usage_mb": round(mem_after - mem_before, 2),
            "total_ram_mb": round(mem_after, 2),
            "gpu_peak_memory_mb": round(gpu_mem_peak, 2) if device.type == "cuda" else 0.0,
            "latency_per_image_ms": round((avg_time / batch_size) * 1000, 4),
        }

        logger.info(
            f"[{device.type.upper()}] batch={batch_size:3d} | "
            f"time={stats['avg_inference_time_ms']:8.2f}ms | "
            f"throughput={stats['throughput_imgs_per_sec']:8.1f} img/s | "
            f"RAM={stats['total_ram_mb']:.0f}MB"
        )

        return stats

    def run_cpu_benchmark(self, batch_sizes: List[int], n_runs: int = 50) -> List[Dict]:
        """Run benchmarks on CPU."""
        logger.info("=" * 60)
        logger.info("Starting CPU Benchmark")
        logger.info("=" * 60)

        device = torch.device("cpu")
        model = get_model(self.model_name, self.num_classes, device)
        model.eval()

        cpu_results = []
        for bs in batch_sizes:
            result = self._run_single_benchmark(model, device, bs, n_runs)
            cpu_results.append(result)
            perf_logger.log_benchmark(
                "cpu", bs, result["avg_inference_time_ms"] / 1000,
                result["total_ram_mb"], result["throughput_imgs_per_sec"]
            )

        del model
        gc.collect()
        return cpu_results

    def run_gpu_benchmark(self, batch_sizes: List[int], n_runs: int = 50) -> List[Dict]:
        """Run benchmarks on GPU (skips if CUDA unavailable)."""
        if not torch.cuda.is_available():
            logger.warning("CUDA not available — skipping GPU benchmark")
            return []

        logger.info("=" * 60)
        logger.info("Starting GPU Benchmark")
        logger.info("=" * 60)

        device = torch.device("cuda")
        model = get_model(self.model_name, self.num_classes, device)
        model.eval()

        gpu_results = []
        for bs in batch_sizes:
            result = self._run_single_benchmark(model, device, bs, n_runs)
            gpu_results.append(result)
            perf_logger.log_benchmark(
                "cuda", bs, result["avg_inference_time_ms"] / 1000,
                result["gpu_peak_memory_mb"], result["throughput_imgs_per_sec"]
            )

        del model
        gc.collect()
        torch.cuda.empty_cache()
        return gpu_results

    def run_full_benchmark(self, batch_sizes: Optional[List[int]] = None,
                           n_runs: int = 50) -> Dict:
        """
        Run complete CPU vs GPU benchmark suite.

        Args:
            batch_sizes: List of batch sizes to test
            n_runs: Number of benchmark iterations per config

        Returns:
            Complete benchmark results dictionary
        """
        if batch_sizes is None:
            batch_sizes = [1, 4, 8, 16, 32, 64]

        logger.info(f"Benchmark config: batch_sizes={batch_sizes}, n_runs={n_runs}")
        logger.info(f"Model: {self.model_name}")

        system_info = get_system_info()
        logger.info(f"System: {system_info}")

        benchmark_start = time.time()
        cpu_results = self.run_cpu_benchmark(batch_sizes, n_runs)
        gpu_results = self.run_gpu_benchmark(batch_sizes, n_runs)
        total_benchmark_time = time.time() - benchmark_start

        # Compute speedup ratios
        speedup_data = []
        if cpu_results and gpu_results:
            for cpu_r, gpu_r in zip(cpu_results, gpu_results):
                if gpu_r["avg_inference_time_ms"] > 0:
                    speedup = cpu_r["avg_inference_time_ms"] / gpu_r["avg_inference_time_ms"]
                    speedup_data.append({
                        "batch_size": cpu_r["batch_size"],
                        "cpu_time_ms": cpu_r["avg_inference_time_ms"],
                        "gpu_time_ms": gpu_r["avg_inference_time_ms"],
                        "speedup_factor": round(speedup, 2),
                        "cpu_throughput": cpu_r["throughput_imgs_per_sec"],
                        "gpu_throughput": gpu_r["throughput_imgs_per_sec"],
                    })

        full_results = {
            "system_info": system_info,
            "benchmark_config": {
                "model": self.model_name,
                "batch_sizes": batch_sizes,
                "n_runs": n_runs,
                "img_size": self.img_size,
                "total_time_seconds": round(total_benchmark_time, 2),
            },
            "cpu_results": cpu_results,
            "gpu_results": gpu_results,
            "speedup_analysis": speedup_data,
        }

        # Save results
        results_path = Path("results/benchmark_results.json")
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w") as f:
            json.dump(full_results, f, indent=2)

        logger.info(f"Benchmark complete! Results saved to {results_path}")
        self._print_summary(full_results)

        return full_results

    def _print_summary(self, results: Dict):
        """Print a formatted summary table."""
        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)
        print(f"{'Batch':>6} | {'CPU Time':>12} | {'CPU Thru':>12} | {'GPU Time':>12} | {'GPU Thru':>12} | {'Speedup':>8}")
        print("-" * 80)

        for item in results.get("speedup_analysis", []):
            print(
                f"{item['batch_size']:>6} | "
                f"{item['cpu_time_ms']:>10.2f}ms | "
                f"{item['cpu_throughput']:>9.1f}i/s | "
                f"{item['gpu_time_ms']:>10.2f}ms | "
                f"{item['gpu_throughput']:>9.1f}i/s | "
                f"{item['speedup_factor']:>6.2f}x"
            )

        if not results.get("speedup_analysis"):
            print("CPU only (no GPU available)")
            for r in results.get("cpu_results", []):
                print(f"{r['batch_size']:>6} | {r['avg_inference_time_ms']:>10.2f}ms | {r['throughput_imgs_per_sec']:>9.1f}i/s")

        print("=" * 80)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    runner = BenchmarkRunner(model_name="resnet", num_warmup=3)
    results = runner.run_full_benchmark(
        batch_sizes=[1, 2, 4, 8, 16, 32],
        n_runs=20
    )
    print(f"\nResults saved to results/benchmark_results.json")
