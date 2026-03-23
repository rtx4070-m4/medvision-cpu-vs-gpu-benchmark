"""
AI Medical Imaging - FastAPI Backend
======================================
RESTful API for medical image inference and benchmark results.
Supports single image upload, batch processing, and results retrieval.
"""

import io
import json
import time
import base64
import logging
import asyncio
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

import sys
sys.path.insert(0, str(Path(__file__).parent))
from inference import MedicalInferenceEngine
from benchmarks.cpu_gpu_benchmark import BenchmarkRunner
from benchmarks.graph_generator import BenchmarkVisualizer, TrainingVisualizer
from utils.logger import setup_logger

logger = setup_logger("api", "logs/api.log")

# Global model instance
engine: Optional[MedicalInferenceEngine] = None
benchmark_runner: Optional[BenchmarkRunner] = None
benchmark_status: Dict[str, Any] = {"running": False, "progress": 0, "result": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown logic."""
    global engine, benchmark_runner

    logger.info("Starting up AI Medical Imaging API...")
    Path("logs").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    Path("graphs").mkdir(exist_ok=True)

    engine = MedicalInferenceEngine(model_name="resnet")
    engine.warmup()

    benchmark_runner = BenchmarkRunner(model_name="resnet")
    logger.info("API ready!")
    yield

    logger.info("Shutting down...")


app = FastAPI(
    title="AI Medical Imaging API",
    description="REST API for pneumonia detection and CPU/GPU performance benchmarking",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ─────────────────────────────────────────

class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    confidence: float
    inference_time_ms: float
    device: str
    description: str
    risk_level: str
    all_probabilities: Optional[Dict[str, float]] = None


class BatchPredictionRequest(BaseModel):
    images_base64: List[str] = Field(..., description="List of base64-encoded images")
    batch_size: int = Field(default=16, ge=1, le=64)


class BenchmarkRequest(BaseModel):
    batch_sizes: List[int] = Field(default=[1, 4, 8, 16, 32])
    n_runs: int = Field(default=20, ge=5, le=200)
    model_name: str = Field(default="resnet")


class HealthResponse(BaseModel):
    status: str
    device: str
    model_loaded: bool
    cuda_available: bool
    timestamp: float


# ─── Health & Info Endpoints ────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        device=str(engine.device) if engine else "unknown",
        model_loaded=engine is not None,
        cuda_available=torch.cuda.is_available(),
        timestamp=time.time(),
    )


@app.get("/model/info", tags=["System"])
async def model_info():
    """Return model metadata and system information."""
    if not engine:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return engine.get_model_info()


@app.get("/system/info", tags=["System"])
async def system_info():
    """Return hardware and system information."""
    from benchmarks.cpu_gpu_benchmark import get_system_info
    return get_system_info()


# ─── Inference Endpoints ────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict_image(file: UploadFile = File(...)):
    """
    Upload a chest X-ray image and get pneumonia classification result.
    Supported formats: JPEG, PNG, BMP, TIFF
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Model not initialized")

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"File must be an image, got: {file.content_type}")

    try:
        image_bytes = await file.read()
        result = engine.predict_from_bytes(image_bytes)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/base64", response_model=PredictionResponse, tags=["Inference"])
async def predict_base64(image_b64: str):
    """Predict from a base64-encoded image string."""
    if not engine:
        raise HTTPException(status_code=503, detail="Model not initialized")
    try:
        result = engine.predict_from_base64(image_b64)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", tags=["Inference"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction from multiple base64-encoded images.
    Returns predictions for all images.
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Model not initialized")

    try:
        from PIL import Image
        images = []
        for b64 in request.images_base64:
            if b64.startswith("data:image"):
                b64 = b64.split(",")[1]
            img_bytes = base64.b64decode(b64)
            images.append(Image.open(io.BytesIO(img_bytes)).convert("RGB"))

        results = engine.predict_batch(images, batch_size=request.batch_size)
        return {"results": results, "count": len(results)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Benchmark Endpoints ────────────────────────────────────────────────

@app.post("/benchmark/run", tags=["Benchmark"])
async def run_benchmark(request: BenchmarkRequest, background_tasks: BackgroundTasks):
    """Start a CPU vs GPU benchmark run in the background."""
    global benchmark_status

    if benchmark_status["running"]:
        raise HTTPException(status_code=409, detail="Benchmark already running")

    async def run_bg():
        global benchmark_status, benchmark_runner
        benchmark_status["running"] = True
        benchmark_status["progress"] = 0
        try:
            runner = BenchmarkRunner(model_name=request.model_name)
            result = runner.run_full_benchmark(
                batch_sizes=request.batch_sizes,
                n_runs=request.n_runs
            )
            benchmark_status["result"] = result
            benchmark_status["progress"] = 100
        except Exception as e:
            benchmark_status["error"] = str(e)
        finally:
            benchmark_status["running"] = False

    background_tasks.add_task(run_bg)
    return {"message": "Benchmark started", "status": "running"}


@app.get("/benchmark/status", tags=["Benchmark"])
async def benchmark_status_endpoint():
    """Get the current benchmark status and progress."""
    return benchmark_status


@app.get("/benchmark/results", tags=["Benchmark"])
async def get_benchmark_results():
    """Retrieve the latest benchmark results."""
    results_path = Path("results/benchmark_results.json")
    if results_path.exists():
        with open(results_path) as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="No benchmark results found. Run /benchmark/run first.")


@app.post("/benchmark/graphs", tags=["Benchmark"])
async def generate_graphs():
    """Generate performance graphs from benchmark results."""
    try:
        viz = BenchmarkVisualizer()
        paths = viz.generate_all()
        return {"generated": len(paths), "files": paths}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graphs/{filename}", tags=["Benchmark"])
async def get_graph(filename: str):
    """Download a generated graph image."""
    path = Path("graphs") / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Graph not found: {filename}")
    return FileResponse(str(path), media_type="image/png")


@app.get("/graphs", tags=["Benchmark"])
async def list_graphs():
    """List all available benchmark graphs."""
    graph_dir = Path("graphs")
    if not graph_dir.exists():
        return {"graphs": []}
    return {"graphs": [f.name for f in sorted(graph_dir.glob("*.png"))]}


# ─── Quick Benchmark (Synchronous) ────────────────────────────────────

@app.get("/benchmark/quick", tags=["Benchmark"])
async def quick_benchmark(
    batch_size: int = Query(default=8, ge=1, le=128),
    n_runs: int = Query(default=10, ge=3, le=50)
):
    """Run a quick synchronous benchmark for a single batch size."""
    if not engine:
        raise HTTPException(status_code=503, detail="Model not initialized")

    runner = BenchmarkRunner(model_name="resnet")
    device = torch.device("cpu")
    model = engine.model

    # Simple timing loop
    dummy = torch.randn(batch_size, 3, 224, 224).to(device)
    times = []

    model.eval()
    with torch.no_grad():
        for _ in range(3):  # warmup
            model(dummy)
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(dummy)
            times.append((time.perf_counter() - t0) * 1000)

    times_arr = np.array(times)
    return {
        "device": "cpu",
        "batch_size": batch_size,
        "n_runs": n_runs,
        "avg_ms": round(times_arr.mean(), 3),
        "std_ms": round(times_arr.std(), 3),
        "min_ms": round(times_arr.min(), 3),
        "max_ms": round(times_arr.max(), 3),
        "throughput_imgs_per_sec": round(batch_size / (times_arr.mean() / 1000), 1),
    }


if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
