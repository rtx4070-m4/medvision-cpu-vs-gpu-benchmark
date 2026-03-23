"""
AI Medical Imaging - Streamlit Dashboard
==========================================
Interactive web dashboard for:
  - Uploading chest X-ray images for analysis
  - Viewing AI predictions with confidence scores
  - Running CPU vs GPU benchmarks
  - Visualizing performance graphs
  - System monitoring
"""

import io
import json
import time
import base64
from pathlib import Path
from typing import Optional
import sys

import numpy as np
import streamlit as st
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

# ─── Page Configuration ─────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Medical Imaging",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CSS Styling ────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main theme */
    .main { background-color: #0d1117; }
    .stApp { background-color: #0d1117; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #161b22, #21262d);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #58a6ff; }
    .metric-label { font-size: 0.85rem; color: #8b949e; margin-top: 5px; }

    /* Prediction boxes */
    .pred-normal {
        background: linear-gradient(135deg, #1a3a2a, #1e4230);
        border: 2px solid #3fb950;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .pred-pneumonia {
        background: linear-gradient(135deg, #3a1a1a, #421e1e);
        border: 2px solid #f85149;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .pred-class { font-size: 1.8rem; font-weight: 700; }
    .pred-conf  { font-size: 1rem; color: #8b949e; margin-top: 8px; }

    /* Sidebar */
    .css-1d391kg { background-color: #161b22; }

    /* Headers */
    h1, h2, h3 { color: #e6edf3 !important; }

    /* Info boxes */
    .info-box {
        background: #21262d;
        border-left: 4px solid #58a6ff;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0;
        font-size: 0.9rem;
        color: #c9d1d9;
    }

    /* Risk badges */
    .risk-low      { color: #3fb950; font-weight: bold; }
    .risk-moderate { color: #d29922; font-weight: bold; }
    .risk-high     { color: #f85149; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ─── Session State Initialization ────────────────────────────────────────

if "engine" not in st.session_state:
    st.session_state.engine = None
if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = None
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ─── Model Loader ────────────────────────────────────────────────────────

@st.cache_resource
def load_engine():
    """Load the inference engine (cached for session)."""
    from inference import MedicalInferenceEngine
    engine = MedicalInferenceEngine(model_name="resnet")
    engine.warmup(n_runs=2)
    return engine


# ─── Sidebar ────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://via.placeholder.com/280x60/0d1117/58a6ff?text=AI+Medical+Imaging", use_column_width=True)
    st.markdown("---")

    # System status
    st.subheader("⚙️ System Status")
    cuda_ok = torch.cuda.is_available()
    st.markdown(f"**CUDA:** {'✅ Available' if cuda_ok else '❌ CPU Only'}")
    if cuda_ok:
        st.markdown(f"**GPU:** {torch.cuda.get_device_name(0)}")
    st.markdown(f"**PyTorch:** {torch.__version__}")

    import psutil, platform
    mem = psutil.virtual_memory()
    st.markdown(f"**RAM:** {mem.used/1e9:.1f}/{mem.total/1e9:.1f} GB")
    st.markdown(f"**CPU:** {psutil.cpu_percent():.0f}%")

    st.markdown("---")
    st.subheader("🎛️ Settings")
    model_choice = st.selectbox("Model Architecture", ["resnet", "custom", "efficientnet"])
    confidence_threshold = st.slider("Confidence Threshold", 0.5, 1.0, 0.7, 0.05)
    show_probabilities = st.checkbox("Show All Probabilities", value=True)

    st.markdown("---")
    st.markdown("""
    <div class='info-box'>
        ⚠️ <strong>Disclaimer:</strong> This system is for research and educational purposes only. 
        Not for clinical diagnosis.
    </div>
    """, unsafe_allow_html=True)


# ─── Main Content ────────────────────────────────────────────────────────

st.title("🫁 AI Medical Imaging")
st.markdown("**Pneumonia Detection & CPU/GPU Performance Benchmarking**")
st.markdown("---")

# ─── Tabs ────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Image Analysis",
    "⚡ Benchmarking",
    "📊 Graphs",
    "📋 History"
])


# ══════════════════════════════════════════════════════════════════════
#  TAB 1: IMAGE ANALYSIS
# ══════════════════════════════════════════════════════════════════════

with tab1:
    col_upload, col_result = st.columns([1, 1])

    with col_upload:
        st.subheader("📤 Upload Chest X-Ray")
        uploaded = st.file_uploader(
            "Drag & drop or click to upload",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            help="Upload a frontal chest X-ray image for pneumonia detection"
        )

        use_synthetic = st.checkbox("🧪 Use Synthetic Demo Image", value=not bool(uploaded))

        if uploaded or use_synthetic:
            if use_synthetic and not uploaded:
                # Generate synthetic image
                from utils.data_utils import SyntheticMedicalDataset
                ds = SyntheticMedicalDataset(n_samples=2)
                demo_class = st.selectbox("Demo class:", ["Normal (0)", "Pneumonia (1)"])
                label = 0 if "Normal" in demo_class else 1
                pil_image = ds._generate_xray(label)
                st.info("Using synthetically generated X-ray image for demonstration")
            else:
                pil_image = Image.open(uploaded).convert("RGB")

            st.image(pil_image, caption="Input Image", use_column_width=True)

            analyze_btn = st.button("🚀 Analyze Image", use_container_width=True, type="primary")

    with col_result:
        st.subheader("🔍 Analysis Results")

        if (uploaded or use_synthetic) and "analyze_btn" in dir() and analyze_btn:
            with st.spinner("Running AI inference..."):
                try:
                    engine = load_engine()
                    result = engine.predict(pil_image, return_all=True)

                    # Main prediction display
                    pred_class = result["predicted_class"]
                    confidence = result["confidence"]
                    risk = result["risk_level"]

                    css_class = "pred-normal" if pred_class == "Normal" else "pred-pneumonia"
                    icon = "✅" if pred_class == "Normal" else "⚠️"
                    color = "#3fb950" if pred_class == "Normal" else "#f85149"

                    st.markdown(f"""
                    <div class='{css_class}'>
                        <div class='pred-class' style='color: {color};'>{icon} {pred_class}</div>
                        <div class='pred-conf'>Confidence: {confidence:.1%}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("")

                    # Metrics
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.markdown(f"""<div class='metric-card'>
                            <div class='metric-value'>{confidence:.1%}</div>
                            <div class='metric-label'>Confidence</div>
                        </div>""", unsafe_allow_html=True)
                    with m2:
                        st.markdown(f"""<div class='metric-card'>
                            <div class='metric-value'>{result['inference_time_ms']:.1f}ms</div>
                            <div class='metric-label'>Inference Time</div>
                        </div>""", unsafe_allow_html=True)
                    with m3:
                        risk_css = {
                            "LOW": "risk-low",
                            "MODERATE-HIGH": "risk-moderate",
                            "HIGH": "risk-high",
                        }.get(risk, "risk-moderate")
                        st.markdown(f"""<div class='metric-card'>
                            <div class='metric-value {risk_css}'>{risk}</div>
                            <div class='metric-label'>Risk Level</div>
                        </div>""", unsafe_allow_html=True)

                    # Description
                    st.info(f"📋 {result['description']}")
                    st.caption(f"🖥️ Device: `{result['device']}`")

                    # All probabilities
                    if show_probabilities and result.get("all_probabilities"):
                        st.subheader("📊 Class Probabilities")
                        probs = result["all_probabilities"]

                        fig, ax = plt.subplots(figsize=(6, 2.5))
                        fig.patch.set_facecolor("#0d1117")
                        ax.set_facecolor("#161b22")

                        classes = list(probs.keys())
                        values  = [probs[c] * 100 for c in classes]
                        colors  = ["#3fb950" if c == "Normal" else "#f85149" for c in classes]

                        bars = ax.barh(classes, values, color=colors, alpha=0.85, height=0.5)
                        ax.set_xlim(0, 105)
                        ax.set_xlabel("Probability (%)", color="#8b949e")
                        ax.tick_params(colors="#c9d1d9")
                        for spine in ax.spines.values():
                            spine.set_edgecolor("#30363d")

                        for bar, val in zip(bars, values):
                            ax.text(val + 1, bar.get_y() + bar.get_height()/2,
                                    f"{val:.1f}%", va="center", color="#e6edf3", fontsize=10)

                        ax.invert_yaxis()
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)

                    # Save to history
                    st.session_state.prediction_history.append({
                        "timestamp": time.strftime("%H:%M:%S"),
                        "class": pred_class,
                        "confidence": f"{confidence:.1%}",
                        "time_ms": f"{result['inference_time_ms']:.1f}",
                        "risk": risk,
                    })

                except Exception as e:
                    st.error(f"❌ Inference failed: {e}")
        else:
            st.markdown("""
            <div class='info-box'>
                Upload a chest X-ray image and click <strong>Analyze Image</strong> to begin.
                The AI model will classify the image as Normal or Pneumonia.
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  TAB 2: BENCHMARKING
# ══════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("⚡ CPU vs GPU Performance Benchmark")

    col_cfg, col_run = st.columns([1, 1])

    with col_cfg:
        st.markdown("**Benchmark Configuration**")

        batch_options = st.multiselect(
            "Batch Sizes",
            options=[1, 2, 4, 8, 16, 32, 64],
            default=[1, 4, 8, 16, 32]
        )
        n_runs = st.slider("Number of Runs per Config", 5, 100, 20)
        model_sel = st.selectbox("Model for Benchmark", ["resnet", "custom"])

        run_btn = st.button("🚀 Run Benchmark", use_container_width=True, type="primary")

    with col_run:
        st.markdown("**Live Results**")

        if run_btn:
            if not batch_options:
                st.warning("Select at least one batch size")
            else:
                progress = st.progress(0, text="Starting benchmark...")
                result_placeholder = st.empty()

                with st.spinner(f"Benchmarking {len(batch_options)} batch sizes × {n_runs} runs..."):
                    try:
                        from benchmarks.cpu_gpu_benchmark import BenchmarkRunner

                        runner = BenchmarkRunner(model_name=model_sel)
                        progress.progress(20, "Running CPU benchmarks...")

                        cpu_results = runner.run_cpu_benchmark(batch_options, n_runs)
                        progress.progress(60, "Running GPU benchmarks (if available)...")

                        gpu_results = runner.run_gpu_benchmark(batch_options, n_runs)
                        progress.progress(90, "Computing statistics...")

                        st.session_state.benchmark_results = {
                            "cpu_results": cpu_results,
                            "gpu_results": gpu_results,
                        }

                        progress.progress(100, "Complete!")
                        st.success(f"✅ Benchmark complete! {len(cpu_results)} CPU configs tested.")

                    except Exception as e:
                        st.error(f"Benchmark failed: {e}")

    # Show results table
    if st.session_state.benchmark_results:
        st.markdown("---")
        st.subheader("📊 Results Table")

        import pandas as pd

        cpu_r = st.session_state.benchmark_results.get("cpu_results", [])
        gpu_r = st.session_state.benchmark_results.get("gpu_results", [])

        if cpu_r:
            cpu_df = pd.DataFrame([{
                "Batch Size": r["batch_size"],
                "Avg Time (ms)": f"{r['avg_inference_time_ms']:.2f}",
                "Throughput (img/s)": f"{r['throughput_imgs_per_sec']:.1f}",
                "RAM (MB)": f"{r.get('total_ram_mb', 0):.0f}",
                "Latency/Image (ms)": f"{r.get('latency_per_image_ms', 0):.3f}",
            } for r in cpu_r])

            st.markdown("**🖥️ CPU Results**")
            st.dataframe(cpu_df, use_container_width=True)

        if gpu_r:
            gpu_df = pd.DataFrame([{
                "Batch Size": r["batch_size"],
                "Avg Time (ms)": f"{r['avg_inference_time_ms']:.2f}",
                "Throughput (img/s)": f"{r['throughput_imgs_per_sec']:.1f}",
                "VRAM (MB)": f"{r.get('gpu_peak_memory_mb', 0):.0f}",
                "Latency/Image (ms)": f"{r.get('latency_per_image_ms', 0):.3f}",
            } for r in gpu_r])

            st.markdown("**🎮 GPU Results**")
            st.dataframe(gpu_df, use_container_width=True)
        elif cpu_r:
            st.info("GPU not available — showing CPU-only results")


# ══════════════════════════════════════════════════════════════════════
#  TAB 3: GRAPHS
# ══════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("📊 Performance Visualizations")

    gen_btn = st.button("🎨 Generate All Graphs", type="primary")

    if gen_btn:
        with st.spinner("Generating graphs..."):
            try:
                from benchmarks.graph_generator import BenchmarkVisualizer, TrainingVisualizer

                viz = BenchmarkVisualizer()
                paths = viz.generate_all()

                tv = TrainingVisualizer()
                tv.plot_training_history()

                st.success(f"✅ Generated {len(paths) + 1} graphs!")
            except Exception as e:
                st.error(f"Graph generation failed: {e}")

    # Display generated graphs
    graph_dir = Path("graphs")
    if graph_dir.exists():
        png_files = sorted(graph_dir.glob("*.png"))
        if png_files:
            cols = st.columns(2)
            for i, png in enumerate(png_files):
                with cols[i % 2]:
                    img = Image.open(png)
                    st.image(img, caption=png.name, use_column_width=True)
        else:
            st.info("Click 'Generate All Graphs' to create performance visualizations.")


# ══════════════════════════════════════════════════════════════════════
#  TAB 4: HISTORY
# ══════════════════════════════════════════════════════════════════════

with tab4:
    st.subheader("📋 Prediction History")

    if st.session_state.prediction_history:
        import pandas as pd
        df = pd.DataFrame(st.session_state.prediction_history)

        # Summary stats
        c1, c2, c3 = st.columns(3)
        total = len(df)
        pneumonia_count = (df["class"] == "Pneumonia").sum()
        normal_count = total - pneumonia_count

        with c1:
            st.metric("Total Predictions", total)
        with c2:
            st.metric("Normal", normal_count, delta=None)
        with c3:
            st.metric("Pneumonia", pneumonia_count, delta=None)

        st.dataframe(df, use_container_width=True)

        if st.button("Clear History"):
            st.session_state.prediction_history = []
            st.rerun()
    else:
        st.info("No predictions yet. Go to 'Image Analysis' tab to analyze images.")


# ─── Footer ────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #8b949e; font-size: 0.8rem;'>
    AI Medical Imaging System v1.0.0 | Research & Educational Use Only | 
    Built with PyTorch + Streamlit
</div>
""", unsafe_allow_html=True)
