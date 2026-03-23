#!/usr/bin/env bash
# ============================================================
#  AI Medical Imaging — Environment Setup Script
#  Run: bash scripts/setup.sh
# ============================================================

set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; BOLD='\033[1m'; NC='\033[0m'

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
log()  { echo -e "${GREEN}[setup]${NC} $*"; }
warn() { echo -e "${YELLOW}[warn] ${NC} $*"; }
err()  { echo -e "${RED}[error]${NC} $*" >&2; }

echo -e "${BOLD}"
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  AI Medical Imaging — Setup Script                       ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── Create directories ──────────────────────────────────────
log "Creating output directories…"
mkdir -p "$ROOT"/{results,graphs,logs,uploads}

# ── Python ──────────────────────────────────────────────────
log "Setting up Python environment…"
if ! command -v python3 &>/dev/null; then
    err "python3 not found. Install Python 3.9+ and retry."
    exit 1
fi

PYTHON_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
log "Python $PYTHON_VER detected"

cd "$ROOT"
if [ ! -d ".venv" ]; then
    log "Creating virtual environment (.venv)…"
    python3 -m venv .venv
fi

log "Activating venv and installing Python deps…"
# shellcheck disable=SC1091
source .venv/bin/activate

pip install --quiet --upgrade pip wheel setuptools
pip install --quiet -r python/requirements.txt
log "Python dependencies installed ✅"

# GPU check
python3 -c "import torch; print('  CUDA available:', torch.cuda.is_available())" 2>/dev/null || true

# ── Rust ───────────────────────────────────────────────────
if command -v cargo &>/dev/null; then
    log "Building Rust orchestrator…"
    cd "$ROOT/rust" && cargo build --release --quiet
    log "Rust build complete ✅"
    cd "$ROOT"
else
    warn "Rust/cargo not found. Skipping Rust build."
    warn "Install: https://rustup.rs"
fi

# ── C ──────────────────────────────────────────────────────
if command -v gcc &>/dev/null; then
    log "Compiling C benchmark…"
    cd "$ROOT/c"
    gcc -O3 -march=native -fopenmp cpu_benchmark.c -o cpu_benchmark -lm 2>/dev/null || \
    gcc -O3 cpu_benchmark.c -o cpu_benchmark -lm
    log "C build complete ✅"
    cd "$ROOT"
else
    warn "gcc not found. Skipping C build."
fi

# ── C++ ────────────────────────────────────────────────────
if command -v g++ &>/dev/null; then
    log "Compiling C++ GPU accelerator…"
    cd "$ROOT/cpp"
    g++ -O3 -march=native -std=c++17 -fopenmp gpu_accel.cpp -o gpu_accel 2>/dev/null || \
    g++ -O3 -std=c++17 gpu_accel.cpp -o gpu_accel
    log "C++ build complete ✅"
    cd "$ROOT"
else
    warn "g++ not found. Skipping C++ build."
fi

# ── Node.js ─────────────────────────────────────────────────
if command -v npm &>/dev/null; then
    log "Installing Node.js dependencies…"
    cd "$ROOT/nodejs"
    npm install --silent
    npm run build --silent 2>/dev/null || warn "TypeScript build failed (ts-node will still work)"
    log "Node.js setup complete ✅"
    cd "$ROOT"
else
    warn "npm not found. Skipping Node.js setup."
fi

# ── R ──────────────────────────────────────────────────────
if command -v Rscript &>/dev/null; then
    log "Installing R packages…"
    Rscript -e 'pkgs <- c("ggplot2","dplyr","readr","tidyr","scales","gridExtra")
                new <- pkgs[!(pkgs %in% installed.packages()[,"Package"])]
                if(length(new)) install.packages(new, repos="https://cran.r-project.org", quiet=TRUE)' \
        2>/dev/null || warn "Some R packages could not be installed"
    log "R setup complete ✅"
else
    warn "Rscript not found. Skipping R setup."
fi

# ── Summary ─────────────────────────────────────────────────
echo
echo -e "${BOLD}Setup complete! Run commands:${NC}"
echo
echo "  # Start Python API (port 8000):"
echo "  source .venv/bin/activate && cd python && uvicorn api:app --reload"
echo
echo "  # Start Streamlit dashboard (port 8501):"
echo "  source .venv/bin/activate && cd python && streamlit run dashboard.py"
echo
echo "  # Open HTML frontend:"
echo "  open frontend/index.html"
echo
echo "  # Or run everything at once:"
echo "  bash scripts/run_all.sh"
echo
