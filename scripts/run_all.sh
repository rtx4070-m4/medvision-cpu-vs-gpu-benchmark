#!/usr/bin/env bash
# ============================================================
#  AI Medical Imaging — Run All Services
#  Usage: bash scripts/run_all.sh [--no-gui] [--api-only]
# ============================================================

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/.venv/bin/activate"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[run]${NC} $*"; }
warn() { echo -e "${YELLOW}[warn]${NC} $*"; }

API_ONLY=false; NO_GUI=false
for arg in "$@"; do
  case $arg in
    --api-only) API_ONLY=true ;;
    --no-gui)   NO_GUI=true   ;;
  esac
done

PIDS=()
cleanup() {
    echo; log "Shutting down all services…"
    for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

# Activate venv
[ -f "$VENV" ] && source "$VENV" || { warn "venv not found — run setup.sh first"; exit 1; }

# ── Python FastAPI ──────────────────────────────────────────
log "Starting Python FastAPI (port 8000)…"
cd "$ROOT/python"
uvicorn api:app --host 0.0.0.0 --port 8000 --log-level warning &
PIDS+=($!)
sleep 2

# ── Streamlit (unless --no-gui / --api-only) ────────────────
if ! $API_ONLY && ! $NO_GUI; then
    log "Starting Streamlit dashboard (port 8501)…"
    streamlit run dashboard.py --server.port 8501 \
        --server.headless true --logger.level error &
    PIDS+=($!)
fi

# ── Node.js gateway (if built) ──────────────────────────────
if ! $API_ONLY && [ -f "$ROOT/nodejs/dist/server.js" ]; then
    log "Starting TypeScript gateway (port 3000)…"
    node "$ROOT/nodejs/dist/server.js" &
    PIDS+=($!)
fi

# ── PHP server ──────────────────────────────────────────────
if ! $API_ONLY && command -v php &>/dev/null; then
    log "Starting PHP API (port 8080)…"
    php -S 0.0.0.0:8080 "$ROOT/php/api.php" -t "$ROOT" &>/dev/null &
    PIDS+=($!)
fi

# ── Quick benchmarks ────────────────────────────────────────
cd "$ROOT"
if [ -f "c/cpu_benchmark" ]; then
    log "Running C CPU benchmark…"
    ./c/cpu_benchmark > logs/c_benchmark.log 2>&1 &
    PIDS+=($!)
fi
if [ -f "cpp/gpu_accel" ]; then
    log "Running C++ benchmark…"
    ./cpp/gpu_accel > logs/cpp_benchmark.log 2>&1 &
    PIDS+=($!)
fi
if command -v cargo &>/dev/null && [ -f "rust/Cargo.toml" ]; then
    log "Running Rust orchestrator…"
    (cd rust && cargo run --release -q 2>/dev/null) > logs/rust_benchmark.log 2>&1 &
    PIDS+=($!)
fi

echo
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  All services running. URLs:${NC}"
echo "    Python API   →  http://localhost:8000"
echo "    API Docs     →  http://localhost:8000/docs"
if ! $API_ONLY && ! $NO_GUI; then
echo "    Dashboard    →  http://localhost:8501"
fi
if ! $API_ONLY; then
echo "    TS Gateway   →  http://localhost:3000"
echo "    PHP API      →  http://localhost:8080"
echo "    HTML UI      →  file://$ROOT/frontend/index.html"
fi
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo "  Press Ctrl+C to stop all services."
echo

wait
