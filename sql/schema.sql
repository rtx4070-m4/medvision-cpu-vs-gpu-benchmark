-- ============================================================
--  AI Medical Imaging — Database Schema
--  PostgreSQL 14+ / SQLite 3.35+ compatible
--
--  Tables:
--    patients          — de-identified patient records
--    images            — uploaded medical images
--    predictions       — model inference results
--    benchmark_runs    — performance benchmark sessions
--    benchmark_results — per-batch benchmark data points
--    models            — registered AI model versions
--    api_logs          — API request audit trail
-- ============================================================

-- Enable WAL mode in SQLite for concurrency
-- PRAGMA journal_mode = WAL;
-- PRAGMA foreign_keys = ON;

-- ────────────────────────────────────────────────────────────
--  MODELS
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS models (
    id              SERIAL PRIMARY KEY,
    name            VARCHAR(100)  NOT NULL,
    version         VARCHAR(50)   NOT NULL,
    architecture    VARCHAR(100)  NOT NULL,          -- resnet50, efficientnet, etc.
    num_classes     INTEGER       NOT NULL DEFAULT 2,
    input_size      INTEGER       NOT NULL DEFAULT 224,
    checkpoint_path TEXT,
    accuracy        FLOAT,
    auc_roc         FLOAT,
    parameters_m    FLOAT,                           -- millions of parameters
    is_active       BOOLEAN       NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (name, version)
);

CREATE INDEX IF NOT EXISTS idx_models_active ON models(is_active);

-- ────────────────────────────────────────────────────────────
--  PATIENTS
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS patients (
    id              SERIAL PRIMARY KEY,
    patient_code    VARCHAR(64)   NOT NULL UNIQUE,   -- de-identified
    age_group       VARCHAR(20),                     -- "0-18", "18-40", etc.
    sex             CHAR(1),                         -- M/F/O
    notes           TEXT,
    created_at      TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ────────────────────────────────────────────────────────────
--  IMAGES
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS images (
    id              SERIAL PRIMARY KEY,
    patient_id      INTEGER       REFERENCES patients(id) ON DELETE SET NULL,
    filename        VARCHAR(255)  NOT NULL,
    original_name   VARCHAR(255),
    file_hash       VARCHAR(64)   NOT NULL,          -- SHA-256
    file_size_bytes INTEGER       NOT NULL,
    width_px        INTEGER,
    height_px       INTEGER,
    channels        INTEGER       DEFAULT 3,
    format          VARCHAR(20),                     -- PNG, JPEG, DICOM
    body_part       VARCHAR(100),                    -- chest, brain, etc.
    modality        VARCHAR(50),                     -- X-Ray, MRI, CT
    storage_path    TEXT          NOT NULL,
    uploaded_at     TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (file_hash)
);

CREATE INDEX IF NOT EXISTS idx_images_patient  ON images(patient_id);
CREATE INDEX IF NOT EXISTS idx_images_uploaded ON images(uploaded_at);

-- ────────────────────────────────────────────────────────────
--  PREDICTIONS
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS predictions (
    id              SERIAL PRIMARY KEY,
    image_id        INTEGER       NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model_id        INTEGER       NOT NULL REFERENCES models(id),
    device          VARCHAR(20)   NOT NULL DEFAULT 'cpu', -- cpu / cuda / mps
    predicted_class INTEGER       NOT NULL,
    predicted_label VARCHAR(100)  NOT NULL,
    confidence      FLOAT         NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    risk_level      VARCHAR(20)   NOT NULL,          -- low/medium/high/critical
    probabilities   TEXT          NOT NULL,          -- JSON array
    inference_ms    FLOAT         NOT NULL,
    memory_mb       FLOAT,
    cam_path        TEXT,                            -- Class Activation Map
    is_reviewed     BOOLEAN       NOT NULL DEFAULT FALSE,
    reviewed_by     VARCHAR(100),
    review_label    INTEGER,                         -- ground truth (if known)
    review_notes    TEXT,
    created_at      TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_predictions_image   ON predictions(image_id);
CREATE INDEX IF NOT EXISTS idx_predictions_model   ON predictions(model_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_risk    ON predictions(risk_level);

-- ────────────────────────────────────────────────────────────
--  BENCHMARK RUNS
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS benchmark_runs (
    id              SERIAL PRIMARY KEY,
    run_uuid        VARCHAR(64)   NOT NULL UNIQUE,
    model_id        INTEGER       REFERENCES models(id),
    triggered_by    VARCHAR(100),
    device_cpu      TEXT,                            -- CPU model string
    device_gpu      TEXT,                            -- GPU model string
    os_info         TEXT,
    python_version  VARCHAR(20),
    pytorch_version VARCHAR(20),
    cuda_version    VARCHAR(20),
    total_images    INTEGER       NOT NULL DEFAULT 0,
    batch_sizes     TEXT          NOT NULL,          -- JSON array
    n_runs          INTEGER       NOT NULL DEFAULT 50,
    status          VARCHAR(20)   NOT NULL DEFAULT 'running',
    started_at      TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at    TIMESTAMP,
    error_message   TEXT
);

CREATE INDEX IF NOT EXISTS idx_bench_runs_status  ON benchmark_runs(status);
CREATE INDEX IF NOT EXISTS idx_bench_runs_started ON benchmark_runs(started_at);

-- ────────────────────────────────────────────────────────────
--  BENCHMARK RESULTS (per data point)
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS benchmark_results (
    id              SERIAL PRIMARY KEY,
    run_id          INTEGER       NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    device          VARCHAR(20)   NOT NULL,
    batch_size      INTEGER       NOT NULL,
    mean_ms         FLOAT         NOT NULL,
    std_ms          FLOAT,
    min_ms          FLOAT,
    max_ms          FLOAT,
    p50_ms          FLOAT,
    p95_ms          FLOAT,
    p99_ms          FLOAT,
    throughput      FLOAT         NOT NULL,          -- images/second
    memory_mb       FLOAT,
    gpu_memory_mb   FLOAT,
    recorded_at     TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_bench_results_run    ON benchmark_results(run_id);
CREATE INDEX IF NOT EXISTS idx_bench_results_device ON benchmark_results(device);

-- ────────────────────────────────────────────────────────────
--  API LOGS
-- ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS api_logs (
    id              SERIAL PRIMARY KEY,
    endpoint        VARCHAR(200)  NOT NULL,
    method          VARCHAR(10)   NOT NULL,
    status_code     INTEGER       NOT NULL,
    client_ip       VARCHAR(45),
    request_ms      FLOAT,
    user_agent      TEXT,
    error           TEXT,
    logged_at       TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_api_logs_endpoint ON api_logs(endpoint);
CREATE INDEX IF NOT EXISTS idx_api_logs_logged   ON api_logs(logged_at);
CREATE INDEX IF NOT EXISTS idx_api_logs_status   ON api_logs(status_code);

-- ────────────────────────────────────────────────────────────
--  VIEWS
-- ────────────────────────────────────────────────────────────

-- Latest prediction per image
CREATE VIEW IF NOT EXISTS v_latest_predictions AS
SELECT
    p.*,
    i.filename,
    i.modality,
    i.body_part,
    m.name  AS model_name,
    m.version AS model_version
FROM predictions p
JOIN images i ON i.id = p.image_id
JOIN models m ON m.id = p.model_id
WHERE p.id = (
    SELECT MAX(p2.id) FROM predictions p2 WHERE p2.image_id = p.image_id
);

-- Daily prediction summary
CREATE VIEW IF NOT EXISTS v_daily_summary AS
SELECT
    DATE(created_at)                        AS day,
    COUNT(*)                                AS total_predictions,
    AVG(confidence)                         AS avg_confidence,
    AVG(inference_ms)                       AS avg_inference_ms,
    SUM(CASE WHEN risk_level = 'critical' THEN 1 ELSE 0 END) AS critical_count,
    SUM(CASE WHEN risk_level = 'high'     THEN 1 ELSE 0 END) AS high_count
FROM predictions
GROUP BY DATE(created_at)
ORDER BY day DESC;

-- Benchmark comparison (CPU vs GPU speedup)
CREATE VIEW IF NOT EXISTS v_cpu_gpu_speedup AS
SELECT
    cpu.run_id,
    cpu.batch_size,
    cpu.mean_ms                         AS cpu_mean_ms,
    gpu.mean_ms                         AS gpu_mean_ms,
    ROUND(cpu.mean_ms / gpu.mean_ms, 2) AS speedup,
    cpu.throughput                      AS cpu_throughput,
    gpu.throughput                      AS gpu_throughput
FROM benchmark_results cpu
JOIN benchmark_results gpu
  ON gpu.run_id    = cpu.run_id
 AND gpu.batch_size = cpu.batch_size
WHERE cpu.device = 'cpu'
  AND gpu.device = 'cuda';

-- ────────────────────────────────────────────────────────────
--  SEED DATA
-- ────────────────────────────────────────────────────────────
INSERT OR IGNORE INTO models (name, version, architecture, num_classes,
                               accuracy, auc_roc, parameters_m)
VALUES
    ('ResNet Medical', 'v1.0', 'resnet50',       2, 0.924, 0.971, 25.6),
    ('EfficientNet',   'v1.0', 'efficientnet_b3',2, 0.918, 0.965, 12.2),
    ('Medical CNN',    'v1.0', 'custom_cnn',     2, 0.871, 0.933,  2.8);

-- ────────────────────────────────────────────────────────────
--  USEFUL QUERIES
-- ────────────────────────────────────────────────────────────
-- -- Top-10 slowest predictions:
-- SELECT image_id, model_id, device, inference_ms
-- FROM predictions ORDER BY inference_ms DESC LIMIT 10;
--
-- -- CPU vs GPU speedup by batch size (latest run):
-- SELECT batch_size, speedup FROM v_cpu_gpu_speedup
-- WHERE run_id = (SELECT MAX(id) FROM benchmark_runs WHERE status='completed')
-- ORDER BY batch_size;
--
-- -- Count predictions by risk level today:
-- SELECT risk_level, COUNT(*) FROM predictions
-- WHERE DATE(created_at) = DATE('now') GROUP BY risk_level;
