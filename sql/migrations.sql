-- ============================================================
--  AI Medical Imaging — Database Migrations
--  Apply in order: V001, V002, V003 ...
--  Each migration is idempotent (safe to re-run).
-- ============================================================

-- ── V001: Initial schema ────────────────────────────────────
-- (See schema.sql for full V001 DDL — run schema.sql first)

-- ── V002: Add graph_paths to benchmark_runs ─────────────────
ALTER TABLE benchmark_runs ADD COLUMN IF NOT EXISTS
    graph_paths TEXT;   -- JSON array of generated graph filenames

-- ── V003: Add is_flagged to predictions ─────────────────────
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS
    is_flagged BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE predictions ADD COLUMN IF NOT EXISTS
    flag_reason TEXT;

CREATE INDEX IF NOT EXISTS idx_predictions_flagged
    ON predictions(is_flagged) WHERE is_flagged = TRUE;

-- ── V004: API rate limiting table ───────────────────────────
CREATE TABLE IF NOT EXISTS api_rate_limits (
    id          SERIAL PRIMARY KEY,
    client_ip   VARCHAR(45) NOT NULL,
    endpoint    VARCHAR(200) NOT NULL,
    window_start TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    request_count INTEGER NOT NULL DEFAULT 1,
    UNIQUE(client_ip, endpoint, window_start)
);

-- ── V005: Model performance tracking ───────────────────────
CREATE TABLE IF NOT EXISTS model_metrics (
    id          SERIAL PRIMARY KEY,
    model_id    INTEGER NOT NULL REFERENCES models(id),
    metric_name VARCHAR(100) NOT NULL,
    metric_value FLOAT NOT NULL,
    dataset     VARCHAR(100),
    recorded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO model_metrics (model_id, metric_name, metric_value, dataset)
SELECT id, 'accuracy', accuracy, 'validation'
FROM models WHERE accuracy IS NOT NULL;

INSERT OR IGNORE INTO model_metrics (model_id, metric_name, metric_value, dataset)
SELECT id, 'auc_roc', auc_roc, 'validation'
FROM models WHERE auc_roc IS NOT NULL;
