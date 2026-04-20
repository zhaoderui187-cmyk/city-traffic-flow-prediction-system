CREATE TABLE prediction_record (
    record_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    model_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    sample_offset INTEGER NOT NULL DEFAULT 0,
    horizon_steps INTEGER,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    request_payload TEXT NOT NULL,
    response_summary TEXT NOT NULL
);

CREATE INDEX idx_prediction_model_time
    ON prediction_record (model_name, dataset_name, created_at DESC);

CREATE TABLE decision_record (
    record_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    llm_provider TEXT NOT NULL,
    llm_model TEXT NOT NULL,
    is_fallback INTEGER NOT NULL DEFAULT 0,
    request_payload TEXT NOT NULL,
    strategy_text TEXT NOT NULL,
    optimized_adjustments TEXT NOT NULL,
    response_summary TEXT NOT NULL
);

CREATE INDEX idx_decision_provider_time
    ON decision_record (llm_provider, created_at DESC);

CREATE TABLE service_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    event_type TEXT NOT NULL,
    level TEXT NOT NULL,
    detail TEXT NOT NULL
);

CREATE INDEX idx_service_log_event_time
    ON service_log (event_type, created_at DESC);
