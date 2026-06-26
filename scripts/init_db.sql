CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS tools (
  id              BIGSERIAL PRIMARY KEY,
  vendor          TEXT NOT NULL,
  operation_id    TEXT NOT NULL,
  version         TEXT NOT NULL DEFAULT 'v1',
  display_name    TEXT NOT NULL,
  http_method     TEXT,
  path_template   TEXT,
  base_url        TEXT,
  capability      TEXT NOT NULL,
  risk_tier       TEXT NOT NULL DEFAULT 'read',
  enriched_desc   TEXT NOT NULL,
  input_schema    JSONB NOT NULL DEFAULT '{}',
  output_schema   JSONB NOT NULL DEFAULT '{}',
  param_semantics JSONB NOT NULL DEFAULT '{}',
  auth_ref        TEXT,
  schema_hash     TEXT NOT NULL DEFAULT '',
  is_active       BOOLEAN NOT NULL DEFAULT TRUE,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (vendor, operation_id, version)
);

CREATE TABLE IF NOT EXISTS tool_embeddings (
  id        BIGSERIAL PRIMARY KEY,
  tool_id   BIGINT NOT NULL REFERENCES tools(id) ON DELETE CASCADE,
  kind      TEXT NOT NULL,
  text      TEXT NOT NULL,
  embedding VECTOR(1536) NOT NULL,
  tsv       TSVECTOR
);
CREATE INDEX IF NOT EXISTS te_hnsw ON tool_embeddings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS te_gin  ON tool_embeddings USING gin (tsv);

CREATE TABLE IF NOT EXISTS runs (
  run_id     UUID PRIMARY KEY,
  thread_id  TEXT NOT NULL,
  user_msg   TEXT NOT NULL,
  plan       JSONB,
  status     TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS step_executions (
  id            BIGSERIAL PRIMARY KEY,
  run_id        UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  step_id       TEXT NOT NULL,
  tool_id       BIGINT REFERENCES tools(id),
  resolved_args JSONB,
  response      JSONB,
  status        TEXT NOT NULL,
  hitl_status   TEXT,
  latency_ms    INTEGER,
  error         TEXT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_gold (
  id                BIGSERIAL PRIMARY KEY,
  utterance         TEXT NOT NULL,
  expected_tool_ids BIGINT[] NOT NULL DEFAULT '{}',
  capability        TEXT,
  notes             TEXT
);
