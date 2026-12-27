-- D1 schema for mcp-plugin-judge (Calibration Decisions & Tool Usage Telemetry)

CREATE TABLE IF NOT EXISTS clef_decisions (
  id TEXT PRIMARY KEY,
  workflow TEXT NOT NULL,
  model TEXT NOT NULL,
  input_preview TEXT NOT NULL DEFAULT '',
  questions_json TEXT NOT NULL,
  answers_json TEXT NOT NULL,
  top_confidence REAL,
  band TEXT NOT NULL DEFAULT 'confirm',
  override_label TEXT,
  override_note TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clef_dec_created ON clef_decisions(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_clef_dec_wf ON clef_decisions(workflow, created_at DESC);

CREATE TABLE IF NOT EXISTS tool_telemetry (
  tool_name TEXT PRIMARY KEY,
  call_count INTEGER NOT NULL DEFAULT 0,
  error_count INTEGER NOT NULL DEFAULT 0,
  last_called_at TEXT NOT NULL
);
