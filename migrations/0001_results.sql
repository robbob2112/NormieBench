CREATE TABLE IF NOT EXISTS results (
  id TEXT PRIMARY KEY,
  submitted_at TEXT NOT NULL,
  benchmark_profile TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'accepted'
    CHECK (status IN ('accepted', 'review', 'hidden')),
  payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_results_status_submitted
  ON results(status, submitted_at DESC);

CREATE INDEX IF NOT EXISTS idx_results_profile_submitted
  ON results(benchmark_profile, submitted_at DESC);

CREATE TABLE IF NOT EXISTS crash_reports (
  id TEXT PRIMARY KEY,
  submitted_at TEXT NOT NULL,
  payload TEXT NOT NULL
);
