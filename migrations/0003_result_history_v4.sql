ALTER TABLE results RENAME TO legacy_results_archive;

CREATE TABLE results (
  result_id TEXT PRIMARY KEY,
  machine_id TEXT NOT NULL,
  submitted_at TEXT NOT NULL,
  benchmark_profile TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'accepted'
    CHECK (status IN ('accepted', 'review', 'hidden')),
  payload TEXT NOT NULL
);

CREATE INDEX idx_results_status_profile_submitted
  ON results(status, benchmark_profile, submitted_at DESC);

CREATE INDEX idx_results_machine_profile_submitted
  ON results(machine_id, benchmark_profile, submitted_at DESC);
