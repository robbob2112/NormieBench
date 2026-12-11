use super::{LLAMA_TAG, MODEL_REVISION, PROFILE_ID, VERSION};
use anyhow::{bail, Context, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Read, path::Path, time::Duration};

const RESULTS_URL: &str = "https://normiebench.com/results";
const MAX_RESULT_BYTES: u64 = 100_000;

// Codex: Retain the existing environment override for callers enforcing local-only use.
pub(super) fn uploads_disabled() -> bool {
    std::env::var("NORMIEBENCH_NO_SUBMIT").as_deref() == Ok("1")
}

// Codex: Validate the saved profile and send the same bytes the user reviewed.
pub(super) fn submit_saved(path: &Path) -> Result<()> {
    if uploads_disabled() {
        bail!("uploads are disabled by NORMIEBENCH_NO_SUBMIT");
    }
    let mut payload = Vec::new();
    File::open(path)
        .with_context(|| format!("could not open {}", path.display()))?
        .take(MAX_RESULT_BYTES + 1)
        .read_to_end(&mut payload)?;
    if payload.len() as u64 > MAX_RESULT_BYTES {
        bail!("saved result exceeds the submission size limit");
    }
    let result: SavedResult = serde_json::from_slice(&payload).context("invalid saved result")?;
    if result.benchmark_profile != PROFILE_ID
        || result.software.runner_version != VERSION
        || result.software.llama_cpp_tag != LLAMA_TAG
        || result.software.model_revision != MODEL_REVISION
    {
        bail!("public submission requires a managed run from this benchmark version");
    }
    let response = client(Duration::from_secs(30))?
        .post(RESULTS_URL)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(payload)
        .send()?;
    let receipt: SubmissionReceipt = read_receipt(response)?;
    match receipt.status {
        SubmissionStatus::Accepted => {
            let id = receipt.id.strip_prefix("nb-").unwrap_or("");
            if id.len() != 24 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                bail!("server returned an invalid leaderboard ID");
            }
            eprintln!("Published https://normiebench.com/#{}", receipt.id);
        }
        SubmissionStatus::Review => eprintln!("Submitted for review"),
    }
    eprintln!("Result ID {}", receipt.result_id);
    Ok(())
}

// Codex: Parse only the fields needed to recognize managed runs and report server decisions.
#[derive(Deserialize)]
struct SavedResult {
    benchmark_profile: String,
    software: SavedSoftware,
}

#[derive(Deserialize)]
struct SavedSoftware {
    runner_version: String,
    llama_cpp_tag: String,
    model_revision: String,
}

#[derive(Deserialize)]
struct SubmissionReceipt {
    id: String,
    result_id: String,
    status: SubmissionStatus,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum SubmissionStatus {
    Accepted,
    Review,
}

// Codex: Keep request bodies on the documented host and bound response parsing.
fn client(timeout: Duration) -> Result<Client> {
    Ok(Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(format!("normiebench/{VERSION}"))
        .build()?)
}

fn read_receipt<T: serde::de::DeserializeOwned>(
    response: reqwest::blocking::Response,
) -> Result<T> {
    if !response.status().is_success() {
        bail!("submission server returned HTTP {}", response.status());
    }
    serde_json::from_reader(response.take(8192)).context("invalid submission receipt")
}

// Codex: Keep the useful failure category while dropping raw error and hardware details.
pub(super) fn classify_error_stage(message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if ["download", "http", "checksum", "sha-256"]
        .iter()
        .any(|keyword| lower.contains(keyword))
    {
        "download"
    } else if lower.contains("warmup") {
        "warmup"
    } else if lower.contains("llama-bench") || lower.contains("benchmark") {
        "benchmark"
    } else {
        "runner"
    }
}

pub(super) fn submit_crash(error: &anyhow::Error) -> Result<String> {
    #[derive(Serialize)]
    struct CrashReport {
        r#type: &'static str,
        stage: &'static str,
        version: &'static str,
    }

    #[derive(Deserialize)]
    struct CrashReceipt {
        report_id: String,
    }

    let report = CrashReport {
        r#type: "crash",
        stage: classify_error_stage(&format!("{error:#}")),
        version: VERSION,
    };
    let response = client(Duration::from_secs(8))?
        .post(RESULTS_URL)
        .json(&report)
        .send()?;
    let receipt: CrashReceipt = read_receipt(response)?;
    Ok(receipt.report_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Codex: Guard against treating a held or incomplete submission as published.
    #[test]
    fn receipt_requires_status_and_result_id() {
        let review: SubmissionReceipt =
            serde_json::from_str(r#"{"id":"nb-test","result_id":"run","status":"review"}"#)
                .unwrap();
        assert_eq!(review.status, SubmissionStatus::Review);
        assert!(serde_json::from_str::<SubmissionReceipt>(r#"{"id":"nb-test"}"#).is_err());
    }
}
