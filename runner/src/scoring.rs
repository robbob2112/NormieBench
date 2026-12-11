// Codex: Group the fixed scoring formula and stability checks so profile changes can be reviewed together.
use super::{
    BenchRow, ScenarioScore, Scores, BASKET_RANGE_LIMIT_MULTIPLIER, REF_PP, REF_TG, REPETITIONS,
    SCENARIOS,
};
use anyhow::{anyhow, bail, Result};
use std::cmp::Ordering;

pub(super) fn find_row(rows: &[BenchRow], prompt: u64, generated: u64) -> Result<&BenchRow> {
    rows.iter()
        .find(|row| row.n_prompt == prompt && row.n_gen == generated)
        .ok_or_else(|| anyhow!("missing pp{prompt}/tg{generated} measurement"))
}

pub(super) fn calculate_scores(
    rows: &[BenchRow],
    publishable_max_basket_cv_percent: f64,
) -> Result<Scores> {
    let max_row_cv_percent = rows.iter().map(robust_cv_percent).fold(0.0, f64::max);
    let mut scenarios = Vec::new();
    let mut basket_seconds = 0.0;
    let mut reference_basket_seconds = 0.0;
    let mut basket_samples_ns = vec![0.0; REPETITIONS];
    for &(name, prompt, generated) in SCENARIOS {
        let row = find_row(rows, prompt, generated)?;
        if row.samples_ns.len() != REPETITIONS {
            bail!("pp{prompt}/tg{generated} did not return {REPETITIONS} samples");
        }
        for (basket_sample, row_sample) in basket_samples_ns.iter_mut().zip(&row.samples_ns) {
            *basket_sample += row_sample;
        }
        let actual_seconds = median_ns(row) / 1e9;
        let reference_seconds = prompt as f64 / REF_PP + generated as f64 / REF_TG;
        let score = reference_seconds / actual_seconds * 1000.0;
        basket_seconds += actual_seconds;
        reference_basket_seconds += reference_seconds;
        scenarios.push(ScenarioScore {
            name,
            prompt_tokens: prompt,
            generated_tokens: generated,
            measured_seconds: round2(actual_seconds),
            reference_seconds: round2(reference_seconds),
            score: round2(score),
        });
    }
    let basket_cv_percent = robust_cv_values(&basket_samples_ns);
    let basket_range_percent = range_percent(&basket_samples_ns);
    let prompt_row = find_row(rows, 2048, 0)?;
    let generation_row = find_row(rows, 0, 128)?;
    Ok(Scores {
        score: round2(reference_basket_seconds / basket_seconds * 1000.0),
        prompt_tokens_per_second: round2(2048.0 / (median_ns(prompt_row) / 1e9)),
        generation_tokens_per_second: round2(128.0 / (median_ns(generation_row) / 1e9)),
        basket_seconds: round2(basket_seconds),
        reference_basket_seconds: round2(reference_basket_seconds),
        scenarios,
        basket_cv_percent: round2(basket_cv_percent),
        basket_range_percent: round2(basket_range_percent),
        max_row_cv_percent: round2(max_row_cv_percent),
        stable: basket_cv_percent <= publishable_max_basket_cv_percent
            && basket_range_percent
                <= publishable_max_basket_cv_percent * BASKET_RANGE_LIMIT_MULTIPLIER,
    })
}

pub(super) fn median_ns(row: &BenchRow) -> f64 {
    if row.samples_ns.is_empty() {
        return row.avg_ns;
    }
    median_values(&row.samples_ns)
}

fn median_values(source: &[f64]) -> f64 {
    let mut values = source.to_vec();
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

pub(super) fn robust_cv_percent(row: &BenchRow) -> f64 {
    robust_cv_values(&row.samples_ns)
}

/// full spread relative to the median. `robust_cv_values` uses MAD, which is
/// degenerate at three samples: one deviation is always zero, so MAD collapses
/// to the smaller of the two remaining deviations and a single catastrophic
/// repetition reports the same variation as a perfectly clean run. This is the
/// gate that catches that case.
fn range_percent(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 100.0;
    }
    let center = median_values(samples);
    if center <= 0.0 || !center.is_finite() {
        return 100.0;
    }
    if samples.len() < 2 {
        return 0.0;
    }
    let highest = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lowest = samples.iter().copied().fold(f64::INFINITY, f64::min);
    (highest - lowest) / center * 100.0
}

fn robust_cv_values(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 100.0;
    }
    let center = median_values(samples);
    if center <= 0.0 || !center.is_finite() {
        return 100.0;
    }
    if samples.len() < 2 {
        return 0.0;
    }
    let mut deviations = samples
        .iter()
        .map(|sample| (sample - center).abs())
        .collect::<Vec<_>>();
    deviations.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = deviations.len() / 2;
    let mad = if deviations.len() % 2 == 0 {
        (deviations[middle - 1] + deviations[middle]) / 2.0
    } else {
        deviations[middle]
    };
    1.4826 * mad / center * 100.0
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EXPECTED_ROWS, PROFILE_ID};

    // Codex: Verify that the runner and published v7 profile describe the same workloads and score.
    #[test]
    fn scoring_matches_published_profile() {
        let profile: serde_json::Value =
            serde_json::from_str(include_str!("../profiles/universal-v7.json")).unwrap();
        assert_eq!(profile["profile_id"], PROFILE_ID);
        assert_eq!(profile["repetitions"], REPETITIONS);
        let score = &profile["score"];
        assert_eq!(
            score["reference_prompt_tokens_per_second"].as_f64(),
            Some(REF_PP)
        );
        assert_eq!(
            score["reference_generation_tokens_per_second"].as_f64(),
            Some(REF_TG)
        );
        let workloads = profile["workloads"].as_array().unwrap();
        assert_eq!(workloads.len(), SCENARIOS.len());
        for (row, &(name, prompt, generated)) in workloads.iter().zip(SCENARIOS) {
            assert_eq!(row["name"], name);
            assert_eq!(row["prompt_tokens"], prompt);
            assert_eq!(row["generated_tokens"], generated);
        }
        let published_rows = profile["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .chain(workloads)
            .map(|row| {
                (
                    row["prompt_tokens"].as_u64().unwrap(),
                    row["generated_tokens"].as_u64().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(published_rows, EXPECTED_ROWS);
    }
}
