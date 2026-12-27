use anyhow::{ensure, Result};
use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

pub fn run(port: u16) -> Result<()> {
    let profile: Value = serde_json::from_str(include_str!("../profiles/energy.json"))?;
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(180))
        .build()?;
    let post = |path: &str, body: Value| -> Result<Value> {
        Ok(client
            .post(format!("http://127.0.0.1:{port}/{path}"))
            .json(&body)
            .send()?
            .error_for_status()?
            .json()?)
    };
    let tokenize = |part: &str| -> Result<Vec<u32>> {
        let data = post("tokenize", json!({
            "content": profile[part], "add_special": false, "parse_special": true
        }))?;
        Ok(serde_json::from_value(data["tokens"].clone())?)
    };
    let question = tokenize("question")?;
    ensure!(json!(question) == profile["tokens"], "Expected Qwen2.5 tokenizer");
    let mut prompt = tokenize("prefix")?;
    prompt.extend(question);
    prompt.extend(tokenize("suffix")?);

    let start = Instant::now();
    let reply = post("completion", json!({
        "prompt": prompt, "temperature": 0, "seed": 42, "n_predict": 1024,
        "cache_prompt": false, "stream": false
    }))?;
    let elapsed = start.elapsed().as_secs_f64();
    let answer = reply["content"].as_str().ok_or_else(|| anyhow::anyhow!("Missing content"))?;
    let final_line = answer.trim().trim_end_matches("```").trim_end().lines().last().unwrap_or("");
    let parsed = serde_json::from_str::<Value>(final_line).unwrap_or(Value::Null);
    let passed = ["kWh", "USD"].iter().all(|&key| {
        parsed[key].as_f64() == profile["expected"][key].as_f64()
    });
    let report = json!({
        "publication": "local-only", "test": profile, "prompt_ids": prompt,
        "model": reply["model"], "answer": answer, "result": parsed, "passed": passed,
        "elapsed_seconds": elapsed, "timings": reply["timings"]
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    ensure!(passed, "Functional answer check failed");
    Ok(())
}
