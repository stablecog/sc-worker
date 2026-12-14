//! Jobs: parsing a queue message, running it on the model processes, and delivering
//! the result. The webhook payloads are the same as the old Python worker's: the
//! message echoed back with status, started_at, completed_at, metrics, nsfw_count,
//! output.images and error filled in.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use lapin::Acker;
use lapin::options::BasicAckOptions;
use serde_json::{Map, Value, json};

use crate::instances::{self, CallError};
use crate::state::State;

pub const DEFAULT_MODEL: &str = "Stable Diffusion 3";
const EVENTS: [&str; 4] = ["start", "output", "logs", "completed"];

pub struct Job {
    pub seq: u64,
    pub id: String,
    pub priority: u8,
    pub received: Instant,
    pub generation: u64,
    pub acker: Acker,
    pub msg: Map<String, Value>,
    pub events: HashSet<String>,
    pub model: String,
    /// The upscaler for upscale and generate_and_upscale jobs (sc-go sends the
    /// upscale model's name as input.upscale_model, and as input.model for upscales).
    pub upscale_model: Option<String>,
    pub process_type: String,
    pub num_outputs: u64,
    pub waiting_logged: bool,
}

/// Parse a delivery. Messages the old worker would have dropped without a webhook
/// (not JSON, no webhook_url, invalid webhook_events_filter) come back as Err, and the
/// caller acks them.
pub fn parse(data: &[u8]) -> Result<(Map<String, Value>, HashSet<String>), String> {
    let msg: Map<String, Value> = serde_json::from_slice(data).map_err(|e| format!("invalid JSON: {e}"))?;
    if !msg.get("webhook_url").is_some_and(Value::is_string) {
        return Err("message has no webhook_url".into());
    }
    let events = match msg.get("webhook_events_filter") {
        None => EVENTS.iter().map(|e| e.to_string()).collect(),
        Some(filter) => {
            let list = filter.as_array().ok_or("webhook_events_filter is not a list")?;
            let mut events = HashSet::from(["completed".to_string()]);
            for ev in list {
                match ev.as_str() {
                    Some(e) if EVENTS.contains(&e) => {
                        events.insert(e.to_string());
                    }
                    _ => return Err(format!("Invalid webhook event {ev}! Must be one of {EVENTS:?}")),
                }
            }
            events
        }
    };
    Ok((msg, events))
}

fn input_str<'a>(msg: &'a Map<String, Value>, key: &str, default: &'a str) -> &'a str {
    msg.get("input").and_then(|i| i.get(key)).and_then(Value::as_str).unwrap_or(default)
}

pub fn short_id(id: &str) -> &str {
    id.get(..8).unwrap_or(id)
}

impl Job {
    pub fn new(seq: u64, id: String, priority: u8, generation: u64, acker: Acker, msg: Map<String, Value>, events: HashSet<String>) -> Self {
        let model = input_str(&msg, "model", DEFAULT_MODEL).to_string();
        let process_type = input_str(&msg, "process_type", "generate").to_string();
        let upscale_model = msg
            .get("input")
            .and_then(|i| i.get("upscale_model").or_else(|| if process_type == "upscale" { i.get("model") } else { None }))
            .and_then(Value::as_str)
            .map(String::from);
        let num_outputs = msg.get("input").and_then(|i| i.get("num_outputs")).and_then(Value::as_u64).unwrap_or(1);
        Self {
            seq, id, priority, received: Instant::now(), generation, acker, msg, events,
            model, upscale_model, process_type, num_outputs, waiting_logged: false,
        }
    }

    /// The job's ID as logs show it: the first 8 characters are plenty to find it.
    pub fn short_id(&self) -> &str {
        short_id(&self.id)
    }

    /// The model processes this job needs, in order: (key, op). Models are found by
    /// the name jobs use (models.conf: key=name).
    pub fn route(&self, models: &[(String, String)]) -> Result<Vec<(String, &'static str)>, String> {
        let key_of = |name: &str| models.iter().find(|(_, n)| n == name).map(|(k, _)| k.clone());
        let generator = || {
            key_of(&self.model).ok_or_else(|| format!("Model \"{}\" is not available on this worker", self.model))
        };
        let upscaler = || match &self.upscale_model {
            Some(name) => key_of(name).ok_or_else(|| format!("Upscale model \"{name}\" is not available on this worker")),
            None => Err("No upscale model given (input.upscale_model)".to_string()),
        };
        Ok(match self.process_type.as_str() {
            "upscale" => vec![(upscaler()?, "upscale")],
            "generate_and_upscale" => vec![(generator()?, "generate"), (upscaler()?, "upscale")],
            // anything else is validated (and rejected) by the model process
            _ => vec![(generator()?, "generate")],
        })
    }

    pub fn summary(&self) -> String {
        if self.process_type == "upscale" {
            format!("upscale with {} | priority {}", self.upscale_model.as_deref().unwrap_or("?"), self.priority)
        } else {
            format!("{} | {} | {} output(s) | priority {}", self.model, self.process_type, self.num_outputs, self.priority)
        }
    }
}

pub fn timestamp(t: DateTime<Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

struct Output {
    images: Vec<(String, Vec<u8>)>, // (format, bytes)
    nsfw_count: u64,
}

/// Run a job on the GPU (the model processes), then hand delivery off to a background
/// task so the next job can start right away.
pub async fn execute(state: &Arc<State>, job: Job) {
    let mut resp = job.msg.clone();
    resp.insert("status".into(), json!("processing"));
    resp.insert("outputs".into(), Value::Null);
    resp.insert("logs".into(), json!(""));

    let Some(input) = job.msg.get("input").cloned() else {
        resp.insert("status".into(), json!("failed"));
        resp.insert("error".into(), json!("'input'"));
        tracing::error!("🔴 Job {} has no input", job.short_id());
        spawn_finish(state, job, resp, None, None);
        return;
    };

    let started = Utc::now();
    let t0 = Instant::now();
    resp.insert("started_at".into(), json!(timestamp(started)));
    let start_hook = job.events.contains("start").then(|| {
        let state = state.clone();
        let url = job.msg["webhook_url"].as_str().unwrap_or_default().to_string();
        let body = Value::Object(resp.clone());
        tokio::spawn(async move { state.delivery.webhook(&url, &body).await })
    });

    tracing::info!("🟡 Job {} started | {}", job.short_id(), job.summary());
    let result = run(state, &job, &input).await;
    let completed = Utc::now();
    let predict_time = (completed - started).num_microseconds().unwrap_or(0) as f64 / 1e6;

    match result {
        Ok(out) if out.images.is_empty() && out.nsfw_count == 0 => {
            fail(&mut resp, completed, "Missing outputs and nsfw_count");
            tracing::error!("🔴 Job {} failed: Missing outputs and nsfw_count", job.short_id());
            spawn_finish(state, job, resp, start_hook, None);
        }
        Ok(out) => {
            resp.insert("nsfw_count".into(), json!(out.nsfw_count));
            resp.insert("completed_at".into(), json!(timestamp(completed)));
            resp.insert("status".into(), json!("succeeded"));
            resp.insert("metrics".into(), json!({"predict_time": predict_time}));
            tracing::info!("🟢 Job {} generated {} image(s) in {:.1}s", job.short_id(), out.images.len(), t0.elapsed().as_secs_f64());
            spawn_finish(state, job, resp, start_hook, Some(out));
        }
        Err(e) => {
            tracing::error!("🔴 Job {} failed: {e}", job.short_id());
            fail(&mut resp, completed, &e);
            spawn_finish(state, job, resp, start_hook, None);
        }
    }
}

fn fail(resp: &mut Map<String, Value>, completed: DateTime<Utc>, error: &str) {
    resp.insert("completed_at".into(), json!(timestamp(completed)));
    resp.insert("status".into(), json!("failed"));
    resp.insert("error".into(), json!(error));
}

async fn run(state: &Arc<State>, job: &Job, input: &Value) -> Result<Output, String> {
    let route = job.route(&state.models())?;
    let last = route.len() - 1;
    let mut images: Vec<(Value, Vec<u8>)> = Vec::new();
    let mut nsfw_count = 0;
    for (i, (key, op)) in route.iter().enumerate() {
        let mut header = json!({"op": op, "input": input});
        if i < last {
            // intermediate images go to the next step uncompressed
            header["output"] = json!({"format": "raw"});
        }
        if i > 0 {
            header["images"] = Value::Array(images.iter().map(|(m, _)| m.clone()).collect());
        }
        let blobs: Vec<Vec<u8>> = images.drain(..).map(|(_, b)| b).collect();
        let deadline = if i == 0 { job.received } else { Instant::now() } + state.cfg.hold;
        state.set_step(&format!("{op} on {key}"));
        let t = Instant::now();
        let (resp, out) = call(state, key, &header, &blobs, deadline).await?;
        let timings = &resp["timings"];
        tracing::info!(
            "Job {} | {op} on {key}: {:.1}s (inference {}ms, encode {}ms)",
            job.short_id(), t.elapsed().as_secs_f64(), timings["inference_ms"], timings["encode_ms"]
        );
        if *op == "generate" {
            nsfw_count = resp["nsfw_count"].as_u64().unwrap_or(0);
        }
        let metas = resp["images"].as_array().cloned().unwrap_or_default();
        images = metas.into_iter().zip(out).collect();
    }
    Ok(Output {
        images: images
            .into_iter()
            .map(|(m, b)| (m["format"].as_str().unwrap_or("jpeg").to_string(), b))
            .collect(),
        nsfw_count,
    })
}

/// One request to the active instance of a model. Waits (until `deadline`) while the
/// model has no instance, e.g. mid-swap or restarting. A refusal because the instance
/// is stopping is retried on the next one; a connection that breaks mid-request
/// (process died) is retried once.
async fn call(state: &Arc<State>, key: &str, header: &Value, blobs: &[Vec<u8>], deadline: Instant) -> Result<(Value, Vec<Vec<u8>>), String> {
    let mut broken = 0;
    loop {
        let changed = state.registry.changed.notified();
        let Some(inst) = state.registry.active(key) else {
            if Instant::now() >= deadline {
                return Err(format!("Model process \"{key}\" is not running on this worker"));
            }
            let _ = tokio::time::timeout(Duration::from_secs(1), changed).await;
            continue;
        };
        match instances::call(&inst, header, blobs).await {
            Ok((resp, out)) if resp["ok"].as_bool() == Some(true) => return Ok((resp, out)),
            Ok((resp, _)) if resp["retry"].as_bool() == Some(true) => {
                tracing::info!("{}-{} is stopping, sending the job to the next instance", inst.key, inst.slot);
                state.registry.forget(&inst.path);
            }
            Ok((resp, _)) => return Err(resp["error"].as_str().unwrap_or("unknown error").to_string()),
            Err(CallError::Unreachable(e)) => {
                tracing::warn!("{}-{} unreachable ({e}), forgetting it", inst.key, inst.slot);
                state.registry.forget(&inst.path);
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            Err(CallError::Broken(e)) => {
                broken += 1;
                tracing::error!("🔴 {}-{} broke mid-request: {e}", inst.key, inst.slot);
                state.registry.forget(&inst.path);
                if broken >= 2 {
                    return Err(format!("Model process failed: {e}"));
                }
            }
        }
        state.registry.scan().await;
    }
}

fn spawn_finish(
    state: &Arc<State>,
    job: Job,
    mut resp: Map<String, Value>,
    start_hook: Option<tokio::task::JoinHandle<anyhow::Result<u16>>>,
    output: Option<Output>,
) {
    let state = state.clone();
    let guard = state.finishing();
    tokio::spawn(async move {
        let _guard = guard;
        let t = Instant::now();
        if let Some(out) = output {
            let urls: Vec<String> = job
                .msg
                .get("input")
                .and_then(|i| i.get("signed_urls"))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|u| u.as_str().map(String::from)).collect())
                .unwrap_or_default();
            if !out.images.is_empty() {
                let uploads = out.images.into_iter().enumerate().map(|(i, (fmt, bytes))| {
                    let state = state.clone();
                    let url = urls.get(i).cloned();
                    async move {
                        let url = url.ok_or_else(|| anyhow::anyhow!("No signed URL for output {i}"))?;
                        state.delivery.upload(&url, bytes, content_type(&fmt)).await
                    }
                });
                match futures_util::future::try_join_all(uploads).await {
                    Ok(s3) => {
                        let images: Vec<Value> = s3.into_iter().map(|u| json!({"image": u})).collect();
                        resp.insert("output".into(), json!({"images": images}));
                    }
                    Err(e) => {
                        tracing::error!("🔴 Job {} upload failed: {e}", job.short_id());
                        resp.insert("status".into(), json!("failed"));
                        resp.insert("error".into(), json!(e.to_string()));
                    }
                }
            }
        }
        let upload_ms = t.elapsed().as_millis();

        // the start webhook must land before the completed one
        if let Some(h) = start_hook {
            match h.await {
                Ok(Ok(code)) => tracing::info!("Job {} start webhook: {code}", job.short_id()),
                Ok(Err(e)) => tracing::error!("Job {} start webhook failed: {e}", job.short_id()),
                Err(_) => {}
            }
        }
        let url = job.msg["webhook_url"].as_str().unwrap_or_default();
        let status = resp["status"].as_str().unwrap_or_default().to_string();
        let hook = state.delivery.webhook(url, &Value::Object(resp)).await;
        match &hook {
            Ok(code) => tracing::info!(
                "{} Job {} {status} | upload {upload_ms}ms | webhook {code} | total {:.1}s",
                if status == "succeeded" { "✅" } else { "❌" },
                job.short_id(),
                job.received.elapsed().as_secs_f64()
            ),
            Err(e) => tracing::error!("🔴 Job {} {status}, webhook failed: {e}", job.short_id()),
        }
        state.record(status == "succeeded");
        if let Err(e) = job.acker.ack(BasicAckOptions::default()).await {
            tracing::warn!("Job {} ack failed (connection was lost, it will be redelivered): {e}", job.short_id());
        }
    });
}

fn content_type(fmt: &str) -> &'static str {
    match fmt {
        "png" => "image/png",
        "webp" => "image/webp",
        _ => "image/jpeg",
    }
}

#[cfg(test)]
mod tests {
    use super::short_id;

    #[test]
    fn keeps_the_first_8_characters() {
        assert_eq!(short_id("7e66dda8a3c5ce88f5c02d173b02110e7024bd43a00fe1b4216d148320d38dd1"), "7e66dda8");
        assert_eq!(short_id("#12"), "#12");
    }
}
