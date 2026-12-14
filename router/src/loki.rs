//! Ships log lines to Loki in the background, batched once a second, with the same
//! labels the Python processes use (worker_name, application, component, severity).
//! A slow or failing Loki never blocks the router; lines are dropped instead.

use std::fmt::Write as _;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::json;
use tokio::sync::mpsc;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context, Layer};

pub struct LokiLayer {
    tx: mpsc::Sender<(u128, Level, String)>,
}

struct Line(String);

impl Visit for Line {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.0, "{value:?}");
        } else {
            let _ = write!(self.0, " {}={value:?}", field.name());
        }
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.0.push_str(value);
        } else {
            let _ = write!(self.0, " {}={value}", field.name());
        }
    }
}

impl<S: Subscriber> Layer<S> for LokiLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        // Only our own logs; library internals stay on stdout.
        if !event.metadata().target().starts_with("sc_router") {
            return;
        }
        let mut line = Line(String::new());
        event.record(&mut line);
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        let _ = self.tx.try_send((ts, *event.metadata().level(), line.0));
    }
}

pub fn layer(url: String, user: String, password: String, worker: String, component: String) -> LokiLayer {
    let (tx, mut rx) = mpsc::channel::<(u128, Level, String)>(10_000);
    tokio::spawn(async move {
        let client = reqwest::Client::new();
        let push = format!("{}/loki/api/v1/push", url.trim_end_matches('/'));
        let mut batch = Vec::new();
        loop {
            let first = rx.recv().await;
            let Some(first) = first else { return };
            batch.push(first);
            tokio::time::sleep(Duration::from_secs(1)).await;
            while let Ok(line) = rx.try_recv() {
                batch.push(line);
            }
            let mut streams: Vec<serde_json::Value> = Vec::new();
            for level in [Level::ERROR, Level::WARN, Level::INFO, Level::DEBUG, Level::TRACE] {
                let values: Vec<_> = batch
                    .iter()
                    .filter(|(_, l, _)| *l == level)
                    .map(|(ts, _, line)| json!([ts.to_string(), line]))
                    .collect();
                if !values.is_empty() {
                    let severity = match level {
                        Level::WARN => "warning".to_string(),
                        l => l.as_str().to_lowercase(),
                    };
                    streams.push(json!({
                        // logger="root" is the label every Stablecog app sets; the admin logs page filters on it
                        "stream": {"logger": "root", "worker_name": worker, "application": "sc-worker", "component": component, "severity": severity},
                        "values": values,
                    }));
                }
            }
            batch.clear();
            let res = client
                .post(&push)
                .timeout(Duration::from_secs(10))
                .basic_auth(&user, Some(&password))
                .json(&json!({"streams": streams}))
                .send()
                .await;
            match res {
                Ok(r) if r.status().is_success() => {}
                Ok(r) => eprintln!("loki push failed: HTTP {}", r.status()),
                Err(e) => eprintln!("loki push failed: {}", e.without_url()),
            }
        }
    });
    LokiLayer { tx }
}
