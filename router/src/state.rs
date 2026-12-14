use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::sync::Notify;

use crate::delivery::Delivery;
use crate::instances::Registry;
use crate::jobs::Job;

pub struct Config {
    pub amqp_url: String,
    pub queue: String,
    pub worker_name: String,
    pub slot: String,
    pub run_dir: PathBuf,
    pub models_conf: PathBuf,
    pub status_addr: String,
    pub prefetch: u16,
    /// How long a job waits for its model to have a running instance before failing.
    pub hold: Duration,
}

pub struct Current {
    pub id: String,
    pub summary: String,
    pub step: String,
    pub started: Instant,
}

pub struct State {
    pub cfg: Config,
    pub registry: Registry,
    pub delivery: Delivery,
    pub pending: Mutex<Vec<Job>>,
    pub wake: Notify,
    pub current: Mutex<Option<Current>>,
    pub stopping: AtomicBool,
    pub consuming: AtomicBool,
    pub generation: AtomicU64,
    pub seq: AtomicU64,
    finishing: Arc<AtomicUsize>,
    succeeded: AtomicU64,
    failed: AtomicU64,
    started: chrono::DateTime<chrono::Utc>,
}

/// Counts a job whose upload/webhook is still in flight; dropped when it's done.
pub struct FinishGuard(Arc<AtomicUsize>);

impl Drop for FinishGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl State {
    pub fn new(cfg: Config, delivery: Delivery) -> Self {
        let registry = Registry::new(cfg.run_dir.clone());
        Self {
            cfg,
            registry,
            delivery,
            pending: Mutex::new(Vec::new()),
            wake: Notify::new(),
            current: Mutex::new(None),
            stopping: AtomicBool::new(false),
            consuming: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            finishing: Arc::new(AtomicUsize::new(0)),
            succeeded: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            started: chrono::Utc::now(),
        }
    }

    /// models.conf: `key=Name` lines, e.g. `sd3=Stable Diffusion 3`. Read on every use,
    /// so `scctl add/remove` takes effect without restarting the router.
    pub fn models(&self) -> Vec<(String, String)> {
        std::fs::read_to_string(&self.cfg.models_conf)
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
            .collect()
    }

    pub fn finishing(&self) -> FinishGuard {
        self.finishing.fetch_add(1, Ordering::SeqCst);
        FinishGuard(self.finishing.clone())
    }

    pub fn idle(&self) -> bool {
        self.current.lock().unwrap().is_none() && self.finishing.load(Ordering::SeqCst) == 0
    }

    pub fn record(&self, ok: bool) {
        if ok { &self.succeeded } else { &self.failed }.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_step(&self, step: &str) {
        if let Some(c) = self.current.lock().unwrap().as_mut() {
            c.step = step.to_string();
        }
    }

    pub fn status(&self) -> Value {
        let models = self.models();
        let instances: Vec<Value> = self
            .registry
            .all()
            .into_iter()
            .map(|i| {
                let active = self.registry.active(&i.key).is_some_and(|a| a.path == i.path);
                json!({"key": i.key, "slot": i.slot, "name": i.name, "pid": i.pid, "version": i.version,
                       "started_at": i.started_at, "gpu_bytes": i.gpu_bytes, "active": active})
            })
            .collect();
        let pending: Vec<Value> = self
            .pending
            .lock()
            .unwrap()
            .iter()
            .map(|j| json!({"id": j.id, "job": j.summary(), "waiting_s": j.received.elapsed().as_secs()}))
            .collect();
        let current = self.current.lock().unwrap().as_ref().map(|c| {
            json!({"id": c.id, "job": c.summary, "step": c.step, "running_s": c.started.elapsed().as_secs()})
        });
        json!({
            "worker_name": self.cfg.worker_name,
            "slot": self.cfg.slot,
            "version": crate::VERSION,
            "pid": std::process::id(),
            "started_at": crate::jobs::timestamp(self.started),
            "consuming": self.consuming.load(Ordering::SeqCst),
            "stopping": self.stopping.load(Ordering::SeqCst),
            "current": current,
            "pending": pending,
            "delivering": self.finishing.load(Ordering::SeqCst),
            "succeeded": self.succeeded.load(Ordering::Relaxed),
            "failed": self.failed.load(Ordering::Relaxed),
            "models": models.iter().map(|(k, n)| json!({"key": k, "name": n})).collect::<Vec<_>>(),
            "instances": instances,
        })
    }
}
