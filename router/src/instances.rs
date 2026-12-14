//! Model processes: the unix-socket protocol and the registry of running instances.
//!
//! Each model process serves `<run dir>/<key>-<slot>.sock`. The socket only appears once
//! the model is loaded and warmed up, and disappears as soon as the process starts
//! stopping, so the run dir is the source of truth. The registry rescans it every
//! second and says hello to every new socket. When several instances of a model are up
//! (a swap in progress), the newest one gets the work.

use std::collections::HashMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::Notify;

/// Wire format: u32 big-endian header length, the header as JSON, then the blobs whose
/// lengths are listed in header["blobs"].
pub async fn send(stream: &mut UnixStream, header: &Value, blobs: &[Vec<u8>]) -> Result<()> {
    let mut header = header.clone();
    header["blobs"] = json!(blobs.iter().map(|b| b.len()).collect::<Vec<_>>());
    let data = serde_json::to_vec(&header)?;
    stream.write_all(&(data.len() as u32).to_be_bytes()).await?;
    stream.write_all(&data).await?;
    for b in blobs {
        stream.write_all(b).await?;
    }
    stream.flush().await?;
    Ok(())
}

pub async fn recv(stream: &mut UnixStream) -> Result<(Value, Vec<Vec<u8>>)> {
    let mut len = [0u8; 4];
    stream.read_exact(&mut len).await?;
    let mut data = vec![0u8; u32::from_be_bytes(len) as usize];
    stream.read_exact(&mut data).await?;
    let header: Value = serde_json::from_slice(&data)?;
    let mut blobs = Vec::new();
    if let Some(sizes) = header["blobs"].as_array() {
        for size in sizes {
            let mut blob = vec![0u8; size.as_u64().context("bad blob size")? as usize];
            stream.read_exact(&mut blob).await?;
            blobs.push(blob);
        }
    }
    Ok((header, blobs))
}

#[derive(Clone, Debug, Serialize)]
pub struct Instance {
    pub path: PathBuf,
    pub key: String,
    pub slot: String,
    pub name: String,
    pub pid: u64,
    pub started_at: f64,
    pub version: String,
    /// GPU memory the process holds (unified memory: this is system RAM).
    pub gpu_bytes: u64,
    /// The socket file's inode: a restarted process re-creates the socket under the
    /// same name, and this is how a rescan tells it apart from the old one.
    #[serde(skip)]
    ino: u64,
}

pub struct Registry {
    run_dir: PathBuf,
    instances: Mutex<HashMap<PathBuf, Instance>>,
    /// Woken whenever the set of instances changes.
    pub changed: Notify,
}

impl Registry {
    pub fn new(run_dir: PathBuf) -> Self {
        Self { run_dir, instances: Mutex::new(HashMap::new()), changed: Notify::new() }
    }

    pub fn all(&self) -> Vec<Instance> {
        let mut v: Vec<_> = self.instances.lock().unwrap().values().cloned().collect();
        v.sort_by(|a, b| (&a.key, &a.slot).cmp(&(&b.key, &b.slot)));
        v
    }

    /// The instance that should get work for this model: the newest one.
    pub fn active(&self, key: &str) -> Option<Instance> {
        self.instances
            .lock()
            .unwrap()
            .values()
            .filter(|i| i.key == key)
            .max_by(|a, b| a.started_at.total_cmp(&b.started_at))
            .cloned()
    }

    /// Forget an instance that refused work or whose connection broke. If its socket
    /// is still there (and it's alive), the next scan picks it up again.
    pub fn forget(&self, path: &Path) {
        if self.instances.lock().unwrap().remove(path).is_some() {
            self.changed.notify_waiters();
        }
    }

    pub async fn scan(&self) {
        let mut found: HashMap<PathBuf, u64> = HashMap::new();
        if let Ok(mut dir) = tokio::fs::read_dir(&self.run_dir).await {
            while let Ok(Some(entry)) = dir.next_entry().await {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "sock")
                    && let Ok(meta) = entry.metadata().await
                {
                    found.insert(path, meta.ino());
                }
            }
        }

        let mut changed = false;
        {
            let mut map = self.instances.lock().unwrap();
            let before = map.len();
            map.retain(|path, inst| found.get(path) == Some(&inst.ino));
            changed |= map.len() != before;
        }
        let new: Vec<(PathBuf, u64)> = {
            let map = self.instances.lock().unwrap();
            found.into_iter().filter(|(p, _)| !map.contains_key(p)).collect()
        };
        for (path, ino) in new {
            match tokio::time::timeout(Duration::from_secs(3), hello(&path)).await {
                Ok(Ok(h)) if !h["stopping"].as_bool().unwrap_or(false) => {
                    let inst = Instance {
                        key: h["key"].as_str().unwrap_or_default().to_string(),
                        slot: h["slot"].as_str().unwrap_or_default().to_string(),
                        name: h["name"].as_str().unwrap_or_default().to_string(),
                        pid: h["pid"].as_u64().unwrap_or(0),
                        started_at: h["started_at"].as_f64().unwrap_or(0.0),
                        version: h["version"].as_str().unwrap_or_default().to_string(),
                        gpu_bytes: h["gpu_bytes"].as_u64().unwrap_or(0),
                        path: path.clone(),
                        ino,
                    };
                    tracing::info!(
                        "🟢 Model process up: {} ({}-{}, pid {}, version {})",
                        inst.name, inst.key, inst.slot, inst.pid, inst.version
                    );
                    self.instances.lock().unwrap().insert(path, inst);
                    changed = true;
                }
                // A stale socket (process killed) refuses connections; it is replaced
                // when the model's service starts again.
                _ => {}
            }
        }
        if changed {
            self.changed.notify_waiters();
        }
    }
}

async fn hello(path: &Path) -> Result<Value> {
    let mut stream = UnixStream::connect(path).await?;
    send(&mut stream, &json!({"op": "hello"}), &[]).await?;
    let (h, _) = recv(&mut stream).await?;
    if h["ok"].as_bool() != Some(true) {
        bail!("hello refused: {h}");
    }
    Ok(h)
}

pub enum CallError {
    /// The process could not be reached (stale socket); nothing was sent.
    Unreachable(anyhow::Error),
    /// The connection broke after the request was sent (the process died mid-job).
    Broken(anyhow::Error),
}

pub async fn call(inst: &Instance, header: &Value, blobs: &[Vec<u8>]) -> Result<(Value, Vec<Vec<u8>>), CallError> {
    let mut stream = UnixStream::connect(&inst.path).await.map_err(|e| CallError::Unreachable(e.into()))?;
    send(&mut stream, header, blobs).await.map_err(CallError::Broken)?;
    recv(&mut stream).await.map_err(CallError::Broken)
}
