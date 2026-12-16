//! sc-router: takes image jobs from RabbitMQ and runs them on the model processes.
//!
//!     sc-router <slot>      (slot a or b; two routers can overlap during an update)
//!
//! - Consumes RABBITMQ_QUEUE_NAME with a small prefetch, so the next jobs are already
//!   here when the GPU frees up, and runs them one at a time, highest priority first.
//! - Finds model processes through their sockets in SC_RUN_DIR (see instances.rs) and
//!   holds a job while its model has no running instance (swap, restart, crash), up to
//!   SC_HOLD_SECONDS.
//! - Uploads and webhooks run in the background while the GPU works on the next job.
//! - On SIGTERM: stops consuming, puts the jobs it hasn't started back on the queue,
//!   finishes the running one, then exits.
//! - GET /status on SC_STATUS_ADDR (127.0.0.1:13339 for slot a, :13340 for b).

mod delivery;
mod instances;
mod jobs;
mod loki;
mod state;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Context, Result};
use futures_util::StreamExt;
use lapin::options::{BasicCancelOptions, BasicConsumeOptions, BasicNackOptions, BasicQosOptions};
use lapin::types::FieldTable;
use lapin::{Connection, ConnectionProperties};
use tokio::sync::watch;
use tracing_subscriber::prelude::*;

use crate::jobs::Job;
use crate::state::{Config, Current, State};

pub const VERSION: &str = match option_env!("SC_VERSION") {
    Some(v) => v,
    None => "dev",
};

/// Tell systemd (Type=notify) we're ready / stopping; a no-op outside systemd.
fn sd_notify(state: &str) {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixDatagram};
    let Some(path) = env("NOTIFY_SOCKET") else { return };
    let addr = match path.strip_prefix('@') {
        Some(name) => SocketAddr::from_abstract_name(name.as_bytes()),
        None => SocketAddr::from_pathname(&path),
    };
    if let (Ok(sock), Ok(addr)) = (UnixDatagram::unbound(), addr) {
        let _ = sock.send_to_addr(state.as_bytes(), &addr);
    }
}

fn env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

/// pika reads `amqp://host/` as the default vhost "/", lapin as the empty vhost,
/// which RabbitMQ rejects. Spell the default vhost out so the same URL works.
fn default_vhost(url: String) -> String {
    let rest = url.split_once("://").map_or(url.as_str(), |(_, r)| r);
    let Some(i) = rest.find('/') else { return url };
    let path = &rest[i..];
    if path == "/" || path.starts_with("/?") {
        let at = url.len() - path.len() + 1;
        format!("{}%2f{}", &url[..at], &url[at..])
    } else {
        url
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let slot = std::env::args().nth(1).unwrap_or_else(|| "a".into());
    let home = env("SC_HOME").unwrap_or_else(|| "/home/stablecog/sc-worker".into());
    let worker_name = env("WORKER_NAME").unwrap_or_else(|| "spark".into());
    let cfg = Config {
        amqp_url: default_vhost(env("RABBITMQ_AMQP_URL").context("RABBITMQ_AMQP_URL is not set")?),
        queue: env("RABBITMQ_QUEUE_NAME").context("RABBITMQ_QUEUE_NAME is not set")?,
        run_dir: env("SC_RUN_DIR").unwrap_or_else(|| format!("{home}/run")).into(),
        models_conf: env("SC_MODELS_CONF").unwrap_or_else(|| format!("{home}/models.conf")).into(),
        status_addr: env("SC_STATUS_ADDR")
            .unwrap_or_else(|| format!("127.0.0.1:{}", if slot == "b" { 13340 } else { 13339 })),
        prefetch: env("SC_PREFETCH").and_then(|v| v.parse().ok()).unwrap_or(4),
        hold: Duration::from_secs(env("SC_HOLD_SECONDS").and_then(|v| v.parse().ok()).unwrap_or(600)),
        worker_name: worker_name.clone(),
        slot: slot.clone(),
    };

    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "info,lapin=warn,amq_protocol=warn".into());
    let loki = env("LOKI_URL").map(|url| {
        loki::layer(
            url,
            env("LOKI_USERNAME").unwrap_or_default(),
            env("LOKI_PASSWORD").unwrap_or_default(),
            worker_name.clone(),
            format!("router-{slot}"),
        )
    });
    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_ansi(false).with_target(false))
        .with(loki)
        .init();

    let delivery = delivery::Delivery::new(env("WEBHOOK_SIGNATURE").unwrap_or_default());
    let state = Arc::new(State::new(cfg, delivery));
    tracing::info!(
        "🚀 sc-router {VERSION} (slot {slot}) for {} on {}, run dir {}",
        state.cfg.worker_name, state.cfg.queue, state.cfg.run_dir.display()
    );

    // model process discovery
    state.registry.scan().await;
    {
        let state = state.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                state.registry.scan().await;
            }
        });
    }

    // status endpoint
    {
        let state = state.clone();
        let listener = tokio::net::TcpListener::bind(&state.cfg.status_addr).await.context("status port")?;
        let app = axum::Router::new()
            .route("/status", axum::routing::get(|axum::extract::State(s): axum::extract::State<Arc<State>>| async move {
                axum::Json(s.status())
            }))
            .with_state(state);
        tokio::spawn(async move { axum::serve(listener, app).await });
    }

    tokio::spawn(scheduler(state.clone()));

    let (stop_tx, stop_rx) = watch::channel(false);
    let consumer = tokio::spawn(consume(state.clone(), stop_rx));

    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        _ = term.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    sd_notify("STOPPING=1");
    tracing::info!("🟡 Stopping router: no new jobs, finishing the running one");
    state.stopping.store(true, Ordering::SeqCst);
    let _ = stop_tx.send(true);
    state.wake.notify_waiters();
    consumer.await?;
    tracing::info!("🔴 Router stopped");
    tokio::time::sleep(Duration::from_millis(1500)).await; // let the last log lines reach Loki
    Ok(())
}

/// Keeps a RabbitMQ consumer running (reconnecting on failure) until told to stop.
async fn consume(state: Arc<State>, mut stop: watch::Receiver<bool>) {
    loop {
        match consume_once(&state, &mut stop).await {
            Ok(()) => return,
            Err(e) => {
                state.consuming.store(false, Ordering::SeqCst);
                let generation = state.generation.load(Ordering::SeqCst);
                // jobs not started yet are redelivered by RabbitMQ when the connection drops
                state.pending.lock().unwrap().retain(|j| j.generation != generation);
                tracing::error!("🔴 RabbitMQ: {e:#}; reconnecting in 5s");
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(5)) => {}
                    _ = stop.changed() => {}
                }
                if *stop.borrow() {
                    wait_idle(&state).await;
                    return;
                }
            }
        }
    }
}

async fn consume_once(state: &Arc<State>, stop: &mut watch::Receiver<bool>) -> Result<()> {
    let cfg = &state.cfg;
    let props = ConnectionProperties::default()
        .with_connection_name(format!("sc-router {} {}", cfg.worker_name, cfg.slot).into());
    let conn = Connection::connect(&cfg.amqp_url, props).await.context("connect")?;
    let channel = conn.create_channel().await.context("channel")?;
    channel.basic_qos(cfg.prefetch, BasicQosOptions { global: false }).await.context("qos")?;
    let generation = state.generation.fetch_add(1, Ordering::SeqCst) + 1;
    let tag = format!("sc-router-{}-{}-{}", cfg.worker_name, cfg.slot, std::process::id());
    let mut consumer = channel
        .basic_consume(cfg.queue.as_str().into(), tag.as_str().into(), BasicConsumeOptions::default(), FieldTable::default())
        .await
        .context("consume")?;
    state.consuming.store(true, Ordering::SeqCst);
    tracing::info!("🟢 Consuming {} (prefetch {})", cfg.queue, cfg.prefetch);
    sd_notify("READY=1");

    loop {
        tokio::select! {
            d = consumer.next() => match d {
                Some(Ok(d)) => receive(state, d, generation).await,
                Some(Err(e)) => return Err(e.into()),
                None => anyhow::bail!("consumer closed by the server"),
            },
            _ = stop.changed() => break,
        }
    }

    // graceful stop
    let _ = channel.basic_cancel(tag.as_str().into(), BasicCancelOptions::default()).await;
    state.consuming.store(false, Ordering::SeqCst);
    // deliveries that raced the cancel
    while let Ok(Some(Ok(d))) = tokio::time::timeout(Duration::from_millis(500), consumer.next()).await {
        receive(state, d, generation).await;
    }
    let requeue: Vec<Job> = state.pending.lock().unwrap().drain(..).collect();
    if !requeue.is_empty() {
        tracing::info!("Putting {} job(s) back on the queue", requeue.len());
    }
    for job in requeue {
        let _ = job.acker.nack(BasicNackOptions { requeue: true, multiple: false }).await;
    }
    wait_idle(state).await;
    let _ = channel.close(200, "bye".into()).await;
    let _ = conn.close(200, "bye".into()).await;
    Ok(())
}

async fn wait_idle(state: &State) {
    while !state.idle() {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn receive(state: &Arc<State>, d: lapin::message::Delivery, generation: u64) {
    let seq = state.seq.fetch_add(1, Ordering::SeqCst) + 1;
    let id = d.properties.message_id().as_ref().map(|s| s.to_string()).unwrap_or_else(|| format!("#{seq}"));
    match jobs::parse(&d.data) {
        Ok((msg, events)) => {
            let priority = d.properties.priority().unwrap_or(0);
            let job = Job::new(seq, id, priority, generation, d.acker, msg, events);
            tracing::info!("📥 Job {} received | {}", job.short_id(), job.summary());
            state.pending.lock().unwrap().push(job);
            state.wake.notify_waiters();
        }
        Err(e) => {
            // the old worker logged and acked these without a webhook
            tracing::error!("🔴 Dropping message {}: {e}", jobs::short_id(&id));
            let _ = d.acker.ack(Default::default()).await;
        }
    }
}

/// Runs one job at a time on the model processes.
async fn scheduler(state: Arc<State>) {
    loop {
        let wake = state.wake.notified();
        let changed = state.registry.changed.notified();
        tokio::pin!(wake, changed);
        wake.as_mut().enable();
        changed.as_mut().enable();
        if let Some(job) = pick(&state) {
            jobs::execute(&state, job).await;
            *state.current.lock().unwrap() = None;
            continue;
        }
        tokio::select! {
            _ = wake => {}
            _ = changed => {}
            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
        }
    }
}

/// The next job to run: highest priority first, then oldest, skipping jobs whose model
/// has no running instance (until they've waited SC_HOLD_SECONDS; then they run and fail).
fn pick(state: &State) -> Option<Job> {
    let models = state.models();
    let mut pending = state.pending.lock().unwrap();
    if state.stopping.load(Ordering::SeqCst) {
        return None;
    }
    pending.sort_by(|a, b| b.priority.cmp(&a.priority).then(a.seq.cmp(&b.seq)));
    let idx = pending.iter_mut().position(|job| {
        let key = match job.route(&models) {
            Err(_) => return true, // fails right away with the error
            Ok(route) => route[0].0.clone(),
        };
        let ready = state.registry.active(&key).is_some() || job.received.elapsed() >= state.cfg.hold;
        if !ready && !job.waiting_logged {
            job.waiting_logged = true;
            tracing::info!("⏸️ Job {} waits for model process \"{key}\" to be running", job.short_id());
        }
        ready
    })?;
    let job = pending.remove(idx);
    // set while still holding the lock, so shutdown never sees a gap between the two
    *state.current.lock().unwrap() = Some(Current {
        id: job.id.clone(),
        summary: job.summary(),
        step: String::new(),
        started: std::time::Instant::now(),
    });
    Some(job)
}

#[cfg(test)]
mod tests {
    use super::default_vhost;

    #[test]
    fn spells_out_the_default_vhost() {
        let v = |u: &str| default_vhost(u.to_string());
        assert_eq!(v("amqps://u:p@h:5671/"), "amqps://u:p@h:5671/%2f");
        assert_eq!(v("amqp://u:p@h/?heartbeat=30"), "amqp://u:p@h/%2f?heartbeat=30");
        assert_eq!(v("amqp://u:p@h"), "amqp://u:p@h");
        assert_eq!(v("amqp://u:p@h/%2f"), "amqp://u:p@h/%2f");
        assert_eq!(v("amqp://u:p@h/prod"), "amqp://u:p@h/prod");
    }
}
