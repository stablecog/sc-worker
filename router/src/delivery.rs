//! Webhooks and S3 uploads, with the same retry rules as the old Python worker.

use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use serde_json::Value;

pub struct Delivery {
    client: reqwest::Client,
    signature: String,
}

impl Delivery {
    pub fn new(signature: String) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .pool_idle_timeout(Duration::from_secs(60))
            .build()
            .expect("http client");
        Self { client, signature }
    }

    /// POST the job response with the `signature` header. Retried while the status is
    /// not 200/400/401, up to 3 times, sleeping 0.15s * attempt (as before). Connection
    /// errors are retried the same way. Returns the last status code.
    pub async fn webhook(&self, url: &str, body: &Value) -> Result<u16> {
        let mut retries = 0u32;
        loop {
            let res = self
                .client
                .post(url)
                .timeout(Duration::from_secs(30))
                .header("signature", &self.signature)
                .json(body)
                .send()
                .await;
            let result = res.map(|r| r.status().as_u16()).map_err(|e| anyhow!(e.without_url()));
            match &result {
                Ok(code) if [200, 400, 401].contains(code) => return result,
                _ if retries >= 3 => return result,
                Ok(code) => tracing::warn!("Webhook returned {code}, retrying"),
                Err(e) => tracing::warn!("Webhook failed ({e}), retrying"),
            }
            tokio::time::sleep(Duration::from_secs_f64(0.15 * retries as f64)).await;
            retries += 1;
        }
    }

    /// PUT the image to the signed URL. Like the old urllib3 Retry: up to 3 retries on
    /// any status >= 400 except 430 and on connection errors, backoff 0s, 1s, 2s.
    /// Returns the s3:// URL the API expects.
    pub async fn upload(&self, signed_url: &str, bytes: Vec<u8>, content_type: &str) -> Result<String> {
        let parsed = url::Url::parse(signed_url)?;
        let s3_url = format!("s3://{}", parsed.path().trim_start_matches('/'));
        let start = Instant::now();
        let mut retries = 0u32;
        loop {
            let res = self
                .client
                .put(signed_url)
                .timeout(Duration::from_secs(120))
                .header("Content-Type", content_type)
                .body(bytes.clone())
                .send()
                .await;
            let err = match res {
                Ok(r) if r.status().as_u16() < 400 => {
                    tracing::info!("📨 Uploaded image to S3 | {}ms", start.elapsed().as_millis());
                    return Ok(s3_url);
                }
                Ok(r) if r.status().as_u16() == 430 => {
                    return Err(anyhow!("Upload failed: HTTP {} for url {}", r.status(), redact(signed_url)));
                }
                Ok(r) => anyhow!("Upload failed: HTTP {} for url {}", r.status(), redact(signed_url)),
                Err(e) => anyhow!("Upload failed: {} for url {}", e.without_url(), redact(signed_url)),
            };
            if retries >= 3 {
                return Err(err);
            }
            retries += 1;
            tracing::warn!("{err}, retry {retries}/3");
            if retries > 1 {
                tokio::time::sleep(Duration::from_secs(1 << (retries - 2))).await;
            }
        }
    }
}

/// Signed URLs carry credentials in the query string; keep them out of errors and logs.
fn redact(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}
