//! Thread-safe background job manager for streaming downloads, GGUF → SNN `.infb`
//! conversions, and unified Download → Convert → Load pipelines with a sequential
//! FIFO transfer queue, monotonic SSE event streams, and instant socket-abort cancellation.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use inferent_core::ConversionReport;
use serde::{Deserialize, Serialize};

/// Maximum retained per-job SSE events in the ring buffer before oldest entries are evicted.
/// Consumers that fall behind `base_seq` automatically receive a catch-up snapshot event.
const MAX_JOB_EVENTS: usize = 512;

/// Category of background Studio job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Model download from catalog, HF repo, or direct HTTPS URL.
    Download,
    /// GGUF → 1.58-bit SNN `.infb` conversion.
    Convert,
    /// Unified one-click Download → Verify → Convert (→ optional Load) pipeline.
    DownloadAndConvert,
}

/// Lifecycle state of a background job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    /// Accepted and waiting in the sequential FIFO queue.
    Queued,
    /// Actively executing.
    Running,
    /// Finished cleanly.
    Completed,
    /// Aborted due to an error.
    Failed,
    /// Cancelled via `POST /api/jobs/{id}/cancel`.
    Cancelled,
}

impl JobStatus {
    /// Returns `true` when the job has reached a terminal state.
    #[inline]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

/// Single verifiable stage inside a download/convert/install lifecycle pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallStageStep {
    /// Stable stage identifier (`download`, `verify`, `convert`, `install`).
    pub key: String,
    /// Human-readable sentence-case stage name.
    pub label: String,
    /// Stage state (`pending`, `active`, `done`, `skipped`, `failed`).
    pub status: String,
    /// Optional measured detail (bytes, SHA-256 prefix, tensor count, error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Last update Unix timestamp (seconds).
    pub updated_at: u64,
}

/// Serializable state snapshot of a background job returned by REST and SSE endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSnapshot {
    /// Unique job identifier.
    pub id: String,
    /// Job category.
    pub kind: JobKind,
    /// Lifecycle status.
    pub status: JobStatus,
    /// 1-based FIFO queue position when `status == JobStatus::Queued`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<usize>,
    /// Human-readable current stage label (`"queued"`, `"downloading"`, `"verifying"`, `"converting"`, `"completed"`, etc.).
    pub stage: String,
    /// Progress fraction in `[0.0, 1.0]`.
    pub progress: f32,
    /// Progress message for UI display.
    pub message: String,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at: u64,
    /// Completion/failure timestamp (Unix seconds) when terminal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
    /// Downloaded or written byte counter if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_done: Option<u64>,
    /// Total expected bytes if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    /// Transfer speed in bytes/sec during download (EWMA-smoothed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed_bps: Option<f64>,
    /// Estimated remaining seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_seconds: Option<f64>,
    /// Whether this transfer resumed via HTTP 206 Partial Content.
    #[serde(default)]
    pub resumed: bool,
    /// Byte offset resumed from when HTTP 206 resume succeeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumed_from_bytes: Option<u64>,
    /// HTTP status code received from origin (`200` or `206`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    /// Current tensor index during conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_index: Option<usize>,
    /// Total tensors during conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tensors: Option<usize>,
    /// Resulting local model ID (e.g., `model.gguf` or `model.infb`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_model_id: Option<String>,
    /// Source GGUF filename if a download preceded conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_model_id: Option<String>,
    /// Integrity label (`verified_sha256`, `unverified_no_upstream_hash`, `checksum_mismatch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrity_status: Option<String>,
    /// Expected upstream SHA-256 hex digest when pinned by catalog or HF LFS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// Computed SHA-256 hex digest verified over local disk bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// True strictly when `expected_sha256` matched `sha256` byte-for-byte.
    #[serde(default)]
    pub sha256_verified: bool,
    /// High-level certification state (`pending`, `downloading`, `verifying`, `certified_sha256`, `unverified_no_upstream_hash`, `checksum_mismatch`, `converting`, `installed`, `cancelled`, `failed`).
    #[serde(default)]
    pub certification_state: String,
    /// Ordered install pipeline stage checklist.
    #[serde(default)]
    pub stages: Vec<InstallStageStep>,
    /// Preserved source HTTPS URL for retrying failed/cancelled downloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// Preserved catalog ID for retrying catalog downloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_id: Option<String>,
    /// Whether this job chains GGUF → 1.58-bit SNN conversion.
    #[serde(default)]
    pub auto_convert: bool,
    /// Whether this job auto-loads the converted `.infb` model.
    #[serde(default)]
    pub auto_load: bool,
    /// Full conversion quality report upon successful `.infb` conversion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversion_report: Option<ConversionReport>,
    /// Error description when `status == JobStatus::Failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl JobSnapshot {
    /// Updates a named pipeline stage in-place if present.
    pub fn set_stage(&mut self, key: &str, status: &str, detail: Option<String>) {
        let now = unix_now_s();
        if let Some(step) = self.stages.iter_mut().find(|s| s.key == key) {
            step.status = status.to_owned();
            if detail.is_some() {
                step.detail = detail;
            }
            step.updated_at = now;
        }
    }

    /// Canonical SSE event name corresponding to this snapshot's status.
    fn canonical_event_name(&self) -> &'static str {
        match self.status {
            JobStatus::Completed => "completed",
            JobStatus::Failed => "failed",
            JobStatus::Cancelled => "cancelled",
            JobStatus::Queued | JobStatus::Running => "progress",
        }
    }
}

/// Single SSE event logged for a job with a monotonically increasing sequence number.
#[derive(Debug, Clone)]
pub struct JobEvent {
    /// Monotonic per-job sequence number (`0, 1, 2, ...`).
    pub seq: u64,
    /// SSE event name (`"progress"`, `"completed"`, `"failed"`, `"cancelled"`).
    pub event_name: String,
    /// Pre-serialized JSON payload string.
    pub data_json: String,
}

type AbortHook = Box<dyn FnOnce() + Send + 'static>;
type QueuedWorkFn = Box<dyn FnOnce() + Send + 'static>;

struct JobRecord {
    snapshot: JobSnapshot,
    cancel: Arc<AtomicBool>,
    abort_hook: Option<AbortHook>,
    base_seq: u64,
    next_seq: u64,
    events: VecDeque<JobEvent>,
}

impl fmt::Debug for JobRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JobRecord")
            .field("snapshot", &self.snapshot)
            .field("base_seq", &self.base_seq)
            .field("next_seq", &self.next_seq)
            .field("events_len", &self.events.len())
            .field("has_abort_hook", &self.abort_hook.is_some())
            .finish()
    }
}

impl JobRecord {
    fn push_event(&mut self, event_name: &str) {
        let data_json = serde_json::to_string(&self.snapshot).unwrap_or_else(|_| "{}".into());
        let seq = self.next_seq;
        self.next_seq += 1;
        self.events.push_back(JobEvent {
            seq,
            event_name: event_name.to_owned(),
            data_json,
        });
        while self.events.len() > MAX_JOB_EVENTS {
            self.events.pop_front();
            self.base_seq += 1;
        }
    }
}

struct JobsInner {
    records: BTreeMap<String, JobRecord>,
    global_seq: u64,
}

struct QueueItem {
    job_id: String,
    cancel: Arc<AtomicBool>,
    task: QueuedWorkFn,
}

struct QueueState {
    pending: VecDeque<QueueItem>,
    worker_running: bool,
}

/// Concurrent manager coordinating all background download/conversion jobs,
/// a sequential FIFO execution queue, monotonic SSE listeners, and instant cancellation.
pub struct JobManager {
    counter: AtomicU64,
    inner: Mutex<JobsInner>,
    notify: Condvar,
    queue: Mutex<QueueState>,
    queue_notify: Condvar,
}

impl fmt::Debug for JobManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JobManager")
            .field("counter", &self.counter.load(Ordering::Relaxed))
            .finish()
    }
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn default_stages_for_kind(kind: JobKind, now: u64) -> Vec<InstallStageStep> {
    let step = |key: &str, label: &str, status: &str| InstallStageStep {
        key: key.to_owned(),
        label: label.to_owned(),
        status: status.to_owned(),
        detail: None,
        updated_at: now,
    };
    match kind {
        JobKind::Download => vec![
            step("download", "Download GGUF", "pending"),
            step("verify", "Verify SHA-256", "pending"),
            step("install", "Store locally", "pending"),
        ],
        JobKind::Convert => vec![
            step("convert", "Quantize 1.58-bit SNN", "pending"),
            step("install", "Verify 64B .infb", "pending"),
        ],
        JobKind::DownloadAndConvert => vec![
            step("download", "Download GGUF", "pending"),
            step("verify", "Verify SHA-256", "pending"),
            step("convert", "Quantize 1.58-bit SNN", "pending"),
            step("install", "Install & load", "pending"),
        ],
    }
}

impl Default for JobManager {
    fn default() -> Self {
        Self::new()
    }
}

impl JobManager {
    /// Creates an empty [`JobManager`].
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(1),
            inner: Mutex::new(JobsInner {
                records: BTreeMap::new(),
                global_seq: 1,
            }),
            notify: Condvar::new(),
            queue: Mutex::new(QueueState {
                pending: VecDeque::new(),
                worker_running: false,
            }),
            queue_notify: Condvar::new(),
        }
    }

    /// Registers a new job in `JobStatus::Queued` state and returns `(job_id, cancel_flag)`.
    pub fn create_job(&self, kind: JobKind, stage: &str, message: &str) -> (String, Arc<AtomicBool>) {
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        let now = unix_now_s();
        let id = format!("job-{now:x}-{seq}");
        let cancel = Arc::new(AtomicBool::new(false));
        let snapshot = JobSnapshot {
            id: id.clone(),
            kind,
            status: JobStatus::Queued,
            queue_position: None,
            stage: stage.to_owned(),
            progress: 0.0,
            message: message.to_owned(),
            created_at: now,
            updated_at: now,
            finished_at: None,
            bytes_done: None,
            bytes_total: None,
            speed_bps: None,
            eta_seconds: None,
            resumed: false,
            resumed_from_bytes: None,
            http_status: None,
            tensor_index: None,
            total_tensors: None,
            result_model_id: None,
            source_model_id: None,
            integrity_status: None,
            expected_sha256: None,
            sha256: None,
            sha256_verified: false,
            certification_state: "pending".into(),
            stages: default_stages_for_kind(kind, now),
            source_url: None,
            catalog_id: None,
            auto_convert: matches!(kind, JobKind::DownloadAndConvert),
            auto_load: false,
            conversion_report: None,
            error: None,
        };
        let mut rec = JobRecord {
            snapshot,
            cancel: Arc::clone(&cancel),
            abort_hook: None,
            base_seq: 0,
            next_seq: 0,
            events: VecDeque::with_capacity(16),
        };
        rec.push_event("progress");
        if let Ok(mut inner) = self.inner.lock() {
            inner.records.insert(id.clone(), rec);
            inner.global_seq += 1;
            self.notify.notify_all();
        }
        (id, cancel)
    }

    /// Enqueues a work closure for `job_id` onto the sequential FIFO worker thread.
    ///
    /// Guarantees at most one download/conversion job runs at a time, prevents `.part`
    /// and `.infb.tmp` file collisions, and maintains live 1-based `queue_position` metadata.
    pub fn enqueue_task(
        self: &Arc<Self>,
        job_id: String,
        cancel: Arc<AtomicBool>,
        task: impl FnOnce() + Send + 'static,
    ) {
        let should_spawn = {
            let Ok(mut q) = self.queue.lock() else {
                return;
            };
            q.pending.push_back(QueueItem {
                job_id,
                cancel,
                task: Box::new(task),
            });
            let spawn = !q.worker_running;
            if spawn {
                q.worker_running = true;
            }
            self.queue_notify.notify_one();
            spawn
        };

        self.refresh_queue_positions();

        if should_spawn {
            let mgr = Arc::clone(self);
            let _ = thread::Builder::new()
                .name("inferent-job-queue".into())
                .spawn(move || mgr.run_queue_worker());
        }
    }

    fn run_queue_worker(self: Arc<Self>) {
        loop {
            let next_item = {
                let Ok(mut q) = self.queue.lock() else {
                    return;
                };
                if let Some(item) = q.pending.pop_front() {
                    Some(item)
                } else {
                    // Stay alive briefly for bursts, then park cleanly when idle.
                    let (guard, _) = match self
                        .queue_notify
                        .wait_timeout(q, Duration::from_secs(30))
                    {
                        Ok(res) => res,
                        Err(_) => return,
                    };
                    q = guard;
                    if let Some(item) = q.pending.pop_front() {
                        Some(item)
                    } else {
                        q.worker_running = false;
                        return;
                    }
                }
            };

            self.refresh_queue_positions();

            if let Some(item) = next_item {
                if item.cancel.load(Ordering::SeqCst) {
                    self.finalize_cancelled_if_not_terminal(&item.job_id);
                    continue;
                }
                // Clear queue_position as this job transitions to Running.
                self.update_job(&item.job_id, "progress", |s| {
                    if !s.status.is_terminal() {
                        s.status = JobStatus::Running;
                        s.queue_position = None;
                    }
                });
                (item.task)();
                self.clear_abort_hook(&item.job_id);
                self.refresh_queue_positions();
            }
        }
    }

    fn refresh_queue_positions(&self) {
        let queued_ids: Vec<String> = {
            let Ok(q) = self.queue.lock() else {
                return;
            };
            q.pending.iter().map(|i| i.job_id.clone()).collect()
        };

        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let mut changed = false;
        let now = unix_now_s();
        for (idx, jid) in queued_ids.iter().enumerate() {
            let pos = Some(idx + 1);
            if let Some(rec) = inner.records.get_mut(jid) {
                if rec.snapshot.status == JobStatus::Queued && rec.snapshot.queue_position != pos {
                    rec.snapshot.queue_position = pos;
                    rec.snapshot.stage = "queued".into();
                    rec.snapshot.updated_at = now;
                    rec.push_event("progress");
                    changed = true;
                }
            }
        }
        if changed {
            inner.global_seq += 1;
            self.notify.notify_all();
        }
    }

    fn finalize_cancelled_if_not_terminal(&self, id: &str) {
        self.update_job(id, "cancelled", |s| {
            if !s.status.is_terminal() {
                s.status = JobStatus::Cancelled;
                s.queue_position = None;
                s.stage = "cancelled".into();
                s.certification_state = "cancelled".into();
                s.message = "Cancelled by user".into();
                s.error = Some("Cancelled by user".into());
            }
        });
    }

    /// Registers an abort callback (e.g., `ureq::Agent::shutdown()`) that will be invoked
    /// immediately if `cancel_job(id)` is called while the job is blocked on network I/O.
    pub fn register_abort_hook(&self, id: &str, hook: impl FnOnce() + Send + 'static) {
        let immediate_abort = {
            let Ok(mut inner) = self.inner.lock() else {
                return;
            };
            let Some(rec) = inner.records.get_mut(id) else {
                return;
            };
            if rec.cancel.load(Ordering::SeqCst) {
                Some(Box::new(hook) as AbortHook)
            } else {
                rec.abort_hook = Some(Box::new(hook));
                None
            }
        };
        if let Some(cb) = immediate_abort {
            cb();
        }
    }

    /// Removes any registered abort hook after a job finishes its network phase.
    pub fn clear_abort_hook(&self, id: &str) {
        if let Ok(mut inner) = self.inner.lock() {
            if let Some(rec) = inner.records.get_mut(id) {
                rec.abort_hook = None;
            }
        }
    }

    /// Mutates a job snapshot and pushes a monotonic SSE event to all waiting subscribers.
    pub fn update_job(&self, id: &str, event_name: &str, mutate: impl FnOnce(&mut JobSnapshot)) {
        if let Ok(mut inner) = self.inner.lock() {
            if let Some(rec) = inner.records.get_mut(id) {
                mutate(&mut rec.snapshot);
                let now = unix_now_s();
                rec.snapshot.updated_at = now;
                if rec.snapshot.status.is_terminal() {
                    rec.snapshot.queue_position = None;
                    if rec.snapshot.finished_at.is_none() {
                        rec.snapshot.finished_at = Some(now);
                    }
                    rec.abort_hook = None;
                }
                rec.push_event(event_name);
                inner.global_seq += 1;
                self.notify.notify_all();
            }
        }
    }

    /// Signals atomic cancellation for job `id`, returning its updated snapshot if found.
    ///
    /// - If the job is still `Queued`, it is immediately removed from the pending queue and
    ///   transitioned to terminal `Cancelled` (`0 ms`).
    /// - If the job is `Running`, sets the atomic cancel flag and invokes any registered
    ///   `abort_hook` (e.g. `ureq::Agent::shutdown()`) outside the lock to interrupt blocked
    ///   socket I/O immediately so the worker cleans up `.part`/`.tmp` and emits `cancelled`.
    pub fn cancel_job(&self, id: &str) -> Option<JobSnapshot> {
        // First check if the job is still waiting in the pending FIFO queue.
        let removed_from_queue = if let Ok(mut q) = self.queue.lock() {
            if let Some(pos) = q.pending.iter().position(|item| item.job_id == id) {
                if let Some(item) = q.pending.remove(pos) {
                    item.cancel.store(true, Ordering::SeqCst);
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        let (snapshot, hook_to_invoke) = {
            let mut inner = self.inner.lock().ok()?;
            let (snapshot, hook, changed) = {
                let rec = inner.records.get_mut(id)?;
                rec.cancel.store(true, Ordering::SeqCst);
                let mut hook = None;
                let mut changed = false;
                if !rec.snapshot.status.is_terminal() {
                    changed = true;
                    let now = unix_now_s();
                    if removed_from_queue || rec.snapshot.status == JobStatus::Queued {
                        rec.snapshot.status = JobStatus::Cancelled;
                        rec.snapshot.queue_position = None;
                        rec.snapshot.stage = "cancelled".into();
                        rec.snapshot.certification_state = "cancelled".into();
                        rec.snapshot.message = "Cancelled by user".into();
                        rec.snapshot.error = Some("Cancelled by user".into());
                        rec.snapshot.updated_at = now;
                        rec.snapshot.finished_at = Some(now);
                        rec.abort_hook = None;
                        rec.push_event("cancelled");
                    } else {
                        rec.snapshot.stage = "cancelling".into();
                        rec.snapshot.message = "Cancelling transfer...".into();
                        rec.snapshot.updated_at = now;
                        hook = rec.abort_hook.take();
                        rec.push_event("progress");
                    }
                }
                (rec.snapshot.clone(), hook, changed)
            };
            if changed {
                inner.global_seq += 1;
                self.notify.notify_all();
            }
            (snapshot, hook)
        };

        if let Some(cb) = hook_to_invoke {
            cb();
        }
        if removed_from_queue {
            self.refresh_queue_positions();
        }

        Some(snapshot)
    }

    /// Clears all completed, failed, and cancelled job records while retaining active/queued jobs.
    pub fn clear_terminal_jobs(&self) -> usize {
        let Ok(mut inner) = self.inner.lock() else {
            return 0;
        };
        let before = inner.records.len();
        inner.records.retain(|_, rec| !rec.snapshot.status.is_terminal());
        let cleared = before.saturating_sub(inner.records.len());
        if cleared > 0 {
            inner.global_seq += 1;
            self.notify.notify_all();
        }
        cleared
    }

    /// Returns an existing non-terminal (`Queued` or `Running`) job targeting `model_id`, if any.
    pub fn find_active_job_for_model(&self, model_id: &str) -> Option<JobSnapshot> {
        let inner = self.inner.lock().ok()?;
        inner
            .records
            .values()
            .find(|r| {
                !r.snapshot.status.is_terminal()
                    && (r.snapshot.source_model_id.as_deref() == Some(model_id)
                        || r.snapshot.result_model_id.as_deref() == Some(model_id))
            })
            .map(|r| r.snapshot.clone())
    }

    /// Returns a single job snapshot by `id`.
    pub fn get_job(&self, id: &str) -> Option<JobSnapshot> {
        self.inner
            .lock()
            .ok()?
            .records
            .get(id)
            .map(|r| r.snapshot.clone())
    }

    /// Returns all tracked job snapshots newest-first.
    pub fn list_jobs(&self) -> Vec<JobSnapshot> {
        let Ok(inner) = self.inner.lock() else {
            return Vec::new();
        };
        Self::sorted_snapshots(&inner.records)
    }

    /// Returns `(current_global_seq, snapshots)` atomically for multiplexed SSE initial sync.
    pub fn list_jobs_with_seq(&self) -> (u64, Vec<JobSnapshot>) {
        let Ok(inner) = self.inner.lock() else {
            return (0, Vec::new());
        };
        (inner.global_seq, Self::sorted_snapshots(&inner.records))
    }

    /// Blocks until any job in the manager updates past `since_seq` or `timeout` elapses.
    /// Returns `Some((new_seq, snapshots))` when an update occurred, or `None` on timeout.
    pub fn wait_for_global_update(
        &self,
        since_seq: u64,
        timeout: Duration,
    ) -> Option<(u64, Vec<JobSnapshot>)> {
        let mut guard = self.inner.lock().ok()?;
        if guard.global_seq > since_seq {
            return Some((guard.global_seq, Self::sorted_snapshots(&guard.records)));
        }
        let (next_guard, _) = self.notify.wait_timeout(guard, timeout).ok()?;
        guard = next_guard;
        if guard.global_seq > since_seq {
            Some((guard.global_seq, Self::sorted_snapshots(&guard.records)))
        } else {
            None
        }
    }

    fn sorted_snapshots(records: &BTreeMap<String, JobRecord>) -> Vec<JobSnapshot> {
        let mut list: Vec<JobSnapshot> = records.values().map(|r| r.snapshot.clone()).collect();
        list.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| b.id.cmp(&a.id)));
        list
    }

    /// Returns `true` if any active non-terminal job references `model_id`.
    pub fn is_model_busy(&self, model_id: &str) -> bool {
        let Ok(inner) = self.inner.lock() else {
            return false;
        };
        inner.records.values().any(|r| {
            !r.snapshot.status.is_terminal()
                && (r.snapshot.source_model_id.as_deref() == Some(model_id)
                    || r.snapshot.result_model_id.as_deref() == Some(model_id))
        })
    }

    /// Blocks until new events with `seq >= cursor` arrive for job `id` (or until `timeout`),
    /// returning `(new_events, next_cursor, is_terminal)`.
    ///
    /// Uses monotonic sequence numbers rather than raw `Vec` indices, so ring-buffer eviction
    /// after [`MAX_JOB_EVENTS`] never freezes the stream or drops terminal events.
    pub fn wait_for_events(
        &self,
        id: &str,
        cursor: u64,
        timeout: Duration,
    ) -> Option<(Vec<JobEvent>, u64, bool)> {
        let mut guard = self.inner.lock().ok()?;
        let rec = guard.records.get(id)?;
        if cursor < rec.next_seq || rec.snapshot.status.is_terminal() {
            return Some(Self::collect_events_since(rec, cursor));
        }
        let (next_guard, _) = self.notify.wait_timeout(guard, timeout).ok()?;
        guard = next_guard;
        let rec = guard.records.get(id)?;
        Some(Self::collect_events_since(rec, cursor))
    }

    fn collect_events_since(rec: &JobRecord, cursor: u64) -> (Vec<JobEvent>, u64, bool) {
        let terminal = rec.snapshot.status.is_terminal();
        if cursor >= rec.next_seq {
            return (Vec::new(), rec.next_seq, terminal);
        }
        if cursor < rec.base_seq {
            // Consumer fell behind the ring buffer: synthesize a single up-to-date snapshot
            // event so the client jumps cleanly to the latest state without missing completion.
            let data_json = serde_json::to_string(&rec.snapshot).unwrap_or_else(|_| "{}".into());
            let synthetic = JobEvent {
                seq: rec.next_seq.saturating_sub(1),
                event_name: rec.snapshot.canonical_event_name().to_owned(),
                data_json,
            };
            return (vec![synthetic], rec.next_seq, terminal);
        }
        let start_offset = (cursor - rec.base_seq) as usize;
        let events: Vec<JobEvent> = rec.events.iter().skip(start_offset).cloned().collect();
        (events, rec.next_seq, terminal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn monotonic_sse_cursor_never_freezes_past_ring_cap() {
        let mgr = JobManager::new();
        let (job_id, _cancel) = mgr.create_job(JobKind::Download, "downloading", "start");

        // Emit 700 progress updates (> MAX_JOB_EVENTS = 512) and a terminal completed event.
        for i in 0..700u64 {
            mgr.update_job(&job_id, "progress", |s| {
                s.status = JobStatus::Running;
                s.progress = (i as f32) / 700.0;
                s.bytes_done = Some(i * 1024);
            });
        }
        mgr.update_job(&job_id, "completed", |s| {
            s.status = JobStatus::Completed;
            s.stage = "completed".into();
            s.progress = 1.0;
        });

        // Simulate a consumer starting at cursor=0 (fell behind ring buffer) -> must get completed!
        let (evs, next_cur, terminal) = mgr
            .wait_for_events(&job_id, 0, Duration::from_millis(50))
            .expect("job exists");
        assert!(terminal);
        assert_eq!(next_cur, 702);
        assert_eq!(evs.last().unwrap().event_name, "completed");

        // Simulate a consumer that was at cursor=520 (inside ring buffer) -> must get all remaining events up to completed!
        let (evs2, next_cur2, terminal2) = mgr
            .wait_for_events(&job_id, 520, Duration::from_millis(50))
            .expect("job exists");
        assert!(terminal2);
        assert_eq!(next_cur2, 702);
        assert_eq!(evs2.last().unwrap().event_name, "completed");
    }

    #[test]
    fn fifo_queue_executes_sequentially_and_cancels_queued_instantly() {
        let mgr = Arc::new(JobManager::new());
        let gate = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let order = Arc::new(Mutex::new(Vec::<String>::new()));

        let (j1, c1) = mgr.create_job(JobKind::Download, "queued", "j1");
        let (j2, c2) = mgr.create_job(JobKind::Download, "queued", "j2");
        let (j3, c3) = mgr.create_job(JobKind::Download, "queued", "j3");

        {
            let gate_c = Arc::clone(&gate);
            let rel_c = Arc::clone(&release);
            let ord = Arc::clone(&order);
            let mgr_c = Arc::clone(&mgr);
            let id = j1.clone();
            mgr.enqueue_task(j1.clone(), c1, move || {
                ord.lock().unwrap().push("j1".into());
                gate_c.wait();
                rel_c.wait();
                mgr_c.update_job(&id, "completed", |s| {
                    s.status = JobStatus::Completed;
                    s.stage = "completed".into();
                });
            });
        }

        // Wait until j1 is running.
        gate.wait();

        // Enqueue j2 and j3 while j1 holds the worker.
        {
            let ord = Arc::clone(&order);
            let mgr_c = Arc::clone(&mgr);
            let id = j2.clone();
            mgr.enqueue_task(j2.clone(), c2, move || {
                ord.lock().unwrap().push("j2".into());
                mgr_c.update_job(&id, "completed", |s| {
                    s.status = JobStatus::Completed;
                });
            });
        }
        {
            let ord = Arc::clone(&order);
            let mgr_c = Arc::clone(&mgr);
            let id = j3.clone();
            mgr.enqueue_task(j3.clone(), c3, move || {
                ord.lock().unwrap().push("j3".into());
                mgr_c.update_job(&id, "completed", |s| {
                    s.status = JobStatus::Completed;
                    s.stage = "completed".into();
                });
            });
        }

        assert_eq!(mgr.get_job(&j2).unwrap().queue_position, Some(1));
        assert_eq!(mgr.get_job(&j3).unwrap().queue_position, Some(2));

        // Cancel j2 while queued -> transitions to Cancelled immediately and j3 moves to #1!
        let cancelled = mgr.cancel_job(&j2).unwrap();
        assert_eq!(cancelled.status, JobStatus::Cancelled);
        assert_eq!(mgr.get_job(&j3).unwrap().queue_position, Some(1));

        // Release j1 -> j3 executes next, j2 never runs.
        release.wait();
        for _ in 0..50 {
            if mgr.get_job(&j3).unwrap().status == JobStatus::Completed {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(mgr.get_job(&j3).unwrap().status, JobStatus::Completed);
        assert_eq!(*order.lock().unwrap(), vec!["j1".to_owned(), "j3".to_owned()]);
    }
}
