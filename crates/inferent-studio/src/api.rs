//! Pure-Rust multi-threaded HTTP/1.1 + SSE + CORS server for Inferent Chromebook Studio.
//!
//! Zero external HTTP framework or C TLS dependencies — built directly on `std::net::TcpListener`,
//! embedding the complete zero-CDN ChatGPT-style PWA assets via `include_str!`.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use inferent_core::{
    ChatMessage, ConvertOptions, GenerationConfig, InferentError, LifConfig, LlmArchitecture,
    Result, SnnExecutionMode,
};
use inferent_llm::{
    convert_gguf_to_infb, generate_micro_llm_gguf, MicroLlmConfig, SnnLlmModel,
};
use inferent_memory::MappedWeights;
use inferent_snn::active_simd_backend;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::catalog::{curated_catalog, evaluate_ram_fit, find_catalog_entry};
use crate::doctor::collect_system_info;
use crate::downloader::{
    compute_file_sha256, download_file_with_resume_and_abort, env_allows_loopback, resolve_hf_repo,
    validate_download_url, DownloadOptions,
};
use crate::jobs::{JobKind, JobManager, JobStatus};
use crate::store::{
    default_data_dir, validate_safe_filename, ModelFormat, ModelSidecarMeta, ModelStore,
    StudioStore,
};

const ASSET_INDEX_HTML: &str = include_str!("../assets/index.html");
const ASSET_STYLES_CSS: &str = include_str!("../assets/styles.css");
const ASSET_APP_JS: &str = include_str!("../assets/app.js");
const ASSET_MANIFEST: &str = include_str!("../assets/manifest.webmanifest");
const ASSET_SW_JS: &str = include_str!("../assets/sw.js");
const ASSET_ICON_SVG: &str = include_str!("../assets/icon.svg");
const ASSET_MATERIAL_ICONS_WOFF2: &[u8] = include_bytes!("../assets/material-icons-round.woff2");

/// Maximum HTTP request body accepted by JSON routes (4 MiB).
const MAX_JSON_BODY: usize = 4 * 1024 * 1024;
/// Maximum raw `.gguf` import upload body accepted by `POST /api/models/import` (2 GiB).
const MAX_IMPORT_BODY: usize = 2 * 1024 * 1024 * 1024;

/// Configuration for launching [`StudioServer`].
#[derive(Debug, Clone)]
pub struct StudioConfig {
    /// Bind host (defaults to `127.0.0.1` for localhost-only Chromebook security).
    pub host: String,
    /// TCP port (defaults to `7860`; `0` lets OS assign an ephemeral port).
    pub port: u16,
    /// Directory containing `.gguf` and `.infb` model archives.
    pub models_dir: PathBuf,
    /// Directory containing persistent Studio data (conversations, settings).
    pub data_dir: PathBuf,
}

impl Default for StudioConfig {
    fn default() -> Self {
        let data_dir = default_data_dir();
        let models_dir = data_dir.join("models");
        Self {
            host: "127.0.0.1".into(),
            port: 7860,
            models_dir,
            data_dir,
        }
    }
}

#[derive(Debug)]
struct ActiveModel {
    id: String,
    model: Arc<SnnLlmModel>,
    max_context: usize,
    lif: LifConfig,
    snn_mode: SnnExecutionMode,
}

#[derive(Debug)]
struct AppState {
    model_store: ModelStore,
    studio_store: StudioStore,
    jobs: Arc<JobManager>,
    active: Mutex<Option<ActiveModel>>,
    chat_cancel: Mutex<Option<Arc<AtomicBool>>>,
    chat_lock: Mutex<()>,
}

impl AppState {
    fn active_model_id(&self) -> Option<String> {
        self.active.lock().ok()?.as_ref().map(|a| a.id.clone())
    }

    fn load_model(
        &self,
        model_id: &str,
        max_context: Option<usize>,
        lif: Option<LifConfig>,
        snn_mode: Option<SnnExecutionMode>,
    ) -> Result<Value> {
        self.load_model_with_opts(model_id, max_context, lif, snn_mode, false)
    }

    fn load_model_with_opts(
        &self,
        model_id: &str,
        max_context: Option<usize>,
        lif: Option<LifConfig>,
        snn_mode: Option<SnnExecutionMode>,
        auto_upgrade: bool,
    ) -> Result<Value> {
        let path = self.model_store.resolve_path(model_id)?;
        let mut model = Arc::new(SnnLlmModel::open(&path)?);

        let is_low_snr_1plane = |m: &SnnLlmModel| -> bool {
            m.arch().ternary_planes <= 1
                && !m.arch().synthetic_micro_model
                && m.arch().architecture != LlmArchitecture::BitNetB1_58
                && m.conversion_report()
                    .and_then(|c| c.mean_snr_db)
                    .is_some_and(|snr| snr < 12.0)
        };

        let matching_catalog_id =
            ModelStore::find_matching_catalog_id(model_id, model.conversion_report());

        let mut auto_upgraded = false;
        if is_low_snr_1plane(&model)
            && (auto_upgrade || matching_catalog_id.is_some() || model.arch().vocab_size >= 4096)
        {
            let candidate_from_report = model
                .conversion_report()
                .and_then(|c| c.source_file.rsplit(['/', '\\']).next())
                .and_then(|s| self.model_store.resolve_path(s).ok())
                .filter(|p| p.is_file());
            let candidate_from_stem = {
                let stem = model_id
                    .trim_end_matches(".infb")
                    .trim_end_matches(".INFB");
                self.model_store
                    .resolve_path(&format!("{stem}.gguf"))
                    .ok()
                    .filter(|p| p.is_file())
            };
            if let Some(src_gguf) = candidate_from_report.or(candidate_from_stem) {
                let meta = model.mapped_weights().metadata();
                let up_opts = ConvertOptions {
                    lif_beta: if meta.lif_beta > 0.0 && meta.lif_beta <= 1.0 {
                        meta.lif_beta
                    } else {
                        0.85
                    },
                    lif_threshold: if meta.lif_threshold > 0.0 {
                        meta.lif_threshold
                    } else {
                        0.5
                    },
                    ternary_planes: Some(5),
                    ..ConvertOptions::default()
                };
                // Drop existing mmap handle before replacing the `.infb` archive in-place.
                drop(model);
                let cancel = AtomicBool::new(false);
                if convert_gguf_to_infb(&src_gguf, &path, &up_opts, &cancel, |_| {}).is_ok() {
                    auto_upgraded = true;
                }
                model = Arc::new(SnnLlmModel::open(&path)?);
            }
        }

        let eff_ctx = max_context
            .unwrap_or_else(|| model.arch().context_length.min(2048))
            .clamp(32, model.arch().context_length.max(32));
        let eff_lif = lif.unwrap_or_else(|| {
            let meta = model.mapped_weights().metadata();
            LifConfig {
                beta: if meta.lif_beta > 0.0 && meta.lif_beta <= 1.0 {
                    meta.lif_beta
                } else {
                    LifConfig::default().beta
                },
                base_threshold: if meta.lif_threshold > 0.0 {
                    meta.lif_threshold
                } else {
                    LifConfig::default().base_threshold
                },
                ..LifConfig::default()
            }
        });
        let eff_mode = snn_mode.unwrap_or(SnnExecutionMode::Hybrid);

        let arch = model.arch().clone();
        let mmap_bytes = model.mmap_bytes();
        let kv_probe = model.new_session(eff_ctx, eff_lif, eff_mode)?;
        let kv_cache_bytes = kv_probe.kv_cache_bytes();
        let low_snr = is_low_snr_1plane(&model);
        let matching_catalog_id =
            ModelStore::find_matching_catalog_id(model_id, model.conversion_report());

        if let Ok(mut guard) = self.active.lock() {
            *guard = Some(ActiveModel {
                id: model_id.to_owned(),
                model: Arc::clone(&model),
                max_context: eff_ctx,
                lif: eff_lif,
                snn_mode: eff_mode,
            });
        }

        Ok(json!({
            "model_id": model_id,
            "loaded": true,
            "auto_upgraded": auto_upgraded,
            "low_snr_1plane": low_snr,
            "needs_upgrade": low_snr,
            "matching_catalog_id": matching_catalog_id,
            "arch": arch,
            "max_context": eff_ctx,
            "snn_mode": eff_mode,
            "lif": eff_lif,
            "lif_beta": eff_lif.beta,
            "lif_threshold": eff_lif.base_threshold,
            "telemetry": {
                "mmap_bytes": mmap_bytes,
                "kv_cache_bytes": kv_cache_bytes,
                "simd_backend": active_simd_backend().as_str(),
                "cache_aligned": model.mapped_weights().alignment_report().all_cache_aligned(),
                "lif_beta": eff_lif.beta,
                "lif_threshold": eff_lif.base_threshold,
            }
        }))
    }
}

/// Running Inferent Studio HTTP/SSE server bound to a TCP socket.
#[derive(Debug)]
pub struct StudioServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    state: Arc<AppState>,
    shutdown: Arc<AtomicBool>,
}

impl StudioServer {
    /// Binds the Studio server to `config.host:config.port` and initializes local storage.
    pub fn bind(config: StudioConfig) -> Result<Self> {
        let model_store = ModelStore::new(&config.models_dir)?;
        let studio_store = StudioStore::new(&config.data_dir)?;
        let addr_str = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&addr_str)?;
        let local_addr = listener.local_addr()?;

        let state = Arc::new(AppState {
            model_store,
            studio_store,
            jobs: Arc::new(JobManager::new()),
            active: Mutex::new(None),
            chat_cancel: Mutex::new(None),
            chat_lock: Mutex::new(()),
        });

        Ok(Self {
            listener,
            local_addr,
            state,
            shutdown: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Actual bound socket address (especially useful when bound to port `0`).
    #[inline]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Base HTTP URL (`http://127.0.0.1:<port>`).
    pub fn base_url(&self) -> String {
        format!("http://{}", self.local_addr)
    }

    /// Returns a handle that signals clean server shutdown.
    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    /// Accepts incoming HTTP connections in a blocking loop until shutdown is signaled.
    pub fn run(self) -> Result<()> {
        self.listener.set_nonblocking(true)?;
        while !self.shutdown.load(Ordering::Relaxed) {
            loop {
                match self.listener.accept() {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        let state = Arc::clone(&self.state);
                        thread::spawn(move || {
                            let _ = handle_connection(stream, &state);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        break;
                    }
                    Err(_) => {
                        break;
                    }
                }
            }
            thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }
}

struct HttpRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn percent_decode(input: &str) -> String {
    let mut out = Vec::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Ok(h1), Ok(h2)) = (
                core::str::from_utf8(&bytes[i + 1..i + 2])
                    .ok()
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    .ok_or(()),
                core::str::from_utf8(&bytes[i + 2..i + 3])
                    .ok()
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    .ok_or(()),
            ) {
                out.push((h1 << 4) | h2);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query_string(qs: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        match pair.split_once('=') {
            Some((k, v)) => {
                map.insert(percent_decode(k), percent_decode(v));
            }
            None => {
                map.insert(percent_decode(pair), String::new());
            }
        }
    }
    map
}

fn read_http_request(stream: &TcpStream) -> std::io::Result<Option<HttpRequest>> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let method = parts[0].to_ascii_uppercase();
    let raw_target = parts[1];
    let (raw_path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, parse_query_string(q)),
        None => (raw_target, HashMap::new()),
    };
    let path = percent_decode(raw_path);

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let max_allowed = if path == "/api/models/import" {
        MAX_IMPORT_BODY
    } else {
        MAX_JSON_BODY
    };
    if content_len > max_allowed {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "request body exceeds maximum allowed size",
        ));
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    }))
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, X-Filename\r\nCache-Control: no-store\r\nConnection: close\r\n",
        status,
        status_reason(status),
        content_type,
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json(stream: &mut TcpStream, status: u16, value: &Value) -> std::io::Result<()> {
    let bytes = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    write_response(stream, status, "application/json; charset=utf-8", &[], &bytes)
}

fn write_error(stream: &mut TcpStream, status: u16, message: impl Into<String>) -> std::io::Result<()> {
    write_json(stream, status, &json!({ "error": message.into() }))
}

fn begin_sse(stream: &mut TcpStream) -> std::io::Result<()> {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, X-Filename\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn send_sse_event(stream: &mut TcpStream, event: &str, data_json: &str) -> std::io::Result<()> {
    let payload = format!("event: {event}\ndata: {data_json}\n\n");
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

fn map_error_status(err: &InferentError) -> u16 {
    match err {
        InferentError::TensorNotFound(_) => 404,
        InferentError::InvalidConfig(msg)
            if msg.contains("SSRF") || msg.contains("blocked") || msg.contains("traversal") =>
        {
            403
        }
        InferentError::InvalidConfig(_)
        | InferentError::InvalidMagic { .. }
        | InferentError::InvalidFormat(_)
        | InferentError::DimensionMismatch(_)
        | InferentError::DTypeMismatch { .. }
        | InferentError::MisalignedOffset { .. }
        | InferentError::MisalignedPointer { .. }
        | InferentError::OutOfBounds { .. }
        | InferentError::UnsupportedVersion { .. }
        | InferentError::InvalidTernaryCode { .. } => 400,
        InferentError::Io(_) => 500,
    }
}

fn handle_connection(mut stream: TcpStream, state: &Arc<AppState>) -> std::io::Result<()> {
    let req = match read_http_request(&stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => return write_error(&mut stream, 413, e.to_string()),
    };

    if req.method == "OPTIONS" {
        return write_response(&mut stream, 204, "text/plain", &[], b"");
    }

    // Static embedded PWA assets.
    if req.method == "GET" {
        match req.path.as_str() {
            "/" | "/index.html" => {
                return write_response(
                    &mut stream,
                    200,
                    "text/html; charset=utf-8",
                    &[],
                    ASSET_INDEX_HTML.as_bytes(),
                );
            }
            "/styles.css" => {
                return write_response(
                    &mut stream,
                    200,
                    "text/css; charset=utf-8",
                    &[],
                    ASSET_STYLES_CSS.as_bytes(),
                );
            }
            "/app.js" => {
                return write_response(
                    &mut stream,
                    200,
                    "application/javascript; charset=utf-8",
                    &[],
                    ASSET_APP_JS.as_bytes(),
                );
            }
            "/manifest.webmanifest" => {
                return write_response(
                    &mut stream,
                    200,
                    "application/manifest+json; charset=utf-8",
                    &[],
                    ASSET_MANIFEST.as_bytes(),
                );
            }
            "/sw.js" => {
                return write_response(
                    &mut stream,
                    200,
                    "application/javascript; charset=utf-8",
                    &[("Service-Worker-Allowed", "/")],
                    ASSET_SW_JS.as_bytes(),
                );
            }
            "/icon.svg" => {
                return write_response(
                    &mut stream,
                    200,
                    "image/svg+xml; charset=utf-8",
                    &[],
                    ASSET_ICON_SVG.as_bytes(),
                );
            }
            "/material-icons-round.woff2" => {
                return write_response(
                    &mut stream,
                    200,
                    "font/woff2",
                    &[("Cache-Control", "public, max-age=31536000, immutable")],
                    ASSET_MATERIAL_ICONS_WOFF2,
                );
            }
            _ => {}
        }
    }

    // REST & SSE API routes.
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/health") => {
            let active_id = state.active_model_id();
            write_json(
                &mut stream,
                200,
                &json!({
                    "status": "ok",
                    "version": env!("CARGO_PKG_VERSION"),
                    "abi_version": env!("CARGO_PKG_VERSION"),
                    "simd_backend": active_simd_backend().as_str(),
                    "active_model_id": active_id,
                    "loaded": active_id.is_some(),
                }),
            )
        }
        ("GET", "/api/system/info") => {
            let info = collect_system_info(state.model_store.root());
            write_json(&mut stream, 200, &serde_json::to_value(info).unwrap_or(Value::Null))
        }
        ("GET", "/api/catalog") => handle_get_catalog(&mut stream, state),
        ("GET", "/api/hf/resolve") => handle_hf_resolve(&mut stream, &req),
        ("GET", "/api/models") => match state.model_store.list_inventory(state.active_model_id()) {
            Ok(inv) => write_json(&mut stream, 200, &serde_json::to_value(inv).unwrap_or(Value::Null)),
            Err(e) => write_error(&mut stream, map_error_status(&e), e.to_string()),
        },
        ("POST", "/api/models/download") => handle_post_download(&mut stream, &req, state),
        ("POST", "/api/models/import") => handle_post_import(&mut stream, &req, state),
        ("POST", "/api/models/generate-micro") => handle_post_generate_micro(&mut stream, &req, state),
        ("POST", "/api/models/convert") => handle_post_convert(&mut stream, &req, state),
        ("POST", "/api/models/load") => handle_post_load(&mut stream, &req, state),
        ("GET", "/api/jobs") => {
            let jobs = state.jobs.list_jobs();
            write_json(&mut stream, 200, &json!({ "jobs": jobs }))
        }
        ("GET", "/api/jobs/events") => handle_all_jobs_sse(&mut stream, state),
        ("POST", "/api/jobs/clear") => {
            let cleared = state.jobs.clear_terminal_jobs();
            let jobs = state.jobs.list_jobs();
            write_json(&mut stream, 200, &json!({ "cleared": cleared, "jobs": jobs }))
        }
        ("GET", "/api/conversations") => {
            let q = req.query.get("q").map(String::as_str);
            match state.studio_store.list_conversations(q) {
                Ok(list) => write_json(&mut stream, 200, &json!({ "conversations": list })),
                Err(e) => write_error(&mut stream, map_error_status(&e), e.to_string()),
            }
        }
        ("POST", "/api/conversations") => handle_post_conversation(&mut stream, &req, state),
        ("POST", "/api/chat/stream") => handle_chat_stream(&mut stream, &req, state),
        ("POST", "/api/chat/stop") => {
            if let Ok(guard) = state.chat_cancel.lock() {
                if let Some(ref flag) = *guard {
                    flag.store(true, Ordering::Relaxed);
                }
            }
            write_json(&mut stream, 200, &json!({ "stopped": true }))
        }
        ("POST", "/api/chat/reset") => write_json(&mut stream, 200, &json!({ "reset": true })),
        _ => {
            // Parameterized routes.
            if let Some(rest) = req.path.strip_prefix("/api/models/") {
                if let Some(id) = rest.strip_suffix("/verify") {
                    if req.method == "POST" {
                        return handle_verify_model(&mut stream, id, state);
                    }
                } else if req.method == "DELETE" {
                    return handle_delete_model(&mut stream, rest, state);
                }
            }
            if let Some(rest) = req.path.strip_prefix("/api/jobs/") {
                if let Some(id) = rest.strip_suffix("/events") {
                    if req.method == "GET" {
                        return handle_job_sse(&mut stream, id, state);
                    }
                } else if let Some(id) = rest.strip_suffix("/cancel") {
                    if req.method == "POST" {
                        return match state.jobs.cancel_job(id) {
                            Some(snap) => write_json(
                                &mut stream,
                                200,
                                &serde_json::to_value(snap).unwrap_or(Value::Null),
                            ),
                            None => write_error(&mut stream, 404, format!("job '{id}' not found")),
                        };
                    }
                } else if let Some(id) = rest.strip_suffix("/retry") {
                    if req.method == "POST" {
                        return handle_retry_job(&mut stream, id, state);
                    }
                } else if req.method == "GET" {
                    return match state.jobs.get_job(rest) {
                        Some(snap) => write_json(
                            &mut stream,
                            200,
                            &serde_json::to_value(snap).unwrap_or(Value::Null),
                        ),
                        None => write_error(&mut stream, 404, format!("job '{rest}' not found")),
                    };
                }
            }
            if let Some(rest) = req.path.strip_prefix("/api/conversations/") {
                if let Some(id) = rest.strip_suffix("/export") {
                    if req.method == "GET" {
                        return handle_export_conversation(&mut stream, id, &req, state);
                    }
                } else {
                    return match req.method.as_str() {
                        "GET" => match state.studio_store.get_conversation(rest) {
                            Ok(c) => write_json(
                                &mut stream,
                                200,
                                &serde_json::to_value(c).unwrap_or(Value::Null),
                            ),
                            Err(e) => write_error(&mut stream, map_error_status(&e), e.to_string()),
                        },
                        "PATCH" => handle_patch_conversation(&mut stream, rest, &req, state),
                        "DELETE" => match state.studio_store.delete_conversation(rest) {
                            Ok(()) => write_json(&mut stream, 200, &json!({ "deleted": rest })),
                            Err(e) => write_error(&mut stream, map_error_status(&e), e.to_string()),
                        },
                        _ => write_error(&mut stream, 405, "method not allowed"),
                    };
                }
            }

            write_error(&mut stream, 404, format!("route not found: {} {}", req.method, req.path))
        }
    }
}

fn handle_get_catalog(stream: &mut TcpStream, state: &Arc<AppState>) -> std::io::Result<()> {
    let sys = collect_system_info(state.model_store.root());
    let inv = state
        .model_store
        .list_inventory(state.active_model_id())
        .ok();
    let local_ids: Vec<String> = inv
        .as_ref()
        .map(|i| i.models.iter().map(|m| m.id.clone()).collect())
        .unwrap_or_default();

    let entries: Vec<Value> = curated_catalog()
        .into_iter()
        .map(|entry| {
            let base_file = entry
                .filename
                .rsplit('/')
                .next()
                .unwrap_or(&entry.filename)
                .to_owned();
            let infb_name = format!("{}.infb", base_file.trim_end_matches(".gguf"));
            let downloaded = local_ids.contains(&base_file);
            let converted = local_ids.contains(&infb_name);
            let low_snr_1plane = inv
                .as_ref()
                .and_then(|i| i.models.iter().find(|m| m.id == infb_name))
                .is_some_and(|m| m.low_snr_1plane);
            let ram_fit = evaluate_ram_fit(
                entry.min_ram_mib,
                sys.total_ram_bytes,
                sys.avail_ram_bytes,
            );
            let mut val = serde_json::to_value(&entry).unwrap_or(Value::Null);
            if let Some(obj) = val.as_object_mut() {
                obj.insert("ram_fit".into(), serde_json::to_value(ram_fit).unwrap_or(Value::Null));
                obj.insert("downloaded".into(), Value::Bool(downloaded));
                obj.insert("converted".into(), Value::Bool(converted));
                obj.insert("low_snr_1plane".into(), Value::Bool(low_snr_1plane));
                obj.insert("needs_upgrade".into(), Value::Bool(low_snr_1plane));
                obj.insert("local_filename".into(), Value::String(base_file));
                obj.insert(
                    "converted_model_id".into(),
                    if converted {
                        Value::String(infb_name)
                    } else {
                        Value::Null
                    },
                );
            }
            val
        })
        .collect();

    write_json(stream, 200, &json!({ "catalog": entries, "models": entries }))
}

fn handle_hf_resolve(stream: &mut TcpStream, req: &HttpRequest) -> std::io::Result<()> {
    let Some(repo) = req.query.get("repo") else {
        return write_error(stream, 400, "missing required query parameter 'repo'");
    };
    match resolve_hf_repo(repo, None) {
        Ok(res) => write_json(stream, 200, &serde_json::to_value(res).unwrap_or(Value::Null)),
        Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
    }
}

#[derive(Debug, Deserialize)]
struct DownloadRequest {
    catalog_id: Option<String>,
    url: Option<String>,
    filename: Option<String>,
    expected_sha256: Option<String>,
    #[serde(default)]
    auto_convert: bool,
    #[serde(default)]
    auto_load: bool,
    convert_opts: Option<ConvertOptions>,
}

struct SpawnDownloadParams {
    url: String,
    safe_filename: String,
    expected_sha256: Option<String>,
    catalog_id: Option<String>,
    auto_convert: bool,
    auto_load: bool,
    convert_opts: ConvertOptions,
}

fn spawn_download_job(state: &Arc<AppState>, params: SpawnDownloadParams) -> (String, bool) {
    // Prevent concurrent downloads or conversions from colliding on the same `.part` / `.gguf` file.
    if let Some(existing) = state.jobs.find_active_job_for_model(&params.safe_filename) {
        return (existing.id, true);
    }

    let kind = if params.auto_convert {
        JobKind::DownloadAndConvert
    } else {
        JobKind::Download
    };
    let (job_id, cancel) = state.jobs.create_job(
        kind,
        "queued",
        &format!("Queued {}", params.safe_filename),
    );

    let dest_dir = state.model_store.root().to_path_buf();
    let state_bg = Arc::clone(state);
    let job_id_bg = job_id.clone();

    state.jobs.update_job(&job_id, "progress", |s| {
        s.status = JobStatus::Queued;
        s.stage = "queued".into();
        s.source_model_id = Some(params.safe_filename.clone());
        s.source_url = Some(params.url.clone());
        s.catalog_id = params.catalog_id.clone();
        s.expected_sha256 = params.expected_sha256.clone();
        s.auto_convert = params.auto_convert;
        s.auto_load = params.auto_load;
        s.certification_state = "pending".into();
        s.set_stage("download", "pending", Some("Waiting in transfer queue".into()));
    });

    let cancel_worker = Arc::clone(&cancel);
    state.jobs.enqueue_task(job_id.clone(), cancel, move || {
        let cancel = cancel_worker;
        let safe_filename = params.safe_filename;
        let expected_sha = params.expected_sha256;
        let auto_convert = params.auto_convert;
        let auto_load = params.auto_load;
        let convert_opts = params.convert_opts;
        let has_expected_sha = expected_sha.is_some();

        state_bg.jobs.update_job(&job_id_bg, "progress", |s| {
            s.status = JobStatus::Running;
            s.queue_position = None;
            s.stage = "downloading".into();
            s.certification_state = "downloading".into();
            s.message = format!("Connecting to download {safe_filename}");
            s.set_stage("download", "active", Some("Connecting to origin".into()));
        });

        let dl_opts = DownloadOptions {
            url: params.url,
            dest_dir: dest_dir.clone(),
            filename: safe_filename.clone(),
            expected_sha256: expected_sha.clone(),
            allow_loopback_override: None,
        };

        let jobs_for_abort = Arc::clone(&state_bg.jobs);
        let jid_for_abort = job_id_bg.clone();

        let dl_res = download_file_with_resume_and_abort(
            &dl_opts,
            &cancel,
            move |agent| {
                jobs_for_abort.register_abort_hook(&jid_for_abort, move || {
                    agent.shutdown();
                });
            },
            |p| {
                let is_verifying = p.phase == "verifying";
                let scaled = if is_verifying {
                    if auto_convert { 0.62 } else { 0.95 }
                } else if auto_convert {
                    p.fraction * 0.60
                } else {
                    p.fraction * 0.92
                };
                state_bg.jobs.update_job(&job_id_bg, "progress", |s| {
                    s.status = JobStatus::Running;
                    s.queue_position = None;
                    s.progress = scaled;
                    s.bytes_done = Some(p.bytes_downloaded);
                    s.bytes_total = p.total_bytes;
                    s.speed_bps = Some(p.speed_bps);
                    s.eta_seconds = p.eta_seconds;
                    s.resumed = p.resumed;
                    s.resumed_from_bytes = if p.resumed {
                        Some(p.resumed_from_bytes)
                    } else {
                        None
                    };
                    s.http_status = Some(p.http_status);

                    if is_verifying {
                        s.stage = "verifying".into();
                        s.certification_state = "verifying".into();
                        s.message = if has_expected_sha {
                            format!("Verifying pinned SHA-256 digest for {safe_filename}")
                        } else {
                            format!("Computing SHA-256 fingerprint for {safe_filename}")
                        };
                        s.set_stage(
                            "download",
                            "done",
                            Some(format!("{} bytes (HTTP {})", p.bytes_downloaded, p.http_status)),
                        );
                        s.set_stage(
                            "verify",
                            "active",
                            Some(if has_expected_sha {
                                "Checking against pinned SHA-256".into()
                            } else {
                                "Hashing downloaded bytes".into()
                            }),
                        );
                    } else {
                        s.stage = "downloading".into();
                        s.certification_state = "downloading".into();
                        s.message = format!(
                            "Downloading {} ({:.1}%)",
                            safe_filename,
                            p.fraction * 100.0
                        );
                        let detail = if p.resumed {
                            format!("Resumed HTTP 206 from {} B", p.resumed_from_bytes)
                        } else {
                            format!("HTTP {} stream", p.http_status)
                        };
                        s.set_stage("download", "active", Some(detail));
                    }
                });
            },
        );
        state_bg.jobs.clear_abort_hook(&job_id_bg);

        let downloaded = match dl_res {
            Ok(d) => d,
            Err(err) => {
                let err_str = err.to_string();
                let is_cancel = cancel.load(Ordering::SeqCst);
                let is_mismatch = err_str.contains("SHA-256 integrity mismatch");
                state_bg.jobs.update_job(
                    &job_id_bg,
                    if is_cancel { "cancelled" } else { "failed" },
                    |s| {
                        s.status = if is_cancel {
                            JobStatus::Cancelled
                        } else {
                            JobStatus::Failed
                        };
                        s.stage = if is_cancel { "cancelled" } else { "failed" }.into();
                        s.error = Some(err_str.clone());
                        s.message = err_str.clone();
                        if is_mismatch {
                            s.integrity_status = Some("checksum_mismatch".into());
                            s.sha256_verified = false;
                            s.certification_state = "checksum_mismatch".into();
                            s.set_stage("download", "done", None);
                            s.set_stage("verify", "failed", Some("SHA-256 mismatch — file rejected".into()));
                        } else if is_cancel {
                            s.certification_state = "cancelled".into();
                            s.set_stage("download", "failed", Some("Cancelled by user".into()));
                        } else {
                            s.certification_state = "failed".into();
                            s.set_stage("download", "failed", Some(err_str.clone()));
                        }
                    },
                );
                return;
            }
        };

        let sha_verified = downloaded.integrity_status == "verified_sha256";
        let cert_state = if sha_verified {
            "certified_sha256".to_owned()
        } else {
            "unverified_no_upstream_hash".to_owned()
        };
        let sha_prefix: String = downloaded.sha256.chars().take(12).collect();

        if !auto_convert {
            state_bg.jobs.update_job(&job_id_bg, "completed", |s| {
                s.status = JobStatus::Completed;
                s.stage = "completed".into();
                s.progress = 1.0;
                s.bytes_done = Some(downloaded.bytes);
                s.bytes_total = Some(downloaded.bytes);
                s.resumed = downloaded.resumed;
                s.resumed_from_bytes = if downloaded.resumed {
                    Some(downloaded.resumed_from_bytes)
                } else {
                    None
                };
                s.http_status = Some(downloaded.http_status);
                s.result_model_id = Some(downloaded.filename.clone());
                s.integrity_status = Some(downloaded.integrity_status.clone());
                s.sha256 = Some(downloaded.sha256.clone());
                s.sha256_verified = sha_verified;
                s.certification_state = cert_state.clone();
                s.set_stage(
                    "download",
                    "done",
                    Some(format!("{} bytes (HTTP {})", downloaded.bytes, downloaded.http_status)),
                );
                s.set_stage(
                    "verify",
                    "done",
                    Some(if sha_verified {
                        format!("Certified SHA-256 {sha_prefix}...")
                    } else {
                        format!("SHA-256 {sha_prefix}... (no upstream pin)")
                    }),
                );
                s.set_stage("install", "done", Some(downloaded.filename.clone()));
                s.message = format!("Downloaded {}", downloaded.filename);
            });
            return;
        }

        // Chained Step 2: Convert GGUF -> 1.58-bit SNN `.infb`.
        let out_name = format!(
            "{}.infb",
            downloaded
                .filename
                .trim_end_matches(".gguf")
                .trim_end_matches(".GGUF")
        );
        let out_path = dest_dir.join(&out_name);
        state_bg.jobs.update_job(&job_id_bg, "progress", |s| {
            s.stage = "converting".into();
            s.progress = 0.65;
            s.integrity_status = Some(downloaded.integrity_status.clone());
            s.sha256 = Some(downloaded.sha256.clone());
            s.sha256_verified = sha_verified;
            s.certification_state = cert_state.clone();
            s.resumed = downloaded.resumed;
            s.http_status = Some(downloaded.http_status);
            s.set_stage(
                "download",
                "done",
                Some(format!("{} bytes (HTTP {})", downloaded.bytes, downloaded.http_status)),
            );
            s.set_stage(
                "verify",
                "done",
                Some(if sha_verified {
                    format!("Certified SHA-256 {sha_prefix}...")
                } else {
                    format!("SHA-256 {sha_prefix}... (no upstream pin)")
                }),
            );
            s.set_stage("convert", "active", Some(format!("Quantizing to {out_name}")));
            s.message = format!(
                "Converting {} to 1.58-bit SNN {}",
                downloaded.filename, out_name
            );
        });

        let conv_res =
            convert_gguf_to_infb(&downloaded.path, &out_path, &convert_opts, &cancel, |p| {
                state_bg.jobs.update_job(&job_id_bg, "progress", |s| {
                    s.stage = "converting".into();
                    s.progress = 0.65 + p.fraction * 0.32;
                    s.tensor_index = Some(p.tensor_index);
                    s.total_tensors = Some(p.total_tensors);
                    s.bytes_done = Some(p.bytes_written);
                    s.set_stage(
                        "convert",
                        "active",
                        Some(format!("Tensor {}/{}", p.tensor_index + 1, p.total_tensors)),
                    );
                    s.message = format!(
                        "Quantizing tensor {}/{}: {}",
                        p.tensor_index + 1,
                        p.total_tensors,
                        p.tensor_name
                    );
                });
            });

        match conv_res {
            Ok(report) => {
                let infb_sha = compute_file_sha256(&out_path).ok();
                let _ = state_bg.model_store.write_sidecar(
                    &out_name,
                    &ModelSidecarMeta {
                        integrity_status: if sha_verified {
                            "verified_sha256".into()
                        } else {
                            "converted_local".into()
                        },
                        sha256: infb_sha,
                        source: Some(downloaded.filename.clone()),
                    },
                );
                let mut loaded_ok = false;
                if auto_load {
                    loaded_ok = state_bg.load_model(&out_name, None, None, None).is_ok();
                }
                state_bg.jobs.update_job(&job_id_bg, "completed", |s| {
                    s.status = JobStatus::Completed;
                    s.stage = "completed".into();
                    s.progress = 1.0;
                    s.result_model_id = Some(out_name.clone());
                    s.conversion_report = Some(report);
                    s.certification_state = if sha_verified {
                        "certified_sha256".into()
                    } else {
                        "installed".into()
                    };
                    s.set_stage("convert", "done", Some(out_name.clone()));
                    s.set_stage(
                        "install",
                        "done",
                        Some(if loaded_ok {
                            "Installed & loaded in chat".into()
                        } else {
                            "Installed in local library".into()
                        }),
                    );
                    s.message = format!("Ready to chat with {out_name}");
                });
            }
            Err(err) => {
                let err_str = err.to_string();
                let is_cancel = cancel.load(Ordering::SeqCst);
                state_bg.jobs.update_job(
                    &job_id_bg,
                    if is_cancel { "cancelled" } else { "failed" },
                    |s| {
                        s.status = if is_cancel {
                            JobStatus::Cancelled
                        } else {
                            JobStatus::Failed
                        };
                        s.stage = if is_cancel { "cancelled" } else { "failed" }.into();
                        s.certification_state =
                            if is_cancel { "cancelled" } else { "failed" }.into();
                        s.set_stage("convert", "failed", Some(err_str.clone()));
                        s.error = Some(err_str.clone());
                        s.message = err_str;
                    },
                );
            }
        }
    });

    (job_id, false)
}

fn handle_post_download(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: DownloadRequest = match serde_json::from_slice(&req.body) {
        Ok(b) => b,
        Err(e) => return write_error(stream, 400, format!("invalid JSON body: {e}")),
    };

    let (url, raw_filename, expected_sha, catalog_id) = if let Some(ref cid) = body.catalog_id {
        let Some(entry) = find_catalog_entry(cid) else {
            return write_error(stream, 404, format!("catalog entry '{cid}' not found"));
        };
        let fname = body.filename.unwrap_or_else(|| {
            entry
                .filename
                .rsplit('/')
                .next()
                .unwrap_or(&entry.filename)
                .to_owned()
        });
        (
            entry.download_url,
            fname,
            body.expected_sha256.or(entry.expected_sha256),
            Some(cid.clone()),
        )
    } else if let Some(u) = body.url {
        let fname = body.filename.unwrap_or_else(|| {
            u.split('?')
                .next()
                .unwrap_or(&u)
                .rsplit('/')
                .next()
                .unwrap_or("model.gguf")
                .to_owned()
        });
        (u, fname, body.expected_sha256, None)
    } else {
        return write_error(stream, 400, "provide either 'catalog_id' or 'url'");
    };

    let safe_filename = match validate_safe_filename(&raw_filename) {
        Ok(s) if s.to_ascii_lowercase().ends_with(".gguf") => s,
        Ok(s) => return write_error(stream, 400, format!("filename '{s}' must end with .gguf")),
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    let allow_loopback = env_allows_loopback();
    if let Err(e) = validate_download_url(&url, allow_loopback) {
        return write_error(stream, map_error_status(&e), e.to_string());
    }

    let convert_opts = body.convert_opts.unwrap_or_default();
    if let Err(e) = convert_opts.validate() {
        return write_error(stream, 400, e.to_string());
    }

    let (job_id, deduplicated) = spawn_download_job(
        state,
        SpawnDownloadParams {
            url,
            safe_filename,
            expected_sha256: expected_sha,
            catalog_id,
            auto_convert: body.auto_convert,
            auto_load: body.auto_load,
            convert_opts,
        },
    );

    let snap = state.jobs.get_job(&job_id);
    write_json(
        stream,
        202,
        &json!({ "job_id": job_id, "deduplicated": deduplicated, "job": snap }),
    )
}

fn extract_multipart_payload<'a>(content_type: &str, body: &'a [u8]) -> Option<(Option<String>, &'a [u8])> {
    let boundary = content_type
        .split(';')
        .find_map(|part| part.trim().strip_prefix("boundary="))?
        .trim_matches('"');
    let delim = format!("--{boundary}").into_bytes();
    let start = body
        .windows(delim.len())
        .position(|w| w == delim.as_slice())?;
    let after_delim = &body[start + delim.len()..];
    let header_end = after_delim
        .windows(4)
        .position(|w| w == b"\r\n\r\n")?;
    let header_text = String::from_utf8_lossy(&after_delim[..header_end]);
    let filename = header_text
        .split("filename=\"")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .map(ToOwned::to_owned);
    let data_start = &after_delim[header_end + 4..];
    let end_marker = format!("\r\n--{boundary}").into_bytes();
    let data_end = data_start
        .windows(end_marker.len())
        .position(|w| w == end_marker.as_slice())
        .unwrap_or(data_start.len());
    Some((filename, &data_start[..data_end]))
}

fn handle_post_import(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let ct = req
        .headers
        .get("content-type")
        .map(String::as_str)
        .unwrap_or("");
    let (header_fname, payload): (Option<String>, &[u8]) = if ct.contains("multipart/form-data") {
        match extract_multipart_payload(ct, &req.body) {
            Some((f, bytes)) => (f, bytes),
            None => return write_error(stream, 400, "malformed multipart upload"),
        }
    } else {
        (req.headers.get("x-filename").cloned(), req.body.as_slice())
    };

    let raw_name = header_fname
        .or_else(|| req.query.get("filename").cloned())
        .unwrap_or_else(|| "imported.gguf".into());
    let safe_name = match validate_safe_filename(&raw_name) {
        Ok(n) if n.to_ascii_lowercase().ends_with(".gguf") => n,
        Ok(n) => return write_error(stream, 400, format!("imported file '{n}' must end with .gguf")),
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    if payload.len() < 24 || &payload[0..4] != b"GGUF" {
        return write_error(
            stream,
            400,
            "uploaded payload is not a valid GGUF archive (missing GGUF magic)",
        );
    }

    // Validate GGUF structure cleanly before saving.
    if let Err(e) = inferent_memory::parse_gguf(payload) {
        return write_error(stream, 400, format!("invalid GGUF file: {e}"));
    }

    let dest = match state.model_store.resolve_path(&safe_name) {
        Ok(p) => p,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };
    let tmp = dest.with_extension("gguf.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(payload)?;
        f.flush()?;
    }
    fs::rename(&tmp, &dest)?;

    let _ = state.model_store.write_sidecar(
        &safe_name,
        &ModelSidecarMeta {
            integrity_status: "local_import".into(),
            sha256: None,
            source: Some("local_upload".into()),
        },
    );

    match state.model_store.inspect_entry(&safe_name) {
        Ok(entry) => write_json(stream, 201, &json!({ "model": entry })),
        Err(e) => write_error(stream, 500, e.to_string()),
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct GenerateMicroRequest {
    name: Option<String>,
    layers: Option<usize>,
    dim: Option<usize>,
    vocab: Option<usize>,
    architecture: Option<LlmArchitecture>,
    auto_convert: bool,
    auto_load: bool,
}

fn handle_post_generate_micro(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: GenerateMicroRequest = if req.body.is_empty() {
        GenerateMicroRequest::default()
    } else {
        match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
        }
    };

    let base_stem = body
        .name
        .unwrap_or_else(|| "inferent-micro-llm".into())
        .trim_end_matches(".gguf")
        .to_owned();
    let gguf_name = match validate_safe_filename(&format!("{base_stem}.gguf")) {
        Ok(n) => n,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };
    let gguf_path = match state.model_store.resolve_path(&gguf_name) {
        Ok(p) => p,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    let dim = body.dim.unwrap_or(128);
    let cfg = MicroLlmConfig {
        name: base_stem.clone(),
        architecture: body.architecture.unwrap_or(LlmArchitecture::Llama),
        num_layers: body.layers.unwrap_or(2),
        hidden_dim: dim,
        intermediate_dim: dim * 2,
        num_heads: 4,
        num_kv_heads: 2,
        vocab_size: body.vocab.unwrap_or(512),
        context_length: 256,
        tied_embeddings: true,
        seed: 42,
    };

    let summary = match generate_micro_llm_gguf(&gguf_path, &cfg) {
        Ok(s) => s,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    let _ = state.model_store.write_sidecar(
        &gguf_name,
        &ModelSidecarMeta {
            integrity_status: "synthetic_micro".into(),
            sha256: None,
            source: Some("offline_micro_generator".into()),
        },
    );

    let model_entry = match state.model_store.inspect_entry(&gguf_name) {
        Ok(e) => e,
        Err(e) => return write_error(stream, 500, e.to_string()),
    };

    if !body.auto_convert {
        return write_json(
            stream,
            201,
            &json!({
                "model": model_entry,
                "summary": summary,
                "synthetic_micro_model": true
            }),
        );
    }

    let out_name = format!("{base_stem}.infb");
    let out_path = match state.model_store.resolve_path(&out_name) {
        Ok(p) => p,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    let job_id = spawn_convert_job(
        state,
        gguf_name,
        gguf_path,
        out_name,
        out_path,
        ConvertOptions::default(),
        false,
        body.auto_load,
        "synthetic_micro",
    );

    write_json(
        stream,
        202,
        &json!({
            "model": model_entry,
            "summary": summary,
            "job_id": job_id,
            "synthetic_micro_model": true
        }),
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_convert_job(
    state: &Arc<AppState>,
    source_id: String,
    src_path: PathBuf,
    out_name: String,
    out_path: PathBuf,
    opts: ConvertOptions,
    delete_source: bool,
    auto_load: bool,
    sidecar_status: &str,
) -> String {
    if let Some(existing) = state
        .jobs
        .find_active_job_for_model(&out_name)
        .or_else(|| state.jobs.find_active_job_for_model(&source_id))
    {
        return existing.id;
    }

    let (job_id, cancel) = state.jobs.create_job(
        JobKind::Convert,
        "queued",
        &format!("Queued conversion {source_id} -> {out_name}"),
    );
    state.jobs.update_job(&job_id, "progress", |s| {
        s.status = JobStatus::Queued;
        s.stage = "queued".into();
        s.source_model_id = Some(source_id.clone());
        s.result_model_id = Some(out_name.clone());
        s.auto_load = auto_load;
        s.certification_state = "pending".into();
        s.set_stage("convert", "pending", Some("Waiting in queue".into()));
    });

    let state_bg = Arc::clone(state);
    let job_id_bg = job_id.clone();
    let sidecar_status = sidecar_status.to_owned();
    let cancel_worker = Arc::clone(&cancel);

    state.jobs.enqueue_task(job_id.clone(), cancel, move || {
        let cancel = cancel_worker;
        state_bg.jobs.update_job(&job_id_bg, "progress", |s| {
            s.status = JobStatus::Running;
            s.queue_position = None;
            s.stage = "converting".into();
            s.certification_state = "converting".into();
            s.message = format!("Converting {source_id} -> {out_name}");
            s.set_stage("convert", "active", Some(format!("Reading {source_id}")));
        });

        let conv = convert_gguf_to_infb(&src_path, &out_path, &opts, &cancel, |p| {
            state_bg.jobs.update_job(&job_id_bg, "progress", |s| {
                s.stage = "converting".into();
                s.progress = p.fraction * 0.96;
                s.tensor_index = Some(p.tensor_index);
                s.total_tensors = Some(p.total_tensors);
                s.bytes_done = Some(p.bytes_written);
                s.set_stage(
                    "convert",
                    "active",
                    Some(format!("Tensor {}/{}", p.tensor_index + 1, p.total_tensors)),
                );
                s.message = format!(
                    "Quantizing {}/{}: {}",
                    p.tensor_index + 1,
                    p.total_tensors,
                    p.tensor_name
                );
            });
        });

        match conv {
            Ok(report) => {
                let infb_sha = compute_file_sha256(&out_path).ok();
                let _ = state_bg.model_store.write_sidecar(
                    &out_name,
                    &ModelSidecarMeta {
                        integrity_status: sidecar_status.clone(),
                        sha256: infb_sha.clone(),
                        source: Some(source_id.clone()),
                    },
                );
                if delete_source {
                    let _ = state_bg.model_store.delete_model(&source_id);
                }
                let mut loaded_ok = false;
                if auto_load {
                    loaded_ok = state_bg.load_model(&out_name, None, None, None).is_ok();
                }
                state_bg.jobs.update_job(&job_id_bg, "completed", |s| {
                    s.status = JobStatus::Completed;
                    s.stage = "completed".into();
                    s.progress = 1.0;
                    s.result_model_id = Some(out_name.clone());
                    s.sha256 = infb_sha;
                    s.integrity_status = Some(sidecar_status);
                    s.certification_state = "installed".into();
                    s.conversion_report = Some(report);
                    s.set_stage("convert", "done", Some(out_name.clone()));
                    s.set_stage(
                        "install",
                        "done",
                        Some(if loaded_ok {
                            "64B aligned & loaded".into()
                        } else {
                            "64B aligned .infb installed".into()
                        }),
                    );
                    s.message = format!("Converted to {out_name}");
                });
            }
            Err(err) => {
                let err_str = err.to_string();
                let is_cancel = cancel.load(Ordering::SeqCst);
                state_bg.jobs.update_job(
                    &job_id_bg,
                    if is_cancel { "cancelled" } else { "failed" },
                    |s| {
                        s.status = if is_cancel {
                            JobStatus::Cancelled
                        } else {
                            JobStatus::Failed
                        };
                        s.stage = if is_cancel { "cancelled" } else { "failed" }.into();
                        s.certification_state =
                            if is_cancel { "cancelled" } else { "failed" }.into();
                        s.set_stage("convert", "failed", Some(err_str.clone()));
                        s.error = Some(err_str.clone());
                        s.message = err_str;
                    },
                );
            }
        }
    });

    job_id
}

#[derive(Debug, Deserialize)]
struct ConvertRequest {
    source_id: String,
    output_name: Option<String>,
    lif_beta: Option<f32>,
    lif_threshold: Option<f32>,
    #[serde(default)]
    quantize_embeddings: bool,
    #[serde(default)]
    quantize_lm_head: bool,
    #[serde(default)]
    ternary_planes: Option<u8>,
    #[serde(default)]
    delete_source: bool,
    #[serde(default)]
    auto_load: bool,
}

fn handle_post_convert(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: ConvertRequest = match serde_json::from_slice(&req.body) {
        Ok(b) => b,
        Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
    };

    let src_path = match state.model_store.resolve_path(&body.source_id) {
        Ok(p) => p,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };
    if !src_path.is_file() {
        return write_error(
            stream,
            404,
            format!("source model '{}' not found", body.source_id),
        );
    }

    let raw_out = body.output_name.unwrap_or_else(|| {
        format!(
            "{}.infb",
            body.source_id
                .trim_end_matches(".gguf")
                .trim_end_matches(".GGUF")
        )
    });
    let out_name = match validate_safe_filename(&raw_out) {
        Ok(n) if n.to_ascii_lowercase().ends_with(".infb") => n,
        Ok(n) => format!("{n}.infb"),
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };
    let out_path = match state.model_store.resolve_path(&out_name) {
        Ok(p) => p,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    let opts = ConvertOptions {
        lif_beta: body.lif_beta.unwrap_or(0.85),
        lif_threshold: body.lif_threshold.unwrap_or(0.5),
        quantize_embeddings: body.quantize_embeddings,
        quantize_lm_head: body.quantize_lm_head,
        per_row_scales: true,
        page_aligned_data: true,
        ternary_planes: body.ternary_planes,
    };
    if let Err(e) = opts.validate() {
        return write_error(stream, 400, e.to_string());
    }

    let job_id = spawn_convert_job(
        state,
        body.source_id,
        src_path,
        out_name,
        out_path,
        opts,
        body.delete_source,
        body.auto_load,
        "converted_local",
    );

    let snap = state.jobs.get_job(&job_id);
    write_json(stream, 202, &json!({ "job_id": job_id, "job": snap }))
}

#[derive(Debug, Deserialize)]
struct LoadModelRequest {
    model_id: String,
    max_context: Option<usize>,
    lif_beta: Option<f32>,
    lif_threshold: Option<f32>,
    snn_mode: Option<SnnExecutionMode>,
    #[serde(default)]
    auto_upgrade: bool,
}

fn handle_post_load(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: LoadModelRequest = match serde_json::from_slice(&req.body) {
        Ok(b) => b,
        Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
    };

    let lif = if body.lif_beta.is_some() || body.lif_threshold.is_some() {
        let mut cfg = LifConfig::default();
        if let Some(b) = body.lif_beta {
            cfg.beta = b;
        }
        if let Some(t) = body.lif_threshold {
            cfg.base_threshold = t;
        }
        Some(cfg)
    } else {
        None
    };

    match state.load_model_with_opts(
        &body.model_id,
        body.max_context,
        lif,
        body.snn_mode,
        body.auto_upgrade,
    ) {
        Ok(val) => write_json(stream, 200, &val),
        Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
    }
}

fn handle_delete_model(
    stream: &mut TcpStream,
    id: &str,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    if let Err(e) = validate_safe_filename(id) {
        return write_error(stream, map_error_status(&e), e.to_string());
    }
    if state.active_model_id().as_deref() == Some(id) || state.jobs.is_model_busy(id) {
        return write_error(
            stream,
            409,
            format!("model '{id}' is currently loaded or in use by an active job"),
        );
    }
    match state.model_store.delete_model(id) {
        Ok(()) => write_json(stream, 200, &json!({ "deleted": id })),
        Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
    }
}

fn handle_verify_model(
    stream: &mut TcpStream,
    id: &str,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let safe_id = match validate_safe_filename(id) {
        Ok(s) => s,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };
    let path = match state.model_store.resolve_path(&safe_id) {
        Ok(p) => p,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };
    if !path.is_file() {
        return write_error(stream, 404, format!("model '{safe_id}' not found"));
    }

    let size_bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let actual_sha = match compute_file_sha256(&path) {
        Ok(h) => h,
        Err(e) => return write_error(stream, 500, format!("SHA-256 verification error: {e}")),
    };

    let is_infb = safe_id.to_ascii_lowercase().ends_with(".infb");
    let (structure_valid, cache_aligned, structure_error) = match MappedWeights::open(&path) {
        Ok(mapped) => (true, mapped.alignment_report().all_cache_aligned(), None),
        Err(e) => (false, false, Some(e.to_string())),
    };

    // Compare against curated catalog pin first, then existing sidecar SHA-256 if any.
    let catalog_expected = curated_catalog().into_iter().find_map(|c| {
        let local_name = c.filename.rsplit('/').next().unwrap_or(&c.filename);
        if local_name == safe_id {
            c.expected_sha256.map(|s| s.to_ascii_lowercase())
        } else {
            None
        }
    });
    let prev_sidecar = state.model_store.read_sidecar(&safe_id);
    let prev_sha = prev_sidecar
        .as_ref()
        .and_then(|s| s.sha256.as_ref())
        .map(|s| s.to_ascii_lowercase());

    let expected_sha = catalog_expected.clone().or(prev_sha);
    let sha_match = expected_sha.as_ref().map(|exp| exp == &actual_sha);

    let prev_verified_upstream = prev_sidecar
        .as_ref()
        .is_some_and(|s| s.integrity_status == "verified_sha256");
    let (integrity_status, certified) = if !structure_valid {
        ("corrupt_archive".to_owned(), false)
    } else if let Some(false) = sha_match {
        ("checksum_mismatch".to_owned(), false)
    } else if (catalog_expected.is_some() || prev_verified_upstream) && sha_match == Some(true) {
        ("verified_sha256".to_owned(), true)
    } else {
        ("verified_local_sha256".to_owned(), true)
    };

    let _ = state.model_store.write_sidecar(
        &safe_id,
        &ModelSidecarMeta {
            integrity_status: integrity_status.clone(),
            sha256: Some(actual_sha.clone()),
            source: prev_sidecar.and_then(|s| s.source),
        },
    );

    let verified_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    write_json(
        stream,
        200,
        &json!({
            "model_id": safe_id,
            "format": if is_infb { "infb" } else { "gguf" },
            "size_bytes": size_bytes,
            "sha256": actual_sha,
            "expected_sha256": expected_sha,
            "sha256_match": sha_match,
            "structure_valid": structure_valid,
            "structure_error": structure_error,
            "cache_aligned": cache_aligned,
            "integrity_status": integrity_status,
            "certified": certified,
            "verified_at": verified_at,
        }),
    )
}

fn handle_retry_job(
    stream: &mut TcpStream,
    id: &str,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let Some(prev) = state.jobs.get_job(id) else {
        return write_error(stream, 404, format!("job '{id}' not found"));
    };
    if !prev.status.is_terminal() {
        return write_error(
            stream,
            409,
            format!("job '{id}' is still running and cannot be retried"),
        );
    }

    match prev.kind {
        JobKind::Download | JobKind::DownloadAndConvert => {
            let Some(url) = prev.source_url.clone() else {
                return write_error(stream, 400, "job cannot be retried: missing source URL");
            };
            let Some(filename) = prev.source_model_id.clone() else {
                return write_error(stream, 400, "job cannot be retried: missing filename");
            };
            let allow_loopback = env_allows_loopback();
            if let Err(e) = validate_download_url(&url, allow_loopback) {
                return write_error(stream, map_error_status(&e), e.to_string());
            }
            let (new_job_id, deduplicated) = spawn_download_job(
                state,
                SpawnDownloadParams {
                    url,
                    safe_filename: filename,
                    expected_sha256: prev.expected_sha256,
                    catalog_id: prev.catalog_id,
                    auto_convert: prev.auto_convert,
                    auto_load: prev.auto_load,
                    convert_opts: ConvertOptions::default(),
                },
            );
            let snap = state.jobs.get_job(&new_job_id);
            write_json(
                stream,
                202,
                &json!({
                    "job_id": new_job_id,
                    "retried_from": id,
                    "deduplicated": deduplicated,
                    "job": snap,
                }),
            )
        }
        JobKind::Convert => {
            let Some(source_id) = prev.source_model_id.clone() else {
                return write_error(stream, 400, "convert job missing source_model_id");
            };
            let src_path = match state.model_store.resolve_path(&source_id) {
                Ok(p) if p.is_file() => p,
                Ok(_) => {
                    return write_error(stream, 404, format!("source model '{source_id}' not found"));
                }
                Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
            };
            let out_name = prev.result_model_id.unwrap_or_else(|| {
                format!(
                    "{}.infb",
                    source_id
                        .trim_end_matches(".gguf")
                        .trim_end_matches(".GGUF")
                )
            });
            let out_path = match state.model_store.resolve_path(&out_name) {
                Ok(p) => p,
                Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
            };
            let new_job_id = spawn_convert_job(
                state,
                source_id,
                src_path,
                out_name,
                out_path,
                ConvertOptions::default(),
                false,
                prev.auto_load,
                "converted_local",
            );
            let snap = state.jobs.get_job(&new_job_id);
            write_json(
                stream,
                202,
                &json!({ "job_id": new_job_id, "retried_from": id, "job": snap }),
            )
        }
    }
}

fn handle_job_sse(
    stream: &mut TcpStream,
    id: &str,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    if state.jobs.get_job(id).is_none() {
        return write_error(stream, 404, format!("job '{id}' not found"));
    }
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    begin_sse(stream)?;
    let mut cursor = 0u64;
    while let Some((events, next_cursor, terminal)) =
        state.jobs.wait_for_events(id, cursor, Duration::from_millis(500))
    {
        for ev in events {
            if send_sse_event(stream, &ev.event_name, &ev.data_json).is_err() {
                return Ok(());
            }
        }
        cursor = next_cursor;
        if terminal {
            break;
        }
        // Keepalive comment for proxies/browsers.
        if stream.write_all(b": keepalive\n\n").is_err() {
            return Ok(());
        }
        let _ = stream.flush();
    }
    Ok(())
}

fn handle_all_jobs_sse(stream: &mut TcpStream, state: &Arc<AppState>) -> std::io::Result<()> {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    begin_sse(stream)?;
    let (mut seq, initial_jobs) = state.jobs.list_jobs_with_seq();
    let payload = json!({ "jobs": initial_jobs }).to_string();
    if send_sse_event(stream, "jobs", &payload).is_err() {
        return Ok(());
    }
    loop {
        if let Some((next_seq, jobs)) =
            state.jobs.wait_for_global_update(seq, Duration::from_millis(500))
        {
            seq = next_seq;
            let payload = json!({ "jobs": jobs }).to_string();
            if send_sse_event(stream, "jobs", &payload).is_err() {
                return Ok(());
            }
        } else {
            if stream.write_all(b": keepalive\n\n").is_err() {
                return Ok(());
            }
            let _ = stream.flush();
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct CreateConvRequest {
    title: Option<String>,
    model_id: Option<String>,
    system_prompt: Option<String>,
    messages: Vec<ChatMessage>,
}

fn handle_post_conversation(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: CreateConvRequest = if req.body.is_empty() {
        CreateConvRequest::default()
    } else {
        match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
        }
    };
    match state.studio_store.create_conversation(
        body.title,
        body.model_id.or_else(|| state.active_model_id()),
        body.system_prompt,
        body.messages,
    ) {
        Ok(conv) => write_json(stream, 201, &serde_json::to_value(conv).unwrap_or(Value::Null)),
        Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct PatchConvRequest {
    title: Option<String>,
    system_prompt: Option<Option<String>>,
    model_id: Option<Option<String>>,
    messages: Option<Vec<ChatMessage>>,
}

fn handle_patch_conversation(
    stream: &mut TcpStream,
    id: &str,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: PatchConvRequest = match serde_json::from_slice(&req.body) {
        Ok(b) => b,
        Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
    };
    match state.studio_store.patch_conversation(
        id,
        body.title,
        body.system_prompt,
        body.model_id,
        body.messages,
    ) {
        Ok(conv) => write_json(stream, 200, &serde_json::to_value(conv).unwrap_or(Value::Null)),
        Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
    }
}

fn handle_export_conversation(
    stream: &mut TcpStream,
    id: &str,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let fmt = req
        .query
        .get("format")
        .map(String::as_str)
        .unwrap_or("json");
    match fmt {
        "md" | "markdown" => match state.studio_store.export_markdown(id) {
            Ok(md) => write_response(
                stream,
                200,
                "text/markdown; charset=utf-8",
                &[("Content-Disposition", "attachment; filename=\"chat.md\"")],
                md.as_bytes(),
            ),
            Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
        },
        "json" => match state.studio_store.get_conversation(id) {
            Ok(conv) => write_json(stream, 200, &serde_json::to_value(conv).unwrap_or(Value::Null)),
            Err(e) => write_error(stream, map_error_status(&e), e.to_string()),
        },
        other => write_error(stream, 400, format!("unsupported export format '{other}'")),
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ChatStreamRequest {
    conversation_id: Option<String>,
    model_id: Option<String>,
    messages: Vec<ChatMessage>,
    prompt: Option<String>,
    system: Option<String>,
    system_prompt: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<usize>,
    max_tokens: Option<usize>,
    seed: Option<u64>,
    stop_sequences: Option<Vec<String>>,
    snn_mode: Option<SnnExecutionMode>,
    lif_beta: Option<f32>,
    lif_threshold: Option<f32>,
    adaptive_threshold_boost: Option<f32>,
    threshold_decay: Option<f32>,
    soft_reset: Option<bool>,
    timesteps: Option<usize>,
}

fn handle_chat_stream(
    stream: &mut TcpStream,
    req: &HttpRequest,
    state: &Arc<AppState>,
) -> std::io::Result<()> {
    let body: ChatStreamRequest = match serde_json::from_slice(&req.body) {
        Ok(b) => b,
        Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
    };

    // Optionally hot-load requested model_id if different from currently loaded.
    if let Some(ref req_model) = body.model_id {
        if state.active_model_id().as_deref() != Some(req_model.as_str()) {
            if let Err(e) = state.load_model(req_model, None, None, body.snn_mode) {
                return write_error(stream, map_error_status(&e), e.to_string());
            }
        }
    }

    let (model_id, model, max_ctx, default_lif, default_mode) = {
        let guard = state.active.lock().unwrap();
        match &*guard {
            Some(active) => (
                active.id.clone(),
                Arc::clone(&active.model),
                active.max_context,
                active.lif,
                active.snn_mode,
            ),
            None => {
                // Convenience: if caller did not load yet, return clear 409 so UI guides them.
                return write_error(
                    stream,
                    409,
                    "no SNN model is currently loaded; load an .infb model first via POST /api/models/load",
                );
            }
        }
    };

    let mut messages = body.messages;
    if messages.is_empty() {
        if let Some(p) = body.prompt {
            messages.push(ChatMessage::user(p));
        }
    }
    if messages.is_empty() {
        return write_error(stream, 400, "chat request requires non-empty messages or prompt");
    }

    let mut lif = default_lif;
    if let Some(v) = body.lif_beta {
        lif.beta = v;
    }
    if let Some(v) = body.lif_threshold {
        lif.base_threshold = v;
    }
    if let Some(v) = body.adaptive_threshold_boost {
        lif.adaptive_threshold_boost = v;
    }
    if let Some(v) = body.threshold_decay {
        lif.threshold_decay = v;
    }
    if let Some(v) = body.soft_reset {
        lif.soft_reset = v;
    }

    let gen_cfg = GenerationConfig {
        temperature: body.temperature.unwrap_or(0.7),
        top_p: body.top_p.unwrap_or(0.9),
        top_k: body.top_k.unwrap_or(40),
        repeat_penalty: body.repeat_penalty.unwrap_or(1.1),
        repeat_last_n: body.repeat_last_n.unwrap_or(64),
        max_tokens: body.max_tokens.unwrap_or(256),
        seed: body.seed.unwrap_or(42),
        stop_sequences: body.stop_sequences.unwrap_or_default(),
        snn_mode: body.snn_mode.unwrap_or(default_mode),
        lif,
        timesteps: body.timesteps.unwrap_or(1),
    };
    if let Err(e) = gen_cfg.validate() {
        return write_error(stream, 400, e.to_string());
    }

    let system_prompt = body.system_prompt.or(body.system);

    let _chat_guard = state.chat_lock.lock().unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    if let Ok(mut cslot) = state.chat_cancel.lock() {
        *cslot = Some(Arc::clone(&cancel));
    }

    let mut session = match model.new_session(max_ctx, gen_cfg.lif, gen_cfg.snn_mode) {
        Ok(s) => s,
        Err(e) => return write_error(stream, map_error_status(&e), e.to_string()),
    };

    begin_sse(stream)?;
    let mut full_reply = String::new();
    let mut stream_broken = false;

    let res = session.generate_chat(
        &messages,
        system_prompt.as_deref(),
        &gen_cfg,
        &cancel,
        |ev| {
            full_reply.push_str(&ev.text);
            let tok_json = serde_json::to_string(&json!({
                "token_id": ev.token_id,
                "text": ev.text,
                "step_index": ev.step_index,
                "decode_tok_s": ev.decode_tok_s,
                "spike_rate": ev.spike_rate,
            }))
            .unwrap_or_else(|_| "{}".into());

            if send_sse_event(stream, "token", &tok_json).is_err() {
                stream_broken = true;
                return false;
            }

            let tel_json = serde_json::to_string(&json!({
                "step_index": ev.step_index,
                "spike_rate": ev.spike_rate,
                "decode_tok_s": ev.decode_tok_s,
                "skipped_zero_ops": ev.step_metrics.skipped_zero_ops,
                "total_synapses": ev.step_metrics.total_synapses,
                "ternary_add_subs": ev.step_metrics.ternary_add_subs,
                "sparsity_ratio": ev.step_metrics.sparsity_ratio(),
                "active_spikes": ev.step_metrics.active_spikes,
                "layers": ev.layers,
            }))
            .unwrap_or_else(|_| "{}".into());

            if send_sse_event(stream, "telemetry", &tel_json).is_err() {
                stream_broken = true;
                return false;
            }
            true
        },
    );

    if let Ok(mut cslot) = state.chat_cancel.lock() {
        *cslot = None;
    }

    match res {
        Ok(metrics) => {
            // Persist updated conversation if `conversation_id` was supplied.
            if let Some(ref cid) = body.conversation_id {
                let mut updated_msgs = messages;
                updated_msgs.push(ChatMessage::assistant(full_reply.clone()));
                let _ = state.studio_store.patch_conversation(
                    cid,
                    None,
                    system_prompt.map(Some),
                    Some(Some(model_id.clone())),
                    Some(updated_msgs),
                );
            }
            if !stream_broken {
                let done_json = serde_json::to_string(&json!({
                    "model_id": model_id,
                    "text": full_reply,
                    "prompt_tokens": metrics.prompt_tokens,
                    "generated_tokens": metrics.generated_tokens,
                    "finish_reason": metrics.finish_reason,
                    "telemetry": {
                        "ttft_ms": metrics.ttft_ms,
                        "prefill_ms": metrics.prefill_ms,
                        "decode_ms": metrics.decode_ms,
                        "prefill_tok_s": metrics.prefill_tok_s,
                        "decode_tok_s": metrics.decode_tok_s,
                        "spike_rate": metrics.spike_rate,
                        "sparsity_ratio": metrics.sparsity_ratio,
                        "skipped_zero_ops": metrics.execution.skipped_zero_ops,
                        "total_synapses": metrics.execution.total_synapses,
                        "ternary_add_subs": metrics.execution.ternary_add_subs,
                        "active_spikes": metrics.execution.active_spikes,
                        "mmap_bytes": metrics.mmap_bytes,
                        "kv_cache_bytes": metrics.kv_cache_bytes,
                        "rss_bytes": metrics.rss_bytes,
                        "simd_backend": metrics.simd_backend.as_str(),
                        "snn_mode": metrics.snn_mode.as_str(),
                        "layers": metrics.layer_telemetry,
                    },
                    "metrics": metrics,
                }))
                .unwrap_or_else(|_| "{}".into());
                let _ = send_sse_event(stream, "done", &done_json);
            }
        }
        Err(err) => {
            if !stream_broken {
                let err_json = serde_json::to_string(&json!({ "error": err.to_string() }))
                    .unwrap_or_else(|_| "{}".into());
                let _ = send_sse_event(stream, "error", &err_json);
            }
        }
    }
    Ok(())
}

/// Ensures `ModelFormat` stays referenced cleanly in public API surface.
pub fn is_chat_ready_format(fmt: ModelFormat) -> bool {
    fmt == ModelFormat::Infb
}
