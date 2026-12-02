//! Pure-Rust resumable HTTPS model downloader (ureq + rustls + ring + webpki-roots)
//! with strict SSRF protection, HTTP 206 resume, streaming SHA-256 verification,
//! atomic cancellation, and Hugging Face repository `.gguf` resolver.

#![forbid(unsafe_code)]

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use inferent_core::{InferentError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::store::{validate_safe_filename, ModelSidecarMeta, ModelStore};

const MAX_REDIRECTS: usize = 10;
const MAX_TRANSIENT_RETRIES: usize = 2;
const CHUNK_SIZE: usize = 64 * 1024;
const PROGRESS_EMIT_INTERVAL_MS: u128 = 120;

/// Options for [`download_file_with_resume`].
#[derive(Debug, Clone)]
pub struct DownloadOptions {
    /// Target HTTPS URL (or loopback HTTP URL ONLY when `INFERENT_ALLOW_LOOPBACK_DOWNLOADS=1`).
    pub url: String,
    /// Destination directory (typically `ModelStore::root()`).
    pub dest_dir: PathBuf,
    /// Safe target filename (must end with `.gguf`).
    pub filename: String,
    /// Optional expected lowercase hex SHA-256 digest for integrity verification.
    pub expected_sha256: Option<String>,
    /// Optional explicit override for loopback testing (otherwise read from env var).
    pub allow_loopback_override: Option<bool>,
}

/// Live streaming progress telemetry emitted during downloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadProgress {
    /// Bytes stored locally so far.
    pub bytes_downloaded: u64,
    /// Total expected bytes if provided by server (`Content-Length` / `Content-Range`).
    pub total_bytes: Option<u64>,
    /// Progress fraction in `[0.0, 1.0]` when `total_bytes` is known.
    pub fraction: f32,
    /// Smoothed EWMA transfer speed in bytes/second.
    pub speed_bps: f64,
    /// Estimated seconds remaining when `total_bytes` and `speed_bps` are known.
    pub eta_seconds: Option<f64>,
    /// Whether this download resumed an existing `.part` file via HTTP 206.
    pub resumed: bool,
    /// Byte offset resumed from when `resumed == true` (`0` for fresh downloads).
    pub resumed_from_bytes: u64,
    /// HTTP response status code (`200` or `206`).
    pub http_status: u16,
    /// Active transfer phase (`"downloading"` or `"verifying"`).
    pub phase: String,
}

/// Final verified result returned after a successful download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadResult {
    /// Final file path on disk.
    pub path: PathBuf,
    /// Safe filename identifier.
    pub filename: String,
    /// Total verified file size in bytes.
    pub bytes: u64,
    /// Computed lowercase hex SHA-256 digest.
    pub sha256: String,
    /// Integrity status (`verified_sha256` or `unverified_no_upstream_hash`).
    pub integrity_status: String,
    /// Whether an existing `.part` file was resumed via HTTP 206.
    pub resumed: bool,
    /// Byte offset resumed from (`0` for fresh downloads).
    pub resumed_from_bytes: u64,
    /// HTTP status code received (`200` or `206`).
    pub http_status: u16,
}

/// Single `.gguf` file entry discovered via Hugging Face repo resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfFileInfo {
    /// Relative path in repository (e.g., `SmolLM2-135M-Instruct-Q8_0.gguf`).
    pub rfilename: String,
    /// Safe local filename basename.
    pub filename: String,
    /// Direct download URL.
    pub download_url: String,
    /// File size in bytes if reported by Hugging Face API.
    pub size: Option<u64>,
    /// Alias of `size` in bytes.
    pub size_bytes: Option<u64>,
    /// Git LFS SHA-256 hex digest if reported by Hugging Face API.
    pub sha256: Option<String>,
}

/// Response payload for `GET /api/hf/resolve?repo=owner/repo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfRepoResolution {
    /// Repository slug (`owner/repo`).
    pub repo: String,
    /// Whether Hugging Face marks this repository as gated (requires auth/license acceptance).
    pub gated: bool,
    /// Discovered `.gguf` files in the repository.
    pub files: Vec<HfFileInfo>,
}

/// Returns `true` if `INFERENT_ALLOW_LOOPBACK_DOWNLOADS=1` (explicit local test opt-in).
pub fn env_allows_loopback() -> bool {
    std::env::var("INFERENT_ALLOW_LOOPBACK_DOWNLOADS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
struct ParsedUrl {
    scheme: String,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedUrl> {
    let trimmed = raw.trim();
    let (scheme, rest) = trimmed.split_once("://").ok_or_else(|| {
        InferentError::InvalidConfig(format!("URL missing scheme (expected https://): '{trimmed}'"))
    })?;
    let scheme_lower = scheme.to_ascii_lowercase();
    let (authority, path_and_query) = match rest.find(['/', '?', '#']) {
        Some(idx) if rest.as_bytes()[idx] == b'/' => (&rest[..idx], rest[idx..].to_owned()),
        Some(idx) => (&rest[..idx], format!("/{}", &rest[idx..])),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(InferentError::InvalidConfig(
            "URL authority must not be empty or contain credentials".into(),
        ));
    }

    let (host, port_opt) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let end = after_bracket.find(']').ok_or_else(|| {
            InferentError::InvalidConfig("malformed IPv6 host in URL".into())
        })?;
        let h = &after_bracket[..end];
        let rem = &after_bracket[end + 1..];
        let port = if let Some(p_str) = rem.strip_prefix(':') {
            Some(p_str.parse::<u16>().map_err(|_| {
                InferentError::InvalidConfig(format!("invalid port in URL: '{p_str}'"))
            })?)
        } else if rem.is_empty() {
            None
        } else {
            return Err(InferentError::InvalidConfig("malformed URL authority".into()));
        };
        (h.to_owned(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str.parse::<u16>().map_err(|_| {
            InferentError::InvalidConfig(format!("invalid port in URL: '{p_str}'"))
        })?;
        (h.to_owned(), Some(port))
    } else {
        (authority.to_owned(), None)
    };

    if host.is_empty() {
        return Err(InferentError::InvalidConfig("URL host must not be empty".into()));
    }
    let default_port = if scheme_lower == "http" { 80 } else { 443 };
    Ok(ParsedUrl {
        scheme: scheme_lower,
        host,
        port: port_opt.unwrap_or(default_port),
        path_and_query,
    })
}

fn is_forbidden_ip(ip: IpAddr, allow_loopback: bool) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4, allow_loopback),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_forbidden_ipv4(mapped, allow_loopback);
            }
            if v6.is_loopback() {
                return !allow_loopback;
            }
            is_forbidden_ipv6(v6)
        }
    }
}

fn is_forbidden_ipv4(v4: Ipv4Addr, allow_loopback: bool) -> bool {
    let o = v4.octets();
    if v4.is_loopback() {
        return !allow_loopback;
    }
    v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        // CGNAT 100.64.0.0/10
        || (o[0] == 100 && (o[1] & 0b1100_0000) == 64)
        // Reserved / benchmarking / documentation ranges
        || o[0] == 0
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
        || o[0] >= 240
}

fn is_forbidden_ipv6(v6: Ipv6Addr) -> bool {
    let segs = v6.segments();
    v6.is_unspecified()
        || v6.is_multicast()
        // ULA fc00::/7
        || (segs[0] & 0xFE00) == 0xFC00
        // Link-local fe80::/10
        || (segs[0] & 0xFFC0) == 0xFE80
}

/// Validates a download or redirect URL against strict SSRF & scheme rules.
///
/// Rejects non-HTTPS schemes (except loopback HTTP when `allow_loopback == true`),
/// private/link-local/metadata/multicast/unspecified IPs, and unresolvable hosts.
pub fn validate_download_url(raw_url: &str, allow_loopback: bool) -> Result<()> {
    let parsed = parse_http_url(raw_url)?;
    let is_loopback_host = parsed.host.eq_ignore_ascii_case("localhost")
        || parsed.host == "127.0.0.1"
        || parsed.host == "::1";

    match parsed.scheme.as_str() {
        "https" => {}
        "http" if allow_loopback && is_loopback_host => {}
        other => {
            return Err(InferentError::InvalidConfig(format!(
                "blocked URL scheme '{other}' (only HTTPS is permitted)"
            )));
        }
    }

    // Direct IP literal check before DNS lookup.
    if let Ok(ip) = parsed.host.parse::<IpAddr>() {
        if is_forbidden_ip(ip, allow_loopback) {
            return Err(InferentError::InvalidConfig(format!(
                "SSRF protection blocked private/local IP address {ip}"
            )));
        }
        return Ok(());
    }

    // Resolve DNS and inspect ALL returned addresses.
    let addrs = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .map_err(|e| {
            InferentError::InvalidConfig(format!(
                "failed to resolve download host '{}': {e}",
                parsed.host
            ))
        })?;

    let mut resolved_any = false;
    for sock in addrs {
        resolved_any = true;
        if is_forbidden_ip(sock.ip(), allow_loopback) {
            return Err(InferentError::InvalidConfig(format!(
                "SSRF protection blocked host '{}' resolving to forbidden IP {}",
                parsed.host,
                sock.ip()
            )));
        }
    }
    if !resolved_any {
        return Err(InferentError::InvalidConfig(format!(
            "download host '{}' resolved to zero addresses",
            parsed.host
        )));
    }
    Ok(())
}

fn build_ureq_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(10)))
        .timeout_connect(Some(Duration::from_secs(12)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(15)))
        .user_agent(concat!("inferent-studio/", env!("CARGO_PKG_VERSION")))
        .build();
    ureq::Agent::new_with_config(config)
}

fn resolve_redirect_url(current_url: &str, location: &str) -> Result<String> {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return Ok(loc.to_owned());
    }
    let base = parse_http_url(current_url)?;
    let port_part = if (base.scheme == "https" && base.port == 443)
        || (base.scheme == "http" && base.port == 80)
    {
        String::new()
    } else {
        format!(":{}", base.port)
    };
    let host_part = if base.host.contains(':') {
        format!("[{}]", base.host)
    } else {
        base.host
    };
    if loc.starts_with('/') {
        Ok(format!("{}://{}{}{}", base.scheme, host_part, port_part, loc))
    } else {
        let dir = match base.path_and_query.rfind('/') {
            Some(idx) => &base.path_and_query[..=idx],
            None => "/",
        };
        Ok(format!(
            "{}://{}{}{}{}",
            base.scheme, host_part, port_part, dir, loc
        ))
    }
}

fn send_get_validated(
    agent: &ureq::Agent,
    initial_url: &str,
    range_header: Option<&str>,
    allow_loopback: bool,
    cancel: Option<&AtomicBool>,
) -> Result<ureq::http::Response<ureq::Body>> {
    let mut current_url = initial_url.to_owned();
    for _hop in 0..=MAX_REDIRECTS {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(InferentError::InvalidConfig(
                "download cancelled by user".into(),
            ));
        }
        validate_download_url(&current_url, allow_loopback)?;
        let mut req = agent.get(&current_url);
        if let Some(range) = range_header {
            req = req.header("Range", range);
        }
        let resp = req.call().map_err(|e| {
            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                InferentError::InvalidConfig("download cancelled by user".into())
            } else {
                InferentError::InvalidFormat(format!("HTTP GET failed: {e}"))
            }
        })?;
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(InferentError::InvalidConfig(
                "download cancelled by user".into(),
            ));
        }
        let status = resp.status().as_u16();
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let loc = resp
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| {
                    InferentError::InvalidFormat("HTTP redirect missing Location header".into())
                })?;
            current_url = resolve_redirect_url(&current_url, loc)?;
            continue;
        }
        return Ok(resp);
    }
    Err(InferentError::InvalidFormat(format!(
        "exceeded maximum HTTP redirects ({MAX_REDIRECTS})"
    )))
}

fn parse_content_range_total(header_val: &str) -> Option<u64> {
    // Format: "bytes 100-199/500" or "bytes */500"
    let (_, total_str) = header_val.rsplit_once('/')?;
    total_str.trim().parse::<u64>().ok()
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use core::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Computes the exact lowercase hex SHA-256 digest of a file on disk using 64 KiB streaming reads.
pub fn compute_file_sha256(path: &Path) -> Result<String> {
    sha256_file_cancellable(path, None)
}

fn sha256_file_cancellable(path: &Path, cancel: Option<&AtomicBool>) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; CHUNK_SIZE];
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(InferentError::InvalidConfig(
                "download cancelled by user".into(),
            ));
        }
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

/// Streams a model download to `<dest_dir>/<filename>` with HTTP 206 resume on `.part`,
/// SSRF & redirect protection, SHA-256 verification, and 64 KiB-chunk atomic cancellation.
pub fn download_file_with_resume(
    opts: &DownloadOptions,
    cancel: &AtomicBool,
    on_progress: impl FnMut(DownloadProgress),
) -> Result<DownloadResult> {
    download_file_with_resume_and_abort(opts, cancel, |_| {}, on_progress)
}

/// Identical to [`download_file_with_resume`], but additionally exposes the per-download
/// [`ureq::Agent`] handle via `on_agent` so callers can invoke [`ureq::Agent::shutdown`]
/// from another thread to interrupt blocked TCP/TLS reads immediately upon cancellation.
pub fn download_file_with_resume_and_abort(
    opts: &DownloadOptions,
    cancel: &AtomicBool,
    mut on_agent: impl FnMut(ureq::Agent),
    mut on_progress: impl FnMut(DownloadProgress),
) -> Result<DownloadResult> {
    let safe_name = validate_safe_filename(&opts.filename)?;
    if !safe_name.to_ascii_lowercase().ends_with(".gguf") {
        return Err(InferentError::InvalidConfig(format!(
            "downloaded model filename '{safe_name}' must end with .gguf"
        )));
    }
    let allow_loopback = opts
        .allow_loopback_override
        .unwrap_or_else(env_allows_loopback);
    validate_download_url(&opts.url, allow_loopback)?;

    if cancel.load(Ordering::SeqCst) {
        return Err(InferentError::InvalidConfig(
            "download cancelled before start".into(),
        ));
    }

    fs::create_dir_all(&opts.dest_dir)?;
    let final_path = opts.dest_dir.join(&safe_name);
    let part_path = opts.dest_dir.join(format!("{safe_name}.part"));

    let initial_existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let mut ever_resumed = false;
    let mut initial_resumed_from = 0u64;
    let mut last_http_status = 200u16;
    let mut downloaded = initial_existing_len;
    let mut known_total: Option<u64> = None;
    let mut streaming_hasher: Option<Sha256> = None;
    let started = Instant::now();
    let mut ewma_speed_bps: f64 = 0.0;

    for attempt in 0..=MAX_TRANSIENT_RETRIES {
        if cancel.load(Ordering::SeqCst) {
            let _ = fs::remove_file(&part_path);
            return Err(InferentError::InvalidConfig(
                "download cancelled by user".into(),
            ));
        }

        let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let range_header = if existing_len > 0 {
            Some(format!("bytes={existing_len}-"))
        } else {
            None
        };

        let agent = build_ureq_agent();
        on_agent(agent.clone());

        let mut resp = send_get_validated(
            &agent,
            &opts.url,
            range_header.as_deref(),
            allow_loopback,
            Some(cancel),
        )?;
        let status = resp.status().as_u16();

        // Handle 416 Range Not Satisfiable by retrying fresh from byte 0.
        if status == 416 && existing_len > 0 {
            let _ = fs::remove_file(&part_path);
            resp = send_get_validated(&agent, &opts.url, None, allow_loopback, Some(cancel))?;
        }

        let status = resp.status().as_u16();
        if status != 200 && status != 206 {
            return Err(InferentError::InvalidFormat(format!(
                "download server returned HTTP {status}"
            )));
        }

        last_http_status = status;
        let resumed = status == 206 && existing_len > 0;
        if resumed && !ever_resumed {
            ever_resumed = true;
            initial_resumed_from = existing_len;
        }
        let total_bytes = if resumed {
            resp.headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total)
                .or_else(|| {
                    resp.headers()
                        .get("content-length")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                        .map(|rem| existing_len.saturating_add(rem))
                })
        } else {
            resp.headers()
                .get("content-length")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
        };
        if total_bytes.is_some() {
            known_total = total_bytes;
        }

        let mut file = if resumed {
            let mut f = OpenOptions::new().create(true).append(true).open(&part_path)?;
            f.seek(SeekFrom::End(0))?;
            f
        } else {
            // Server ignored Range and replied 200 OK — truncate `.part` cleanly from 0!
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&part_path)?
        };

        let start_offset = if resumed { existing_len } else { 0 };
        downloaded = start_offset;
        streaming_hasher = if !resumed && attempt == 0 {
            Some(Sha256::new())
        } else {
            None
        };

        let mut last_emit = Instant::now();
        let mut last_window_time = Instant::now();
        let mut last_window_bytes = downloaded;
        let mut emitted_first = false;
        let mut attempt_bytes = 0u64;

        let mut reader = resp.body_mut().as_reader();
        let mut buf = vec![0u8; CHUNK_SIZE];
        let mut retryable_err: Option<std::io::Error> = None;

        loop {
            if cancel.load(Ordering::SeqCst) {
                drop(file);
                let _ = fs::remove_file(&part_path);
                return Err(InferentError::InvalidConfig(
                    "download cancelled by user".into(),
                ));
            }

            let n = match reader.read(&mut buf) {
                Ok(n) => n,
                Err(io_err) => {
                    if cancel.load(Ordering::SeqCst) {
                        drop(file);
                        let _ = fs::remove_file(&part_path);
                        return Err(InferentError::InvalidConfig(
                            "download cancelled by user".into(),
                        ));
                    }
                    retryable_err = Some(io_err);
                    break;
                }
            };

            if cancel.load(Ordering::SeqCst) {
                drop(file);
                let _ = fs::remove_file(&part_path);
                return Err(InferentError::InvalidConfig(
                    "download cancelled by user".into(),
                ));
            }
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            if let Some(ref mut h) = streaming_hasher {
                h.update(&buf[..n]);
            }
            downloaded = downloaded.saturating_add(n as u64);
            attempt_bytes = attempt_bytes.saturating_add(n as u64);

            let should_emit =
                !emitted_first || last_emit.elapsed().as_millis() >= PROGRESS_EMIT_INTERVAL_MS;
            if should_emit {
                let now = Instant::now();
                let win_dt = now.duration_since(last_window_time).as_secs_f64();
                let win_bytes = downloaded.saturating_sub(last_window_bytes);
                let elapsed_s = started.elapsed().as_secs_f64().max(1e-6);
                let session_bytes = downloaded.saturating_sub(initial_resumed_from);
                let avg_bps = (session_bytes as f64) / elapsed_s;
                let inst_bps = if win_dt >= 0.02 && win_bytes > 0 {
                    (win_bytes as f64) / win_dt
                } else {
                    avg_bps
                };
                ewma_speed_bps = if ewma_speed_bps <= 0.0 {
                    inst_bps
                } else {
                    0.35 * inst_bps + 0.65 * ewma_speed_bps
                };
                let fraction = known_total
                    .filter(|&t| t > 0)
                    .map(|t| ((downloaded as f64) / (t as f64)).clamp(0.0, 1.0) as f32)
                    .unwrap_or(0.0);
                let eta_seconds = known_total.and_then(|t| {
                    if ewma_speed_bps > 1.0 && t >= downloaded {
                        Some(((t - downloaded) as f64) / ewma_speed_bps)
                    } else {
                        None
                    }
                });
                on_progress(DownloadProgress {
                    bytes_downloaded: downloaded,
                    total_bytes: known_total,
                    fraction,
                    speed_bps: ewma_speed_bps,
                    eta_seconds,
                    resumed: ever_resumed,
                    resumed_from_bytes: initial_resumed_from,
                    http_status: last_http_status,
                    phase: "downloading".into(),
                });
                emitted_first = true;
                last_emit = now;
                last_window_time = now;
                last_window_bytes = downloaded;
            }
        }
        file.flush()?;
        drop(file);

        if let Some(io_err) = retryable_err {
            if attempt < MAX_TRANSIENT_RETRIES && attempt_bytes > 0 {
                // Transient socket timeout/reset after making progress: resume cleanly via HTTP 206.
                continue;
            }
            return Err(InferentError::Io(io_err));
        }

        // Check for premature EOF when server provided an explicit Content-Length.
        if let Some(expected_total) = known_total {
            if downloaded < expected_total {
                if attempt < MAX_TRANSIENT_RETRIES && attempt_bytes > 0 {
                    continue;
                }
                return Err(InferentError::InvalidFormat(format!(
                    "download truncated: received {downloaded} of {expected_total} bytes"
                )));
            }
        }

        break;
    }

    if cancel.load(Ordering::SeqCst) {
        let _ = fs::remove_file(&part_path);
        return Err(InferentError::InvalidConfig(
            "download cancelled by user".into(),
        ));
    }

    // Emit explicit verifying transition event before cryptographic SHA-256 verification.
    let elapsed_s = started.elapsed().as_secs_f64().max(1e-6);
    let session_bytes = downloaded.saturating_sub(initial_resumed_from);
    let final_speed = if ewma_speed_bps > 0.0 {
        ewma_speed_bps
    } else {
        (session_bytes as f64) / elapsed_s
    };
    on_progress(DownloadProgress {
        bytes_downloaded: downloaded,
        total_bytes: known_total.or(Some(downloaded)),
        fraction: 1.0,
        speed_bps: final_speed,
        eta_seconds: Some(0.0),
        resumed: ever_resumed,
        resumed_from_bytes: initial_resumed_from,
        http_status: last_http_status,
        phase: "verifying".into(),
    });

    // Compute exact full-file SHA-256 (streaming for fresh downloads, full pass for resumed `.part`).
    let actual_sha = match streaming_hasher {
        Some(h) => hex_encode(&h.finalize()),
        None => match sha256_file_cancellable(&part_path, Some(cancel)) {
            Ok(h) => h,
            Err(e) => {
                if cancel.load(Ordering::SeqCst) {
                    let _ = fs::remove_file(&part_path);
                }
                return Err(e);
            }
        },
    };

    let integrity_status = if let Some(ref expected) = opts.expected_sha256 {
        let norm_expected = expected.trim().to_ascii_lowercase();
        if actual_sha != norm_expected {
            let _ = fs::remove_file(&part_path);
            return Err(InferentError::InvalidFormat(format!(
                "SHA-256 integrity mismatch for '{safe_name}': expected {norm_expected}, got {actual_sha}"
            )));
        }
        "verified_sha256".to_owned()
    } else {
        "unverified_no_upstream_hash".to_owned()
    };

    // Quick GGUF magic check so corrupted HTML error pages aren't accepted as `.gguf`.
    {
        let mut probe = [0u8; 4];
        let mut f = File::open(&part_path)?;
        let n = f.read(&mut probe)?;
        if n < 4 || &probe != b"GGUF" {
            let _ = fs::remove_file(&part_path);
            return Err(InferentError::InvalidMagic {
                expected: "GGUF",
                found: probe,
            });
        }
    }

    fs::rename(&part_path, &final_path)?;

    if let Ok(store) = ModelStore::new(&opts.dest_dir) {
        let _ = store.write_sidecar(
            &safe_name,
            &ModelSidecarMeta {
                integrity_status: integrity_status.clone(),
                sha256: Some(actual_sha.clone()),
                source: Some(opts.url.clone()),
            },
        );
    }

    Ok(DownloadResult {
        path: final_path,
        filename: safe_name,
        bytes: downloaded,
        sha256: actual_sha,
        integrity_status,
        resumed: ever_resumed,
        resumed_from_bytes: initial_resumed_from,
        http_status: last_http_status,
    })
}

/// Validates a Hugging Face `owner/repo` slug strictly.
pub fn validate_hf_repo_slug(repo: &str) -> Result<String> {
    let trimmed = repo.trim().trim_matches('/');
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(InferentError::InvalidConfig(format!(
            "invalid Hugging Face repository '{repo}' (expected 'owner/repo')"
        )));
    }
    for part in &parts {
        if part.contains("..")
            || !part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err(InferentError::InvalidConfig(format!(
                "invalid characters in Hugging Face repository '{repo}'"
            )));
        }
    }
    Ok(format!("{}/{}", parts[0], parts[1]))
}

/// Resolves all `.gguf` files, sizes, LFS SHA-256 hashes, and gated status from a Hugging Face repo.
pub fn resolve_hf_repo(repo: &str, allow_loopback_override: Option<bool>) -> Result<HfRepoResolution> {
    let slug = validate_hf_repo_slug(repo)?;
    let allow_loopback = allow_loopback_override.unwrap_or_else(env_allows_loopback);
    let base = if allow_loopback {
        std::env::var("INFERENT_HF_API_BASE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "https://huggingface.co".into())
    } else {
        "https://huggingface.co".into()
    };
    let base_trimmed = base.trim_end_matches('/');
    let api_url = format!("{base_trimmed}/api/models/{slug}?blobs=true");
    validate_download_url(&api_url, allow_loopback)?;

    let agent = build_ureq_agent();
    let mut resp = send_get_validated(&agent, &api_url, None, allow_loopback, None)?;
    let status = resp.status().as_u16();
    if status != 200 {
        return Err(InferentError::InvalidFormat(format!(
            "Hugging Face API returned HTTP {status} for '{slug}'"
        )));
    }

    let payload: serde_json::Value = resp
        .body_mut()
        .read_json()
        .map_err(|e| InferentError::InvalidFormat(format!("invalid HF API JSON: {e}")))?;

    let gated = match payload.get("gated") {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => !s.is_empty() && s != "false",
        _ => false,
    };

    let mut files = Vec::new();
    if let Some(siblings) = payload.get("siblings").and_then(|v| v.as_array()) {
        for sib in siblings {
            let Some(rfilename) = sib.get("rfilename").and_then(|v| v.as_str()) else {
                continue;
            };
            if !rfilename.to_ascii_lowercase().ends_with(".gguf") {
                continue;
            }
            let basename = rfilename.rsplit('/').next().unwrap_or(rfilename);
            let Ok(safe_filename) = validate_safe_filename(basename) else {
                continue;
            };
            let lfs = sib.get("lfs");
            let size_bytes = sib
                .get("size")
                .and_then(|v| v.as_u64())
                .or_else(|| lfs.and_then(|l| l.get("size")).and_then(|v| v.as_u64()));
            let sha256 = lfs
                .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                .and_then(|v| v.as_str())
                .map(|s| s.strip_prefix("sha256:").unwrap_or(s).to_ascii_lowercase());

            files.push(HfFileInfo {
                rfilename: rfilename.to_owned(),
                filename: safe_filename,
                download_url: format!("{base_trimmed}/{slug}/resolve/main/{rfilename}"),
                size: size_bytes,
                size_bytes,
                sha256,
            });
        }
    }

    Ok(HfRepoResolution {
        repo: slug,
        gated,
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_blocks_http_private_loopback_and_metadata_ips() {
        assert!(validate_download_url("http://example.com/a.gguf", false).is_err());
        assert!(validate_download_url("file:///etc/passwd", false).is_err());
        assert!(validate_download_url("https://127.0.0.1/a.gguf", false).is_err());
        assert!(validate_download_url("https://[::1]/a.gguf", false).is_err());
        assert!(validate_download_url("https://169.254.169.254/latest/meta-data", false).is_err());
        assert!(validate_download_url("https://10.0.0.1/model.gguf", false).is_err());
        assert!(validate_download_url("https://192.168.1.5/model.gguf", false).is_err());
        assert!(validate_download_url("https://172.16.0.1/model.gguf", false).is_err());
        assert!(validate_download_url("https://100.64.0.1/model.gguf", false).is_err());

        // Even with loopback opt-in, cloud metadata & RFC1918 remain strictly blocked!
        assert!(validate_download_url("http://127.0.0.1:8080/a.gguf", true).is_ok());
        assert!(validate_download_url("https://169.254.169.254/latest", true).is_err());
        assert!(validate_download_url("https://10.0.0.5/model.gguf", true).is_err());
    }
}
