//! Chromebook & Linux hardware diagnostics (`inferent doctor` & `GET /api/system/info`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;

use inferent_core::CACHE_LINE_SIZE;
use inferent_memory::page_size;
use inferent_snn::active_simd_backend;
use serde::{Deserialize, Serialize};

use crate::catalog::{curated_catalog, evaluate_ram_fit, RamFit};

/// Hardware, OS, Crostini, SIMD, memory, disk, and per-model RAM fit diagnostic snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemInfo {
    /// Engine semantic version.
    pub version: String,
    /// Target CPU architecture (`x86_64`, `aarch64`, etc.).
    pub arch: String,
    /// Target operating system (`android`, `linux`, `macos`, `windows`).
    pub os: String,
    /// Whether running natively on Android (including Googlebook OS).
    pub android: bool,
    /// Whether Googlebook OS (Android desktop laptop OS) markers were detected.
    pub googlebook_os: bool,
    /// Whether ChromeOS Linux (Crostini) markers were detected.
    pub crostini: bool,
    /// Alias preserved for clarity.
    pub crostini_detected: bool,
    /// Logical CPU cores available to this process.
    pub cores: usize,
    /// Alias for CPU cores.
    pub cpu_cores: usize,
    /// Highest runtime SIMD ISA detected (`avx512`, `avx2`, `neon`, `scalar`).
    pub simd: String,
    /// Alias for SIMD ISA.
    pub simd_backend: String,
    /// Cache-line alignment invariant in bytes (`64`).
    pub cache_line: usize,
    /// Alias for cache-line alignment.
    pub cache_line_bytes: usize,
    /// Detected OS virtual memory page size in bytes (4096 or 16384 on Android 15+/Googlebook OS).
    pub page_size: usize,
    /// Alias for page size.
    pub page_size_bytes: usize,
    /// Total host RAM in bytes (read from `/proc/meminfo` on Linux/Android).
    pub total_ram_bytes: u64,
    /// Available host RAM in bytes.
    pub avail_ram_bytes: u64,
    /// Total configured swap in bytes.
    pub swap_total_bytes: u64,
    /// Free disk space in bytes on the models directory filesystem.
    pub free_disk_bytes: u64,
    /// Models directory inspected.
    pub models_dir: String,
    /// Per-catalog-model RAM fit assessment (`recommended`, `tight`, `too_large`).
    pub model_fit_map: BTreeMap<String, RamFit>,
}

fn detect_android() -> bool {
    cfg!(target_os = "android")
        || std::env::consts::OS == "android"
        || Path::new("/system/build.prop").exists()
}

fn detect_googlebook_os(is_android: bool) -> bool {
    if !is_android {
        return false;
    }
    if std::env::var("INFERENT_GOOGLEBOOK_OS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return true;
    }
    if let Ok(prop) = std::fs::read_to_string("/system/build.prop") {
        let lower = prop.to_ascii_lowercase();
        if lower.contains("googlebook")
            || lower.contains("aluminium")
            || lower.contains("desktop")
        {
            return true;
        }
    }
    // Googlebook OS runs on x86_64 or arm64 Android laptops; default true on x86_64 Android.
    cfg!(target_arch = "x86_64")
}

fn detect_crostini() -> bool {
    if Path::new("/dev/.cros_milestone").exists()
        || Path::new("/opt/google/cros-containers").exists()
        || Path::new("/usr/bin/garcon-url-handler").exists()
    {
        return true;
    }
    if let Ok(os_release) = std::fs::read_to_string("/etc/os-release") {
        if os_release.to_ascii_lowercase().contains("cros") {
            return true;
        }
    }
    false
}

fn read_linux_meminfo() -> (u64, u64, u64) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    let mut swap_total = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(kib) = val_str.parse::<u64>() else {
            continue;
        };
        let bytes = kib.saturating_mul(1024);
        match key {
            "MemTotal:" => total = bytes,
            "MemAvailable:" => avail = bytes,
            "SwapTotal:" => swap_total = bytes,
            _ => {}
        }
    }
    (total, avail, swap_total)
}

fn parse_df_avail_bytes(stdout: &str) -> Option<u64> {
    let line = stdout.lines().nth(1)?;
    let cols: Vec<&str> = line.split_whitespace().collect();
    if cols.len() >= 4 {
        let avail_kib = cols[3].parse::<u64>().ok()?;
        return Some(avail_kib.saturating_mul(1024));
    }
    None
}

/// Queries available filesystem space in bytes using portable `df -Pk` / `df -k` without unsafe FFI.
pub fn free_disk_bytes_for_path(path: &Path) -> u64 {
    let probe = if path.exists() {
        path.to_path_buf()
    } else {
        path.parent()
            .filter(|p| p.exists())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| Path::new("/").to_path_buf())
    };
    for flag in ["-Pk", "-k"] {
        if let Ok(output) = std::process::Command::new("df")
            .arg(flag)
            .arg(&probe)
            .output()
        {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                if let Some(bytes) = parse_df_avail_bytes(&stdout) {
                    return bytes;
                }
            }
        }
    }
    0
}

/// Collects a full Googlebook OS (Android) / Linux hardware and RAM-fit diagnostic snapshot.
pub fn collect_system_info(models_dir: &Path) -> SystemInfo {
    let (total_ram_bytes, avail_ram_bytes, swap_total_bytes) = read_linux_meminfo();
    let free_disk_bytes = free_disk_bytes_for_path(models_dir);
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let android = detect_android();
    let googlebook_os = detect_googlebook_os(android);
    let crostini = detect_crostini();
    let simd = active_simd_backend().as_str().to_owned();
    let ps = page_size();

    let mut model_fit_map = BTreeMap::new();
    for entry in curated_catalog() {
        let fit = evaluate_ram_fit(entry.min_ram_mib, total_ram_bytes, avail_ram_bytes);
        model_fit_map.insert(entry.id, fit);
    }

    SystemInfo {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        os: std::env::consts::OS.to_owned(),
        android,
        googlebook_os,
        crostini,
        crostini_detected: crostini,
        cores,
        cpu_cores: cores,
        simd: simd.clone(),
        simd_backend: simd,
        cache_line: CACHE_LINE_SIZE,
        cache_line_bytes: CACHE_LINE_SIZE,
        page_size: ps,
        page_size_bytes: ps,
        total_ram_bytes,
        avail_ram_bytes,
        swap_total_bytes,
        free_disk_bytes,
        models_dir: models_dir.display().to_string(),
        model_fit_map,
    }
}
