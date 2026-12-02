//! Pure-Rust Inferent Studio backend: curated Chromebook-ready GGUF catalog,
//! resumable SHA-256 HTTPS downloader with SSRF protection, local model & conversation store,
//! Chromebook hardware diagnostics (`doctor`), background conversion/download job manager,
//! and embedded zero-CDN ChatGPT-style PWA HTTP/SSE/CORS server.

#![forbid(unsafe_code)]

pub mod api;
pub mod catalog;
pub mod doctor;
pub mod downloader;
pub mod jobs;
pub mod store;

pub use api::{StudioConfig, StudioServer};
pub use catalog::{curated_catalog, find_catalog_entry, CatalogEntry, RamFit};
pub use doctor::{collect_system_info, SystemInfo};
pub use downloader::{
    compute_file_sha256, download_file_with_resume, download_file_with_resume_and_abort,
    resolve_hf_repo, validate_download_url, DownloadOptions, DownloadProgress, DownloadResult,
    HfFileInfo, HfRepoResolution,
};
pub use jobs::{InstallStageStep, JobKind, JobManager, JobSnapshot, JobStatus};
pub use store::{
    Conversation, ConversationSummary, LocalModelEntry, ModelFormat, ModelStore, StudioStore,
};
