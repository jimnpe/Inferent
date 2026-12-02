//! Local model storage (`~/.local/share/inferent/models/`) and persistent conversation
//! JSON storage (`~/.local/share/inferent/conversations/`) with strict path-traversal defense.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use inferent_core::{
    ChatMessage, ConversionReport, InferentError, LlmArchConfig, Result, METADATA_ARCH_TENSOR,
    METADATA_CONVERSION_TENSOR,
};
use inferent_memory::MappedWeights;
use serde::{Deserialize, Serialize};

use crate::doctor::free_disk_bytes_for_path;

/// Local model archive format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    /// Source GGUF archive ready for conversion.
    Gguf,
    /// Converted zero-copy 1.58-bit SNN `.infb` (`INF1` v1) archive ready for chat.
    Infb,
}

/// Metadata entry describing a single `.gguf` or `.infb` file in the local model store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalModelEntry {
    /// Safe filename identifier (unique within `models_dir`).
    pub id: String,
    /// Display name.
    pub name: String,
    /// Absolute path on disk.
    pub path: String,
    /// File format (`gguf` or `infb`).
    pub format: ModelFormat,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Last modification Unix timestamp in seconds.
    pub modified_unix_s: u64,
    /// True if all mapped tensors are 64-byte cache-line aligned.
    pub cache_aligned: bool,
    /// Parsed LLM architecture config when `.infb` contains `__inferent.arch.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<LlmArchConfig>,
    /// Embedded conversion quality report when `.infb` contains `__inferent.conversion.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversion: Option<ConversionReport>,
    /// Integrity verification label (`verified_sha256`, `unverified_no_upstream_hash`, `local_import`, `synthetic_micro`).
    pub integrity_status: String,
    /// Optional computed SHA-256 hex digest if recorded in sidecar metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// True if this `.infb` archive is a legacy 1-plane non-synthetic model with low SNR (`< 12 dB`).
    #[serde(default)]
    pub low_snr_1plane: bool,
    /// True if this `.infb` archive should be upgraded to a 5-plane balanced-ternary SNN.
    #[serde(default)]
    pub needs_upgrade: bool,
    /// Matching curated catalog model ID if this file corresponds to a curated catalog entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matching_catalog_id: Option<String>,
}

/// Sidecar metadata written next to downloaded/imported models (`<file>.meta.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelSidecarMeta {
    /// Integrity verification label.
    pub integrity_status: String,
    /// Recorded SHA-256 hex digest if computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Source catalog ID or URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Summary listing returned by `GET /api/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInventory {
    /// Directory storing local `.gguf` and `.infb` files.
    pub models_dir: String,
    /// Available disk bytes on the models filesystem.
    pub free_disk_bytes: u64,
    /// Total bytes occupied by `.gguf` and `.infb` files in `models_dir`.
    pub used_bytes: u64,
    /// Currently loaded active `.infb` model ID, if any.
    pub active_model_id: Option<String>,
    /// Discovered local model files sorted deterministically.
    pub models: Vec<LocalModelEntry>,
}

/// Validates a filename/model ID strictly against path traversal, separators, NULs, and control chars.
pub fn validate_safe_filename(name: &str) -> Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 180 {
        return Err(InferentError::InvalidConfig(
            "filename must be 1..=180 characters".into(),
        ));
    }
    if trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.contains("..")
        || trimmed.starts_with('.')
    {
        return Err(InferentError::InvalidConfig(format!(
            "forbidden path traversal or separator characters in filename '{trimmed}'"
        )));
    }
    let path = Path::new(trimmed);
    let mut comps = path.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => {
            return Err(InferentError::InvalidConfig(format!(
                "invalid single-component filename '{trimmed}'"
            )));
        }
    }
    if trimmed.chars().any(|c| c.is_control()) {
        return Err(InferentError::InvalidConfig(
            "filename must not contain control characters".into(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validates a safe conversation ID (alphanumeric, `-`, `_`).
pub fn validate_safe_id(id: &str) -> Result<String> {
    if id.is_empty()
        || id.len() > 96
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(InferentError::InvalidConfig(format!(
            "invalid identifier '{id}'"
        )));
    }
    Ok(id.to_owned())
}

/// Resolves default XDG data directory (`~/.local/share/inferent`).
pub fn default_data_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("inferent");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".local/share/inferent");
        }
    }
    PathBuf::from(".inferent")
}

/// Local model file store enforcing canonical path containment.
#[derive(Debug, Clone)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    /// Initializes a [`ModelStore`] rooted at `dir`, creating it if necessary.
    pub fn new(dir: impl AsRef<Path>) -> Result<Self> {
        let path = dir.as_ref().to_path_buf();
        fs::create_dir_all(&path)?;
        let canonical = fs::canonicalize(&path).unwrap_or(path);
        Ok(Self { root: canonical })
    }

    /// Root models directory path.
    #[inline]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves a validated model filename strictly inside `self.root`.
    pub fn resolve_path(&self, id: &str) -> Result<PathBuf> {
        let safe = validate_safe_filename(id)?;
        let candidate = self.root.join(&safe);
        // Verify parent canonicalization matches root to block symlink escapes.
        if let Some(parent) = candidate.parent() {
            let can_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            if can_parent != self.root {
                return Err(InferentError::InvalidConfig(
                    "path escapes models directory".into(),
                ));
            }
        }
        Ok(candidate)
    }

    /// Writes optional sidecar integrity metadata for `model_id`.
    pub fn write_sidecar(&self, model_id: &str, meta: &ModelSidecarMeta) -> Result<()> {
        let safe = validate_safe_filename(model_id)?;
        let sidecar_path = self.root.join(format!("{safe}.meta.json"));
        let bytes = serde_json::to_vec_pretty(meta)
            .map_err(|e| InferentError::InvalidFormat(format!("sidecar JSON error: {e}")))?;
        fs::write(sidecar_path, bytes)?;
        Ok(())
    }

    /// Reads optional sidecar metadata for `model_id`.
    pub fn read_sidecar(&self, model_id: &str) -> Option<ModelSidecarMeta> {
        let safe = validate_safe_filename(model_id).ok()?;
        let sidecar_path = self.root.join(format!("{safe}.meta.json"));
        let bytes = fs::read(sidecar_path).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    /// Inspects a single model file on disk without copying tensor weights.
    pub fn inspect_entry(&self, id: &str) -> Result<LocalModelEntry> {
        let path = self.resolve_path(id)?;
        if !path.is_file() {
            return Err(InferentError::TensorNotFound(format!(
                "model '{id}' not found"
            )));
        }
        let meta = fs::metadata(&path)?;
        let size_bytes = meta.len();
        let modified_unix_s = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let format = match ext.as_str() {
            "infb" => ModelFormat::Infb,
            "gguf" => ModelFormat::Gguf,
            _ => {
                return Err(InferentError::InvalidFormat(format!(
                    "unsupported model extension for '{id}'"
                )));
            }
        };

        let mut cache_aligned = false;
        let mut arch: Option<LlmArchConfig> = None;
        let mut conversion: Option<ConversionReport> = None;
        let mut display_name = id.to_owned();

        if let Ok(mapped) = MappedWeights::open(&path) {
            cache_aligned = mapped.alignment_report().all_cache_aligned();
            if format == ModelFormat::Infb {
                if let Ok(s) = mapped.tensor(METADATA_ARCH_TENSOR) {
                    if let Ok(bytes) = s.as_u8_bytes() {
                        if let Ok(parsed) = serde_json::from_slice::<LlmArchConfig>(bytes) {
                            display_name = parsed.name.clone();
                            arch = Some(parsed);
                        }
                    }
                }
                if let Ok(s) = mapped.tensor(METADATA_CONVERSION_TENSOR) {
                    if let Ok(bytes) = s.as_u8_bytes() {
                        conversion = serde_json::from_slice::<ConversionReport>(bytes).ok();
                    }
                }
            }
        }

        let sidecar = self.read_sidecar(id);
        let integrity_status = if let Some(ref sc) = sidecar {
            sc.integrity_status.clone()
        } else if arch.as_ref().is_some_and(|a| a.synthetic_micro_model) {
            "synthetic_micro".into()
        } else {
            "local_file".into()
        };

        let low_snr_1plane = format == ModelFormat::Infb
            && arch.as_ref().is_some_and(|a| {
                a.ternary_planes <= 1
                    && !a.synthetic_micro_model
                    && a.architecture != inferent_core::LlmArchitecture::BitNetB1_58
            })
            && conversion
                .as_ref()
                .and_then(|c| c.mean_snr_db)
                .is_some_and(|snr| snr < 12.0);
        let matching_catalog_id = Self::find_matching_catalog_id(id, conversion.as_ref());

        Ok(LocalModelEntry {
            id: id.to_owned(),
            name: display_name,
            path: path.display().to_string(),
            format,
            size_bytes,
            modified_unix_s,
            cache_aligned,
            arch,
            conversion,
            integrity_status,
            sha256: sidecar.and_then(|s| s.sha256),
            low_snr_1plane,
            needs_upgrade: low_snr_1plane,
            matching_catalog_id,
        })
    }

    /// Resolves a curated catalog ID matching `model_id` or its `ConversionReport::source_file`.
    pub fn find_matching_catalog_id(
        model_id: &str,
        conversion: Option<&ConversionReport>,
    ) -> Option<String> {
        let strip_ext = |s: &str| -> String {
            s.rsplit(['/', '\\'])
                .next()
                .unwrap_or(s)
                .trim_end_matches(".infb")
                .trim_end_matches(".INFB")
                .trim_end_matches(".gguf")
                .trim_end_matches(".GGUF")
                .to_ascii_lowercase()
        };
        let id_stem = strip_ext(model_id);
        let src_stem = conversion.map(|c| strip_ext(&c.source_file));

        for entry in crate::catalog::curated_catalog() {
            let cat_stem = strip_ext(&entry.filename);
            let cat_id_lower = entry.id.to_ascii_lowercase();
            if cat_stem == id_stem
                || cat_id_lower == id_stem
                || src_stem.as_ref().is_some_and(|s| s == &cat_stem || s == &cat_id_lower)
            {
                return Some(entry.id);
            }
        }
        None
    }

    /// Lists all `.gguf` and `.infb` models in the store along with disk usage.
    pub fn list_inventory(&self, active_model_id: Option<String>) -> Result<ModelInventory> {
        let mut models = Vec::new();
        let mut used_bytes = 0u64;

        if self.root.exists() {
            for entry in fs::read_dir(&self.root)? {
                let entry = entry?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let lower = fname.to_ascii_lowercase();
                if !lower.ends_with(".gguf") && !lower.ends_with(".infb") {
                    continue;
                }
                if let Ok(item) = self.inspect_entry(fname) {
                    used_bytes = used_bytes.saturating_add(item.size_bytes);
                    models.push(item);
                }
            }
        }
        models.sort_by(|a, b| a.id.cmp(&b.id));

        Ok(ModelInventory {
            models_dir: self.root.display().to_string(),
            free_disk_bytes: free_disk_bytes_for_path(&self.root),
            used_bytes,
            active_model_id,
            models,
        })
    }

    /// Deletes a model file (and its optional sidecar) safely inside `self.root`.
    pub fn delete_model(&self, id: &str) -> Result<()> {
        let path = self.resolve_path(id)?;
        if !path.is_file() {
            return Err(InferentError::TensorNotFound(format!(
                "model '{id}' not found"
            )));
        }
        fs::remove_file(&path)?;
        let sidecar = self.root.join(format!("{id}.meta.json"));
        let _ = fs::remove_file(sidecar);
        Ok(())
    }
}

/// Persistent chat conversation record saved under `<data_dir>/conversations/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    /// Unique conversation identifier.
    pub id: String,
    /// Editable conversation title.
    pub title: String,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at: u64,
    /// Optional model ID last used in this conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional system prompt override for this conversation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Ordered user/assistant messages.
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
}

/// Compact sidebar summary for `GET /api/conversations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationSummary {
    /// Conversation identifier.
    pub id: String,
    /// Title.
    pub title: String,
    /// Creation timestamp (Unix seconds).
    pub created_at: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at: u64,
    /// Number of messages.
    pub message_count: usize,
    /// Optional model ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
}

/// Persistent JSON conversation store.
#[derive(Debug, Clone)]
pub struct StudioStore {
    conversations_dir: PathBuf,
}

fn unix_now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn generate_conv_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("conv-{nanos:x}-{}", std::process::id())
}

impl StudioStore {
    /// Initializes persistent conversation storage under `<data_dir>/conversations`.
    pub fn new(data_dir: impl AsRef<Path>) -> Result<Self> {
        let conversations_dir = data_dir.as_ref().join("conversations");
        fs::create_dir_all(&conversations_dir)?;
        let canonical = fs::canonicalize(&conversations_dir).unwrap_or(conversations_dir);
        Ok(Self {
            conversations_dir: canonical,
        })
    }

    fn conv_path(&self, id: &str) -> Result<PathBuf> {
        let safe = validate_safe_id(id)?;
        Ok(self.conversations_dir.join(format!("{safe}.json")))
    }

    /// Creates and persists a new conversation.
    pub fn create_conversation(
        &self,
        title: Option<String>,
        model_id: Option<String>,
        system_prompt: Option<String>,
        initial_messages: Vec<ChatMessage>,
    ) -> Result<Conversation> {
        let now = unix_now_s();
        let conv = Conversation {
            id: generate_conv_id(),
            title: title
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| "New SNN Chat".into()),
            created_at: now,
            updated_at: now,
            model_id,
            system_prompt,
            messages: initial_messages,
        };
        self.save_conversation(&conv)?;
        Ok(conv)
    }

    /// Saves a conversation atomically to disk.
    pub fn save_conversation(&self, conv: &Conversation) -> Result<()> {
        let path = self.conv_path(&conv.id)?;
        let tmp = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(conv)
            .map_err(|e| InferentError::InvalidFormat(format!("conversation JSON error: {e}")))?;
        fs::write(&tmp, bytes)?;
        fs::rename(tmp, path)?;
        Ok(())
    }

    /// Loads a conversation by ID.
    pub fn get_conversation(&self, id: &str) -> Result<Conversation> {
        let path = self.conv_path(id)?;
        if !path.is_file() {
            return Err(InferentError::TensorNotFound(format!(
                "conversation '{id}' not found"
            )));
        }
        let bytes = fs::read(&path)?;
        serde_json::from_slice(&bytes)
            .map_err(|e| InferentError::InvalidFormat(format!("corrupt conversation JSON: {e}")))
    }

    /// Lists all saved conversations newest-first, optionally filtering by substring `query`.
    pub fn list_conversations(&self, query: Option<&str>) -> Result<Vec<ConversationSummary>> {
        let q = query.map(|s| s.to_ascii_lowercase());
        let mut items = Vec::new();
        for entry in fs::read_dir(&self.conversations_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(conv) = serde_json::from_slice::<Conversation>(&bytes) else {
                continue;
            };
            if let Some(ref needle) = q {
                if !needle.is_empty() {
                    let in_title = conv.title.to_ascii_lowercase().contains(needle);
                    let in_msgs = conv
                        .messages
                        .iter()
                        .any(|m| m.content.to_ascii_lowercase().contains(needle));
                    if !in_title && !in_msgs {
                        continue;
                    }
                }
            }
            items.push(ConversationSummary {
                id: conv.id,
                title: conv.title,
                created_at: conv.created_at,
                updated_at: conv.updated_at,
                message_count: conv.messages.len(),
                model_id: conv.model_id,
            });
        }
        items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
        Ok(items)
    }

    /// Updates a conversation's title, system prompt, model ID, or messages.
    pub fn patch_conversation(
        &self,
        id: &str,
        title: Option<String>,
        system_prompt: Option<Option<String>>,
        model_id: Option<Option<String>>,
        messages: Option<Vec<ChatMessage>>,
    ) -> Result<Conversation> {
        let mut conv = self.get_conversation(id)?;
        if let Some(t) = title {
            if !t.trim().is_empty() {
                conv.title = t.trim().to_owned();
            }
        }
        if let Some(sp) = system_prompt {
            conv.system_prompt = sp;
        }
        if let Some(mid) = model_id {
            conv.model_id = mid;
        }
        if let Some(msgs) = messages {
            conv.messages = msgs;
        }
        conv.updated_at = unix_now_s();
        self.save_conversation(&conv)?;
        Ok(conv)
    }

    /// Deletes a saved conversation by ID.
    pub fn delete_conversation(&self, id: &str) -> Result<()> {
        let path = self.conv_path(id)?;
        if !path.is_file() {
            return Err(InferentError::TensorNotFound(format!(
                "conversation '{id}' not found"
            )));
        }
        fs::remove_file(path)?;
        Ok(())
    }

    /// Exports a conversation as clean GitHub-flavored Markdown.
    pub fn export_markdown(&self, id: &str) -> Result<String> {
        let conv = self.get_conversation(id)?;
        let mut md = format!("# {}\n\n", conv.title);
        if let Some(ref m) = conv.model_id {
            md.push_str(&format!("- **Model**: `{m}`\n"));
        }
        if let Some(ref sys) = conv.system_prompt {
            if !sys.trim().is_empty() {
                md.push_str(&format!("- **System Prompt**: {}\n", sys.trim()));
            }
        }
        md.push('\n');
        for msg in &conv.messages {
            let role = match msg.role {
                inferent_core::ChatRole::System => "System",
                inferent_core::ChatRole::User => "User",
                inferent_core::ChatRole::Assistant => "Assistant",
            };
            md.push_str(&format!("## {role}\n\n{}\n\n", msg.content));
        }
        Ok(md)
    }
}
