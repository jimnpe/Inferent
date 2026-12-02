//! Pure-Rust GPT-2 Byte-BPE and SentencePiece tokenizers, incremental streaming UTF-8
//! decoder, chat template formatter, and context-window manager.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use inferent_core::{
    ChatMessage, ChatRole, InferentError, Result, TokenizerKind, TokenizerMetadata,
};
use regex::Regex;

/// Supported chat prompt templates detected automatically from tokenizer metadata or selected explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateStyle {
    /// `<|im_start|>role\ncontent<|im_end|>\n` (SmolLM2, Qwen2/2.5/3, BitNet).
    ChatMl,
    /// `<|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>` (Llama 3).
    Llama3,
    /// `<|system|>\n...</s>\n<|user|>\n...</s>\n<|assistant|>\n` (TinyLlama / Zephyr).
    Zephyr,
    /// `<|system|>\n...<|end|>\n<|user|>\n...<|end|>\n<|assistant|>\n` (Phi-3 / Phi-3.5).
    Phi3,
    /// `<s>[INST] <<SYS>>\n...\n<</SYS>>\n\n... [/INST]` (Llama 2).
    Llama2,
    /// `<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n` (Gemma / Gemma 2).
    Gemma,
    /// `Human: ...\n\nBITNETAssistant: ...` (Microsoft BitNet b1.58 2B-4T).
    BitNet,
    /// Plain `System:/User:/Assistant:` fallback when no structured template markers exist.
    Generic,
}

/// Pure-Rust embedded tokenizer supporting GPT-2 Byte-BPE and SentencePiece vocabularies.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    meta: TokenizerMetadata,
    token_to_id: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    pre_regex: Regex,
    stop_ids: Vec<u32>,
}

/// Canonical GPT-2 reversible byte-to-Unicode bijection.
fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (b, c_u32) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c_u32).expect("valid GPT-2 unicode codepoint");
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

fn build_pre_tokenizer_regex(pre: Option<&str>) -> Regex {
    // Pure linear-time Rust `regex` patterns (no lookahead/backreferences) compatible with
    // SmolLM2, Qwen2/3, Llama-3, and GPT-2 BPE chunking.
    let pattern = match pre.unwrap_or("").to_ascii_lowercase().as_str() {
        "qwen2" | "qwen3" | "llama3" | "llama-bpe" | "smollm" | "smollm2" => {
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+"
        }
        _ => {
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"
        }
    };
    Regex::new(pattern).expect("static pre-tokenizer regex is valid")
}

fn parse_sp_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

impl Tokenizer {
    /// Constructs a [`Tokenizer`] from [`TokenizerMetadata`] embedded in `__inferent.tokenizer.json`.
    pub fn from_metadata(meta: &TokenizerMetadata) -> Result<Self> {
        if meta.tokens.is_empty() {
            return Err(InferentError::InvalidConfig(
                "TokenizerMetadata must contain at least one token".into(),
            ));
        }

        let mut token_to_id = HashMap::with_capacity(meta.tokens.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in meta.tokens.iter().enumerate() {
            let id = idx as u32;
            token_to_id.entry(tok.clone()).or_insert(id);

            let ttype = meta.token_types.get(idx).copied().unwrap_or(1);
            let is_special_type = ttype == 3 || ttype == 4; // GGUF CONTROL (3) or USER_DEFINED (4)
            let looks_special = (tok.starts_with("<|") && tok.ends_with("|>"))
                || matches!(
                    tok.as_str(),
                    "<s>"
                        | "</s>"
                        | "<unk>"
                        | "<pad>"
                        | "<bos>"
                        | "<eos>"
                        | "<start_of_turn>"
                        | "<end_of_turn>"
                        | "<｜end▁of▁sentence｜>"
                );
            if !tok.is_empty() && (is_special_type || looks_special) {
                special_tokens.push((tok.clone(), id));
            }
        }
        // Longest special tokens first so greedy scanning matches `<|im_start|>` before shorter prefixes.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        special_tokens.dedup_by(|a, b| a.0 == b.0);

        let mut bpe_ranks = HashMap::with_capacity(meta.merges.len());
        for (rank, merge) in meta.merges.iter().enumerate() {
            if let Some((a, b)) = merge.split_once(' ') {
                bpe_ranks
                    .entry((a.to_owned(), b.to_owned()))
                    .or_insert(rank);
            }
        }

        let mut stop_ids = meta.stop_token_ids.clone();
        if let Some(eos) = meta.eos_token_id {
            if !stop_ids.contains(&eos) {
                stop_ids.push(eos);
            }
        }
        for stop_tok in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "<|end|>",
            "<end_of_turn>",
            "<｜end▁of▁sentence｜>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(stop_tok) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        let (byte_encoder, byte_decoder) = build_gpt2_byte_maps();
        let effective_pre = meta.pre_tokenizer.as_deref().or_else(|| {
            if token_to_id.contains_key("<|begin_of_text|>") {
                Some("llama3")
            } else {
                None
            }
        });
        let pre_regex = build_pre_tokenizer_regex(effective_pre);

        Ok(Self {
            meta: meta.clone(),
            token_to_id,
            bpe_ranks,
            special_tokens,
            byte_encoder,
            byte_decoder,
            pre_regex,
            stop_ids,
        })
    }

    /// Underlying tokenizer metadata.
    #[inline]
    pub fn metadata(&self) -> &TokenizerMetadata {
        &self.meta
    }

    /// Total vocabulary size.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.meta.tokens.len()
    }

    /// All stop token IDs that terminate assistant generation.
    #[inline]
    pub fn stop_token_ids(&self) -> &[u32] {
        &self.stop_ids
    }

    /// Returns `true` if `token_id` is a generation stop token.
    #[inline]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_ids.contains(&token_id)
    }

    /// Looks up a token ID by exact vocabulary string.
    #[inline]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Detects the best [`ChatTemplateStyle`] from metadata `chat_template` and vocabulary markers.
    pub fn detect_chat_template(&self) -> ChatTemplateStyle {
        if let Some(tpl) = self.meta.chat_template.as_deref() {
            if tpl.contains("<|im_start|>") {
                return ChatTemplateStyle::ChatMl;
            }
            if tpl.contains("<|start_header_id|>") {
                return ChatTemplateStyle::Llama3;
            }
            if tpl.contains("<start_of_turn>") {
                return ChatTemplateStyle::Gemma;
            }
            if tpl.contains("<|user|>") && tpl.contains("<|assistant|>") {
                if tpl.contains("<|end|>") || self.token_to_id.contains_key("<|end|>") {
                    return ChatTemplateStyle::Phi3;
                }
                return ChatTemplateStyle::Zephyr;
            }
            if tpl.contains("<|end|>")
                && (tpl.contains("<|user|>")
                    || tpl.contains("<|assistant|>")
                    || (self.token_to_id.contains_key("<|user|>")
                        && self.token_to_id.contains_key("<|assistant|>")))
            {
                return ChatTemplateStyle::Phi3;
            }
            if tpl.contains("[INST]") {
                return ChatTemplateStyle::Llama2;
            }
            if tpl.contains("BITNETAssistant:") {
                return ChatTemplateStyle::BitNet;
            }
        }
        if self.token_to_id.contains_key("<|im_start|>")
            && self.token_to_id.contains_key("<|im_end|>")
        {
            ChatTemplateStyle::ChatMl
        } else if self.token_to_id.contains_key("<|start_header_id|>")
            && self.token_to_id.contains_key("<|eot_id|>")
        {
            ChatTemplateStyle::Llama3
        } else if self.token_to_id.contains_key("<start_of_turn>")
            && self.token_to_id.contains_key("<end_of_turn>")
        {
            ChatTemplateStyle::Gemma
        } else if self.token_to_id.contains_key("<|user|>")
            && self.token_to_id.contains_key("<|assistant|>")
        {
            if self.token_to_id.contains_key("<|end|>") {
                ChatTemplateStyle::Phi3
            } else {
                ChatTemplateStyle::Zephyr
            }
        } else {
            ChatTemplateStyle::Generic
        }
    }

    /// Formats a list of chat messages and optional system prompt into a prompt string ready
    /// for tokenization and assistant completion.
    pub fn format_chat(
        &self,
        messages: &[ChatMessage],
        system: Option<&str>,
        template: Option<ChatTemplateStyle>,
    ) -> String {
        let style = template.unwrap_or_else(|| self.detect_chat_template());

        // Merge explicit `system` parameter with any leading system messages cleanly.
        let mut effective_system = String::new();
        if let Some(sys) = system {
            if !sys.trim().is_empty() {
                effective_system.push_str(sys.trim());
            }
        }
        let mut turns: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
        for msg in messages {
            if msg.role == ChatRole::System {
                if !msg.content.trim().is_empty() {
                    if !effective_system.is_empty() {
                        effective_system.push('\n');
                    }
                    effective_system.push_str(msg.content.trim());
                }
            } else {
                turns.push(msg);
            }
        }

        let mut out = String::new();
        match style {
            ChatTemplateStyle::ChatMl => {
                if !effective_system.is_empty() {
                    out.push_str("<|im_start|>system\n");
                    out.push_str(&effective_system);
                    out.push_str("<|im_end|>\n");
                }
                for msg in turns {
                    out.push_str("<|im_start|>");
                    out.push_str(msg.role.as_str());
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplateStyle::Llama3 => {
                if self.token_to_id.contains_key("<|begin_of_text|>") {
                    out.push_str("<|begin_of_text|>");
                }
                if !effective_system.is_empty() {
                    out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
                    out.push_str(&effective_system);
                    out.push_str("<|eot_id|>");
                }
                for msg in turns {
                    out.push_str("<|start_header_id|>");
                    out.push_str(msg.role.as_str());
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(&msg.content);
                    out.push_str("<|eot_id|>");
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplateStyle::Zephyr => {
                if !effective_system.is_empty() {
                    out.push_str("<|system|>\n");
                    out.push_str(&effective_system);
                    out.push_str("</s>\n");
                }
                for msg in turns {
                    match msg.role {
                        ChatRole::User => {
                            out.push_str("<|user|>\n");
                            out.push_str(&msg.content);
                            out.push_str("</s>\n");
                        }
                        ChatRole::Assistant => {
                            out.push_str("<|assistant|>\n");
                            out.push_str(&msg.content);
                            out.push_str("</s>\n");
                        }
                        ChatRole::System => {}
                    }
                }
                out.push_str("<|assistant|>\n");
            }
            ChatTemplateStyle::Phi3 => {
                if !effective_system.is_empty() {
                    out.push_str("<|system|>\n");
                    out.push_str(&effective_system);
                    out.push_str("<|end|>\n");
                }
                for msg in turns {
                    match msg.role {
                        ChatRole::User => {
                            out.push_str("<|user|>\n");
                            out.push_str(&msg.content);
                            out.push_str("<|end|>\n");
                        }
                        ChatRole::Assistant => {
                            out.push_str("<|assistant|>\n");
                            out.push_str(&msg.content);
                            out.push_str("<|end|>\n");
                        }
                        ChatRole::System => {}
                    }
                }
                out.push_str("<|assistant|>\n");
            }
            ChatTemplateStyle::Llama2 => {
                let mut first_user = true;
                for msg in turns {
                    match msg.role {
                        ChatRole::User => {
                            out.push_str("[INST] ");
                            if first_user && !effective_system.is_empty() {
                                out.push_str("<<SYS>>\n");
                                out.push_str(&effective_system);
                                out.push_str("\n<</SYS>>\n\n");
                                first_user = false;
                            }
                            out.push_str(&msg.content);
                            out.push_str(" [/INST]");
                        }
                        ChatRole::Assistant => {
                            out.push(' ');
                            out.push_str(&msg.content);
                            out.push_str(" </s>");
                        }
                        ChatRole::System => {}
                    }
                }
            }
            ChatTemplateStyle::Gemma => {
                let mut first_user = true;
                for msg in turns {
                    match msg.role {
                        ChatRole::User => {
                            out.push_str("<start_of_turn>user\n");
                            if first_user && !effective_system.is_empty() {
                                out.push_str(&effective_system);
                                out.push_str("\n\n");
                                first_user = false;
                            }
                            out.push_str(&msg.content);
                            out.push_str("<end_of_turn>\n");
                        }
                        ChatRole::Assistant => {
                            out.push_str("<start_of_turn>model\n");
                            out.push_str(&msg.content);
                            out.push_str("<end_of_turn>\n");
                        }
                        ChatRole::System => {}
                    }
                }
                out.push_str("<start_of_turn>model\n");
            }
            ChatTemplateStyle::BitNet => {
                if !self.meta.add_bos_token {
                    if let Some(bos_id) = self.meta.bos_token_id {
                        if let Some(bos) = self.meta.tokens.get(bos_id as usize) {
                            out.push_str(bos);
                        }
                    } else if self.token_to_id.contains_key("<|begin_of_text|>") {
                        out.push_str("<|begin_of_text|>");
                    }
                }
                if !effective_system.is_empty() {
                    out.push_str("System: ");
                    out.push_str(&effective_system);
                    out.push_str("\n\n");
                }
                let eos_tok = self
                    .meta
                    .eos_token_id
                    .and_then(|id| self.meta.tokens.get(id as usize))
                    .map(String::as_str)
                    .unwrap_or("");
                for msg in turns {
                    match msg.role {
                        ChatRole::User => {
                            out.push_str("Human: ");
                            out.push_str(&msg.content);
                            out.push_str("\n\n");
                        }
                        ChatRole::Assistant => {
                            out.push_str("BITNETAssistant: ");
                            out.push_str(&msg.content);
                            out.push_str(eos_tok);
                        }
                        ChatRole::System => {}
                    }
                }
                out.push_str("BITNETAssistant: ");
            }
            ChatTemplateStyle::Generic => {
                if !effective_system.is_empty() {
                    out.push_str("System: ");
                    out.push_str(&effective_system);
                    out.push('\n');
                }
                for msg in turns {
                    let label = match msg.role {
                        ChatRole::System => "System",
                        ChatRole::User => "User",
                        ChatRole::Assistant => "Assistant",
                    };
                    out.push_str(label);
                    out.push_str(": ");
                    out.push_str(&msg.content);
                    out.push('\n');
                }
                out.push_str("Assistant:");
            }
        }
        out
    }

    /// Formats and encodes a chat conversation, truncating oldest non-system turns cleanly
    /// if the encoded prompt exceeds `max_prompt_tokens` while always preserving the system prompt
    /// and the latest user turn (clipped to the newest tokens if even a single turn overflows).
    pub fn encode_chat_within_context(
        &self,
        messages: &[ChatMessage],
        system: Option<&str>,
        template: Option<ChatTemplateStyle>,
        max_prompt_tokens: usize,
    ) -> Result<Vec<u32>> {
        if max_prompt_tokens == 0 {
            return Err(InferentError::InvalidConfig(
                "max_prompt_tokens must be >= 1".into(),
            ));
        }

        let mut system_msgs = Vec::new();
        let mut non_system = Vec::new();
        for m in messages {
            if m.role == ChatRole::System {
                system_msgs.push(m.clone());
            } else {
                non_system.push(m.clone());
            }
        }

        let mut drop_start = 0usize;
        loop {
            let mut active = system_msgs.clone();
            if drop_start < non_system.len() {
                active.extend_from_slice(&non_system[drop_start..]);
            }
            let prompt = self.format_chat(&active, system, template);
            let mut ids = self.encode(&prompt, self.meta.add_bos_token);
            if ids.len() <= max_prompt_tokens {
                return Ok(ids);
            }
            if drop_start + 1 < non_system.len() {
                drop_start += 1;
            } else {
                // Keep the most recent tokens fitting inside max_prompt_tokens.
                let keep_from = ids.len() - max_prompt_tokens;
                ids.drain(..keep_from);
                return Ok(ids);
            }
        }
    }

    /// Encodes `text` into vocabulary token IDs, respecting special tokens and optional BOS
    /// (deduplicating BOS if the text already begins with the BOS token).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut body = Vec::new();
        if !text.is_empty() {
            // Split on special tokens first so control markers never fragment.
            let mut pos = 0usize;
            let bytes = text.as_bytes();
            let mut segment_start = 0usize;
            while pos < bytes.len() {
                let rem = &text[pos..];
                let mut matched_special: Option<(&str, u32)> = None;
                for (tok, id) in &self.special_tokens {
                    if rem.starts_with(tok.as_str()) {
                        matched_special = Some((tok.as_str(), *id));
                        break;
                    }
                }
                if let Some((tok, id)) = matched_special {
                    if pos > segment_start {
                        self.encode_ordinary(&text[segment_start..pos], &mut body);
                    }
                    body.push(id);
                    pos += tok.len();
                    segment_start = pos;
                } else {
                    let ch_len = rem.chars().next().map_or(1, char::len_utf8);
                    pos += ch_len;
                }
            }
            if segment_start < text.len() {
                self.encode_ordinary(&text[segment_start..], &mut body);
            }
        }

        if add_bos {
            if let Some(bos) = self.meta.bos_token_id {
                if body.first().copied() != Some(bos) {
                    let mut out = Vec::with_capacity(body.len() + 1);
                    out.push(bos);
                    out.extend_from_slice(&body);
                    return out;
                }
            }
        }
        body
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<u32>) {
        match self.meta.model {
            TokenizerKind::Gpt2 => self.encode_gpt2_bpe(text, out),
            TokenizerKind::Llama => self.encode_sentencepiece(text, out),
        }
    }

    fn encode_gpt2_bpe(&self, text: &str, out: &mut Vec<u32>) {
        for mat in self.pre_regex.find_iter(text) {
            let piece = mat.as_str();
            let mut symbols: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize].to_string())
                .collect();

            if symbols.len() > 1 && !self.bpe_ranks.is_empty() {
                loop {
                    let mut best_pair: Option<(usize, usize)> = None;
                    for i in 0..symbols.len().saturating_sub(1) {
                        if let Some(&rank) =
                            self.bpe_ranks.get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        {
                            if best_pair.map_or(true, |(_, best_rank)| rank < best_rank) {
                                best_pair = Some((i, rank));
                            }
                        }
                    }
                    let Some((idx, _)) = best_pair else {
                        break;
                    };
                    let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                    symbols[idx] = merged;
                    symbols.remove(idx + 1);
                    if symbols.len() <= 1 {
                        break;
                    }
                }
            }

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                } else {
                    // Fallback per character / raw UTF-8 byte.
                    for ch in sym.chars() {
                        let s = ch.to_string();
                        if let Some(&id) = self.token_to_id.get(&s) {
                            out.push(id);
                        } else if let Some(unk) = self.meta.unk_token_id {
                            out.push(unk);
                        }
                    }
                }
            }
        }
    }

    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<u32>) {
        // SentencePiece replaces spaces with `▁` (\u{2581}) and optionally prefixes leading word with `▁`.
        let mut normalized = String::with_capacity(text.len() + 3);
        if self.meta.add_space_prefix && !text.starts_with('▁') {
            normalized.push('▁');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('▁');
            } else {
                normalized.push(ch);
            }
        }

        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();

        // Iteratively merge the adjacent pair whose concatenation has the highest SentencePiece score.
        if symbols.len() > 1 {
            loop {
                let mut best: Option<(usize, f32)> = None;
                for i in 0..symbols.len().saturating_sub(1) {
                    let cand = format!("{}{}", symbols[i], symbols[i + 1]);
                    if let Some(&id) = self.token_to_id.get(&cand) {
                        let score = self
                            .meta
                            .scores
                            .get(id as usize)
                            .copied()
                            .unwrap_or(-(id as f32));
                        if best.map_or(true, |(_, best_score)| score > best_score) {
                            best = Some((i, score));
                        }
                    }
                }
                let Some((idx, _)) = best else {
                    break;
                };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
                if symbols.len() <= 1 {
                    break;
                }
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // `<0xHH>` byte fallback.
                for &b in sym.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex_tok) {
                        out.push(id);
                    } else if let Some(unk) = self.meta.unk_token_id {
                        out.push(unk);
                    }
                }
            }
        }
    }

    /// Converts a single token ID into its raw decoded UTF-8 byte sequence.
    pub fn token_to_bytes(&self, token_id: u32, skip_special: bool) -> Vec<u8> {
        let idx = token_id as usize;
        let Some(tok) = self.meta.tokens.get(idx) else {
            return Vec::new();
        };

        if skip_special {
            let ttype = self.meta.token_types.get(idx).copied().unwrap_or(1);
            if ttype == 3 || self.is_stop_token(token_id) {
                return Vec::new();
            }
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || matches!(
                    tok.as_str(),
                    "<s>" | "</s>" | "<bos>" | "<eos>" | "<start_of_turn>" | "<end_of_turn>"
                )
            {
                return Vec::new();
            }
        }

        match self.meta.model {
            TokenizerKind::Gpt2 => {
                let mut bytes = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                bytes
            }
            TokenizerKind::Llama => {
                if let Some(byte) = parse_sp_byte_token(tok) {
                    vec![byte]
                } else {
                    tok.replace('▁', " ").into_bytes()
                }
            }
        }
    }

    /// Decodes a sequence of token IDs into a UTF-8 string.
    pub fn decode(&self, token_ids: &[u32], skip_special: bool) -> String {
        let mut raw = Vec::new();
        for &id in token_ids {
            raw.extend_from_slice(&self.token_to_bytes(id, skip_special));
        }
        let s = String::from_utf8_lossy(&raw).into_owned();
        if self.meta.model == TokenizerKind::Llama
            && self.meta.add_space_prefix
            && s.starts_with(' ')
        {
            s[1..].to_owned()
        } else {
            s
        }
    }

    /// Creates a stateful [`StreamingDecoder`] for incremental token-by-token UTF-8 emission.
    pub fn streaming_decoder(&self, skip_special: bool) -> StreamingDecoder<'_> {
        StreamingDecoder {
            tokenizer: self,
            skip_special,
            pending_bytes: Vec::new(),
            emitted_any: false,
        }
    }
}

/// Incremental UTF-8 streaming decoder that holds incomplete multi-byte UTF-8 sequences across
/// adjacent BPE / byte-fallback tokens until valid characters can be emitted cleanly.
#[derive(Debug)]
pub struct StreamingDecoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special: bool,
    pending_bytes: Vec<u8>,
    emitted_any: bool,
}

impl<'a> StreamingDecoder<'a> {
    /// Pushes the next generated `token_id` and returns any newly completed valid UTF-8 chunk.
    pub fn push(&mut self, token_id: u32) -> String {
        let bytes = self.tokenizer.token_to_bytes(token_id, self.skip_special);
        if bytes.is_empty() {
            return String::new();
        }
        self.pending_bytes.extend_from_slice(&bytes);

        let mut emitted = String::new();
        loop {
            match core::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str =
                            core::str::from_utf8(&self.pending_bytes[..valid_up_to]).expect("valid");
                        emitted.push_str(valid_str);
                        self.pending_bytes.drain(..valid_up_to);
                        continue;
                    }
                    if let Some(error_len) = err.error_len() {
                        // Definitely invalid byte sequence — emit replacement and advance.
                        emitted.push('\u{FFFD}');
                        self.pending_bytes.drain(..error_len);
                        continue;
                    }
                    // Incomplete multi-byte UTF-8 suffix: wait for the next token.
                    break;
                }
            }
        }

        if !self.emitted_any && !emitted.is_empty() {
            self.emitted_any = true;
            if self.tokenizer.meta.model == TokenizerKind::Llama
                && self.tokenizer.meta.add_space_prefix
                && emitted.starts_with(' ')
            {
                emitted.remove(0);
            }
        }
        emitted
    }

    /// Flushes any trailing incomplete UTF-8 bytes at end of generation.
    pub fn finish(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gpt2_meta() -> TokenizerMetadata {
        let (enc, _) = build_gpt2_byte_maps();
        let mut tokens = vec![
            "<|endoftext|>".to_owned(),
            "<|im_start|>".to_owned(),
            "<|im_end|>".to_owned(),
        ];
        for &ch in &enc {
            tokens.push(ch.to_string());
        }
        let mut token_types = vec![3, 3, 3];
        token_types.extend(vec![1; 256]);
        let sp = enc[b' ' as usize];
        tokens.push("he".into());
        tokens.push("llo".into());
        tokens.push("hello".into());
        tokens.push(format!("{sp}world"));
        token_types.extend([1, 1, 1, 1]);

        TokenizerMetadata {
            model: TokenizerKind::Gpt2,
            pre_tokenizer: Some("smollm".into()),
            tokens,
            merges: vec![
                "h e".into(),
                "l l".into(),
                "ll o".into(),
                "he llo".into(),
            ],
            scores: Vec::new(),
            token_types,
            bos_token_id: Some(0),
            eos_token_id: Some(0),
            unk_token_id: Some(0),
            pad_token_id: Some(0),
            add_bos_token: false,
            add_space_prefix: false,
            chat_template: Some("<|im_start|>".into()),
            stop_token_ids: vec![0, 2],
        }
    }

    #[test]
    fn gpt2_bpe_roundtrip_and_streaming_multibyte_utf8() {
        let tok = Tokenizer::from_metadata(&sample_gpt2_meta()).unwrap();
        let text = "hello 🚀!";
        let ids = tok.encode(text, false);
        assert_eq!(tok.decode(&ids, true), text);

        // Stream token by token — emoji bytes split across 4 byte tokens must assemble cleanly!
        let mut dec = tok.streaming_decoder(true);
        let mut assembled = String::new();
        for id in ids {
            assembled.push_str(&dec.push(id));
        }
        assembled.push_str(&dec.finish());
        assert_eq!(assembled, text);
    }

    #[test]
    fn sentencepiece_roundtrip_and_byte_fallback() {
        let mut tokens = vec![
            "<unk>".to_owned(),
            "<s>".to_owned(),
            "</s>".to_owned(),
            "▁".to_owned(),
            "h".to_owned(),
            "i".to_owned(),
            "▁hi".to_owned(),
        ];
        let mut scores = vec![0.0, 0.0, 0.0, -5.0, -4.0, -4.0, -1.0];
        let mut types = vec![2, 3, 3, 1, 1, 1, 1];
        for b in 0u8..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
            scores.push(-10.0);
            types.push(6);
        }
        let meta = TokenizerMetadata {
            model: TokenizerKind::Llama,
            pre_tokenizer: None,
            tokens,
            merges: Vec::new(),
            scores,
            token_types: types,
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            unk_token_id: Some(0),
            pad_token_id: None,
            add_bos_token: true,
            add_space_prefix: true,
            chat_template: None,
            stop_token_ids: vec![2],
        };
        let tok = Tokenizer::from_metadata(&meta).unwrap();
        let ids = tok.encode("hi 🚀", false);
        assert_eq!(tok.decode(&ids, true), "hi 🚀");

        // BOS deduplication: encoding text starting with `<s>` with `add_bos = true` must emit BOS once.
        let with_bos = tok.encode("<s>hi", true);
        assert_eq!(with_bos.first().copied(), Some(1));
        assert_ne!(with_bos.get(1).copied(), Some(1));
    }

    #[test]
    fn chat_template_and_context_truncation_preserve_system() {
        let tok = Tokenizer::from_metadata(&sample_gpt2_meta()).unwrap();
        let msgs = vec![
            ChatMessage::user("first message that should be truncated away"),
            ChatMessage::assistant("old reply"),
            ChatMessage::user("hello"),
        ];
        let full = tok.format_chat(&msgs, Some("sys"), Some(ChatTemplateStyle::ChatMl));
        assert!(full.contains("<|im_start|>system\nsys<|im_end|>"));
        assert!(full.ends_with("<|im_start|>assistant\n"));

        let gemma = tok.format_chat(&msgs, Some("sys"), Some(ChatTemplateStyle::Gemma));
        assert!(gemma.contains("<start_of_turn>user\nsys\n\n"));
        assert!(gemma.ends_with("<start_of_turn>model\n"));

        let truncated = tok
            .encode_chat_within_context(&msgs, Some("sys"), Some(ChatTemplateStyle::ChatMl), 32)
            .unwrap();
        assert!(truncated.len() <= 32);
        let decoded = tok.decode(&truncated, false);
        assert!(decoded.contains("sys"));
        assert!(decoded.contains("hello"));
    }

    #[test]
    fn phi3_chat_template_detection_and_formatting() {
        let mut meta = sample_gpt2_meta();
        meta.tokens.push("<|user|>".to_owned());
        meta.token_types.push(3);
        meta.tokens.push("<|assistant|>".to_owned());
        meta.token_types.push(3);
        meta.tokens.push("<|end|>".to_owned());
        meta.token_types.push(3);
        let end_id = (meta.tokens.len() - 1) as u32;
        meta.chat_template =
            Some("{% for message in messages %}<|{{ message['role'] }}|>\n{{ message['content'] }}<|end|>\n{% endfor %}<|assistant|>\n".into());

        let tok = Tokenizer::from_metadata(&meta).unwrap();
        assert_eq!(tok.detect_chat_template(), ChatTemplateStyle::Phi3);
        assert!(tok.is_stop_token(end_id));

        let msgs = vec![ChatMessage::user("Explain SNNs.")];
        let formatted = tok.format_chat(&msgs, Some("Be brief."), None);
        assert_eq!(
            formatted,
            "<|system|>\nBe brief.<|end|>\n<|user|>\nExplain SNNs.<|end|>\n<|assistant|>\n"
        );
    }

    #[test]
    fn bitnet_chat_template_detection_and_formatting() {
        let mut meta = sample_gpt2_meta();
        meta.tokens.push("<|begin_of_text|>".to_owned());
        meta.token_types.push(3);
        let bos_id = (meta.tokens.len() - 1) as u32;
        meta.tokens.push("<|end_of_text|>".to_owned());
        meta.token_types.push(3);
        let eos_id = (meta.tokens.len() - 1) as u32;
        meta.bos_token_id = Some(bos_id);
        meta.eos_token_id = Some(eos_id);
        meta.add_bos_token = true;
        meta.chat_template = Some(
            "{% for message in messages %}{% if loop.first %}{{ bos_token }}{% endif %}{% if message['role'] == 'user' %}{{ 'Human: ' + message['content'] + '\\n\\nBITNETAssistant: ' + eos_token }}{% endif %}{% if message['role'] == 'assistant' %}{{ message['content'] + eos_token }}{% endif %}{% endfor %}".into(),
        );

        let tok = Tokenizer::from_metadata(&meta).unwrap();
        assert_eq!(tok.detect_chat_template(), ChatTemplateStyle::BitNet);
        assert!(tok.is_stop_token(eos_id));

        let msgs = vec![
            ChatMessage::user("Hello!"),
            ChatMessage::assistant("Hi there."),
            ChatMessage::user("How are you?"),
        ];
        let formatted = tok.format_chat(&msgs, None, None);
        assert_eq!(
            formatted,
            "Human: Hello!\n\nBITNETAssistant: Hi there.<|end_of_text|>Human: How are you?\n\nBITNETAssistant: "
        );
    }
}
