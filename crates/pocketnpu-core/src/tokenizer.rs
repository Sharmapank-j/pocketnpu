//! Pure-Rust GGUF tokenizer supporting GPT-2/Qwen2/Llama-3 byte-BPE and SentencePiece (`llama`).
//!
//! Includes special-token longest-match splitting, `<0xNN>` byte fallback, ChatML / Llama-3 prompt
//! formatting, and incremental UTF-8 `StreamingDecoder` for token-by-token generation.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::gguf::GgufTokenizerData;

/// Role-annotated conversation message for ChatML, Llama-3, and `[INST]` formatting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug)]
pub enum TokenizerError {
    EmptyVocabulary,
    InvalidData(String),
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyVocabulary => write!(f, "GGUF tokenizer vocabulary is empty"),
            Self::InvalidData(msg) => write!(f, "invalid tokenizer data: {msg}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    Gpt2ByteBpe,
    SentencePieceBpe,
}

/// Loaded vocabulary and merge/score tables built from `GgufTokenizerData`.
pub struct Tokenizer {
    kind: TokenizerKind,
    pre_tokenizer: Option<String>,
    id_to_token: Vec<String>,
    token_to_id: HashMap<String, usize>,
    scores: Vec<f32>,
    merges: HashMap<(String, String), usize>,
    special_by_first_byte: [Vec<(String, usize)>; 256],
    qwen_thinking_switch: bool,
    is_special_id: Vec<bool>,
    stop_ids: Vec<usize>,
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    add_bos_token: bool,
    gpt2_byte_to_char: [char; 256],
    gpt2_char_to_byte: [Option<u8>; 512],
}

impl Tokenizer {
    /// Construct a `Tokenizer` directly from extracted GGUF tokenizer KV metadata.
    pub fn from_gguf_data(data: &GgufTokenizerData) -> Result<Self, TokenizerError> {
        if data.tokens.is_empty() {
            return Err(TokenizerError::EmptyVocabulary);
        }

        let n = data.tokens.len();
        let mut token_to_id = HashMap::with_capacity(n);
        for (idx, tok) in data.tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(idx);
        }

        let kind = if data.model.eq_ignore_ascii_case("gpt2") || !data.merges.is_empty() {
            TokenizerKind::Gpt2ByteBpe
        } else {
            TokenizerKind::SentencePieceBpe
        };

        let mut merges = HashMap::with_capacity(data.merges.len());
        for (rank, line) in data.merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.entry((a.to_string(), b.to_string())).or_insert(rank);
            }
        }

        let mut is_special_id = vec![false; n];
        for (idx, ttype) in data.token_types.iter().enumerate().take(n) {
            if *ttype == 3 || (*ttype == 4 && is_bracketed_special(&data.tokens[idx])) {
                is_special_id[idx] = true;
            }
        }
        if let Some(bos) = data.bos_token_id.filter(|&id| id < n) {
            is_special_id[bos] = true;
        }
        if let Some(eos) = data.eos_token_id.filter(|&id| id < n) {
            is_special_id[eos] = true;
        }

        let mut stop_ids = Vec::new();
        if let Some(eos) = data.eos_token_id.filter(|&id| id < n) {
            stop_ids.push(eos);
        }
        for name in [
            "<|endoftext|>",
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "</s>",
            "<eos>",
        ] {
            if let Some(&id) = token_to_id.get(name) {
                is_special_id[id] = true;
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
        for name in [
            "<|im_start|>",
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<s>",
        ] {
            if let Some(&id) = token_to_id.get(name) {
                is_special_id[id] = true;
            }
        }
        let is_qwen_template = data.chat_template.as_deref().is_some_and(|template| {
            template.contains("<|im_start|>") || template.contains("<think>")
        });
        if is_qwen_template {
            for name in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
                if let Some(&id) = token_to_id.get(name) {
                    is_special_id[id] = true;
                }
            }
        }

        let mut special_tokens: Vec<(String, usize)> = is_special_id
            .iter()
            .enumerate()
            .filter(|&(_, &sp)| sp)
            .map(|(id, _)| (data.tokens[id].clone(), id))
            .filter(|(s, _)| !s.is_empty())
            .collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut special_by_first_byte: [Vec<(String, usize)>; 256] =
            std::array::from_fn(|_| Vec::new());
        for (piece, id) in special_tokens {
            special_by_first_byte[piece.as_bytes()[0] as usize].push((piece, id));
        }
        let qwen_thinking_switch = data.chat_template.as_deref().is_some_and(|template| {
            template.contains("enable_thinking") && template.contains("</think>")
        });
        let (gpt2_byte_to_char, gpt2_char_to_byte) = build_gpt2_byte_tables();
        let add_bos_token = data.add_bos_token.unwrap_or_else(|| {
            kind == TokenizerKind::SentencePieceBpe && data.bos_token_id.is_some()
        });

        Ok(Self {
            kind,
            pre_tokenizer: data.pre_tokenizer.clone(),
            id_to_token: data.tokens.clone(),
            token_to_id,
            scores: data.scores.clone(),
            merges,
            special_by_first_byte,
            qwen_thinking_switch,
            is_special_id,
            stop_ids,
            bos_token_id: data.bos_token_id.filter(|&id| id < n),
            eos_token_id: data.eos_token_id.filter(|&id| id < n),
            add_bos_token,
            gpt2_byte_to_char,
            gpt2_char_to_byte,
        })
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn bos_token_id(&self) -> Option<usize> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<usize> {
        self.eos_token_id
    }

    pub(crate) fn token_piece(&self, id: usize) -> Option<&str> {
        self.id_to_token.get(id).map(String::as_str)
    }

    pub fn default_add_bos(&self) -> bool {
        self.add_bos_token
    }

    pub fn is_stop_token(&self, id: usize) -> bool {
        self.stop_ids.contains(&id)
    }

    pub fn is_special_token(&self, id: usize) -> bool {
        self.is_special_id.get(id).copied().unwrap_or(false)
    }

    pub fn token_str(&self, id: usize) -> Option<&str> {
        self.id_to_token.get(id).map(String::as_str)
    }

    pub fn token_id(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }

    /// Encode text into token IDs, matching special control tokens verbatim before BPE splitting.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        let mut pos = 0usize;
        let mut plain_start = 0usize;
        let mut spm_prepend_space = true;

        while pos < text.len() {
            let tail = &text[pos..];
            if let Some((sp_str, sp_id)) = self.special_by_first_byte[tail.as_bytes()[0] as usize]
                .iter()
                .find(|(s, _)| tail.starts_with(s.as_str()))
            {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], spm_prepend_space, &mut out);
                }
                out.push(*sp_id);
                pos += sp_str.len();
                plain_start = pos;
                spm_prepend_space = false;
                continue;
            }
            let ch_len = tail.chars().next().map(char::len_utf8).unwrap_or(1);
            pos += ch_len;
        }

        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], spm_prepend_space, &mut out);
        }
        out
    }

    /// Encode a raw text segment strictly as ordinary data (`allow_special = false`),
    /// preventing accidental or injected control-token matches inside message payloads.
    pub fn encode_data(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        if !text.is_empty() {
            self.encode_plain(text, false, &mut out);
        }
        out
    }

    fn encode_plain(&self, text: &str, spm_prepend_space: bool, out: &mut Vec<usize>) {
        match self.kind {
            TokenizerKind::Gpt2ByteBpe => {
                let pre = self.pre_tokenizer.as_deref().unwrap_or("");
                let pre_lc = pre.trim().to_ascii_lowercase();
                if is_single_digit_marks_pretokenizer(&pre_lc) {
                    for chunk in pretokenize_single_digit_marks_chunks(text) {
                        self.encode_gpt2_chunk(&chunk, out);
                    }
                } else if pre_lc == "tekken" || pre_lc == "tekken-num3" {
                    for chunk in pretokenize_tekken_chunks(text, pre_lc == "tekken-num3") {
                        self.encode_gpt2_chunk(&chunk, out);
                    }
                } else {
                    let single_digit = pre_lc.contains("qwen");
                    for chunk in pretokenize_gpt2_chunks(text, single_digit) {
                        self.encode_gpt2_chunk(&chunk, out);
                    }
                }
            }
            TokenizerKind::SentencePieceBpe => {
                self.encode_spm_segment(text, spm_prepend_space, out);
            }
        }
    }

    fn encode_gpt2_chunk(&self, chunk: &str, out: &mut Vec<usize>) {
        let encoded: String = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.gpt2_byte_to_char[b as usize])
            .collect();
        if let Some(&id) = self.token_to_id.get(&encoded) {
            out.push(id);
            return;
        }

        let mut syms: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        while syms.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..(syms.len() - 1) {
                // Avoid cloning when probing lookup if possible via temporary tuple lookup:
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if best.is_none_or(|(_, br)| rank < br) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((idx, _)) = best else {
                break;
            };
            let right = syms.remove(idx + 1);
            syms[idx].push_str(&right);
        }

        for sym in syms {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for ch in sym.chars() {
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    if let Some(&id) = self.token_to_id.get(s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn encode_spm_segment(&self, text: &str, prepend_space: bool, out: &mut Vec<usize>) {
        let mut normalized = String::with_capacity(text.len() + 4);
        if prepend_space && !text.starts_with(' ') && self.has_spm_space_prefix() {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        let mut syms: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        while syms.len() > 1 {
            let mut best: Option<(usize, f32)> = None;
            let mut merged = String::new();
            for i in 0..(syms.len() - 1) {
                merged.clear();
                merged.push_str(&syms[i]);
                merged.push_str(&syms[i + 1]);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let score = self.scores.get(id).copied().unwrap_or(0.0);
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((i, score));
                    }
                }
            }
            let Some((idx, _)) = best else {
                break;
            };
            let right = syms.remove(idx + 1);
            syms[idx].push_str(&right);
        }

        for sym in syms {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for &b in sym.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&bid) = self.token_to_id.get(&hex) {
                        out.push(bid);
                    }
                }
            }
        }
    }

    fn has_spm_space_prefix(&self) -> bool {
        self.id_to_token.iter().any(|t| t.starts_with('\u{2581}'))
    }

    /// Decode a token ID into its raw byte contribution (`skip_special` omits control tokens).
    pub fn decode_token_bytes(&self, id: usize, skip_special: bool) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(id) else {
            return Vec::new();
        };
        if skip_special && self.is_special_token(id) {
            return Vec::new();
        }
        match self.kind {
            TokenizerKind::Gpt2ByteBpe => {
                if self.is_special_token(id) {
                    return tok.as_bytes().to_vec();
                }
                let mut out = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    let cp = ch as usize;
                    if cp < self.gpt2_char_to_byte.len() {
                        if let Some(b) = self.gpt2_char_to_byte[cp] {
                            out.push(b);
                            continue;
                        }
                    }
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                out
            }
            TokenizerKind::SentencePieceBpe => {
                if let Some(byte) = parse_spm_hex_byte(tok) {
                    return vec![byte];
                }
                let replaced = tok.replace('\u{2581}', " ");
                replaced.into_bytes()
            }
        }
    }

    /// Decode a complete sequence of token IDs into UTF-8 text.
    pub fn decode(&self, ids: &[usize], skip_special: bool) -> String {
        let mut decoder = StreamingDecoder::new();
        let mut out = String::new();
        for &id in ids {
            out.push_str(&decoder.push_token(self, id, skip_special));
        }
        out.push_str(&decoder.finish());
        if self.kind == TokenizerKind::SentencePieceBpe {
            if let Some(stripped) = out.strip_prefix(' ') {
                return stripped.to_string();
            }
        }
        out
    }

    /// Format a chat-style prompt using detected model vocabulary tokens (`<|im_start|>` ChatML,
    /// Llama-3 headers, Llama-2 `[INST]`, or plain fallback).
    /// Format a single-turn `(system, user)` prompt cleanly.
    pub fn format_chat_prompt(&self, arch: &str, system: Option<&str>, user: &str) -> String {
        let mut msgs = Vec::with_capacity(2);
        if let Some(sys) = system {
            msgs.push(ChatMessage {
                role: "system".to_string(),
                content: sys.to_string(),
            });
        }
        msgs.push(ChatMessage {
            role: "user".to_string(),
            content: user.to_string(),
        });
        self.format_chat_messages(arch, &msgs)
    }

    /// Format a multi-turn conversation `[system?, user, assistant, ...]` without nesting wrappers.
    pub fn format_chat_messages(&self, arch: &str, messages: &[ChatMessage]) -> String {
        let adaptive_think = is_adaptive_thinking_chatml(
            arch,
            self.token_id("<think>").is_some() && !arch.eq_ignore_ascii_case("qwen3"),
        );
        let escaped: Vec<_> = messages
            .iter()
            .map(|message| {
                let role = match message.role.trim() {
                    "system" | "developer" => "system",
                    "assistant" => "assistant",
                    "tool" => "tool",
                    _ => "user",
                };
                let mut content = std::borrow::Cow::Borrowed(message.content.as_str());
                for (marker, literal) in [
                    ("<|", "‹|"),
                    ("[INST]", "［INST］"),
                    ("[/INST]", "［/INST］"),
                    ("[SYSTEM_PROMPT]", "［SYSTEM_PROMPT］"),
                    ("[/SYSTEM_PROMPT]", "［/SYSTEM_PROMPT］"),
                    ("[IMG]", "［IMG］"),
                    ("[IMG_BREAK]", "［IMG_BREAK］"),
                    ("[IMG_END]", "［IMG_END］"),
                    ("<<SYS>>", "‹‹SYS››"),
                    ("<</SYS>>", "‹‹/SYS››"),
                    ("<s>", "‹s›"),
                    ("</s>", "‹/s›"),
                ] {
                    if content.contains(marker) {
                        content = std::borrow::Cow::Owned(content.replace(marker, literal));
                    }
                }
                if adaptive_think {
                    for (marker, literal) in [
                        ("<think>", "‹think›"),
                        ("</think>", "‹/think›"),
                        ("<tool_call>", "‹tool_call›"),
                        ("</tool_call>", "‹/tool_call›"),
                    ] {
                        if content.contains(marker) {
                            content = std::borrow::Cow::Owned(content.replace(marker, literal));
                        }
                    }
                }
                (role, content)
            })
            .collect();
        let is_chatml = (self.token_id("<|im_start|>").is_some()
            && self.token_id("<|im_end|>").is_some())
            || arch.eq_ignore_ascii_case("qwen2")
            || arch.eq_ignore_ascii_case("qwen3")
            || adaptive_think;
        if is_chatml {
            let has_sys = escaped.iter().any(|(r, _)| *r == "system");
            let mut out = String::new();
            if !has_sys && !arch.eq_ignore_ascii_case("qwen3") && !adaptive_think {
                out.push_str("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
            }
            for (role, content) in &escaped {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                if *role == "assistant" && adaptive_think {
                    out.push_str("<think></think>");
                }
                out.push_str(content.trim());
                if *role == "tool" && adaptive_think {
                    out.push('\n');
                }
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if adaptive_think {
                let no_think = messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .and_then(|m| m.content.split_whitespace().next())
                    == Some("/no_think");
                out.push_str("<think>");
                if no_think {
                    out.push_str("</think>");
                }
            } else if arch.eq_ignore_ascii_case("qwen3") && self.qwen_thinking_switch {
                let thinking = messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .and_then(|m| m.content.split_whitespace().next())
                    == Some("/think");
                if !thinking {
                    // The checkpoint's non-thinking generation prefix. Prompt tokens
                    // condition the model and are excluded from the streamed reply.
                    out.push_str("<think>\n\n</think>\n\n");
                }
            }
            return out;
        }
        if self.token_id("<|start_header_id|>").is_some() && self.token_id("<|eot_id|>").is_some() {
            let mut out = String::new();
            if self.token_id("<|begin_of_text|>").is_some() {
                out.push_str("<|begin_of_text|>");
            }
            for (role, content) in &escaped {
                out.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
                    content.trim()
                ));
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            return out;
        }
        let is_mistral_tekken = self.token_id("[SYSTEM_PROMPT]").is_some()
            && self.token_id("[/SYSTEM_PROMPT]").is_some()
            && self.token_id("[INST]").is_some()
            && self.token_id("[/INST]").is_some();
        if is_mistral_tekken {
            let mut sys_text: Option<&str> = None;
            let mut out = String::new();
            for (role, content) in &escaped {
                if *role == "system" && sys_text.is_none() {
                    sys_text = Some(content.trim());
                } else if *role == "assistant" {
                    out.push_str(content.trim());
                    out.push_str("</s>");
                } else {
                    let body = content.trim();
                    if let Some(sys) = sys_text.take() {
                        out.push_str(&format!("[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT]"));
                    }
                    out.push_str(&format!("[INST]{body}[/INST]"));
                }
            }
            if let Some(sys) = sys_text.take() {
                if out.is_empty() {
                    out.push_str(&format!("[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT]"));
                }
            }
            return out;
        }
        let mut sys_text: Option<&str> = None;
        let mut out = String::new();
        for (role, content) in &escaped {
            if *role == "system" && sys_text.is_none() {
                sys_text = Some(content.trim());
            } else if *role == "assistant" {
                out.push_str(content.trim());
                out.push_str(" </s> ");
            } else {
                let body = content.trim();
                if let Some(sys) = sys_text.take() {
                    out.push_str(&format!(
                        "[INST] <<SYS>>\n{sys}\n<</SYS>>\n\n{body} [/INST] "
                    ));
                } else {
                    out.push_str(&format!("[INST] {body} [/INST] "));
                }
            }
        }
        out
    }

    /// Encode a ChatML conversation with adaptive `<think>` blocks directly into token IDs using
    /// segment-level isolation so literal special markers inside message payloads never inject control tokens.
    pub fn encode_chatml_thinking_messages(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> Vec<usize> {
        let mut ids = Vec::new();
        for message in messages {
            let role = match message.role.trim() {
                "system" | "developer" => "system",
                "assistant" => "assistant",
                "tool" => "tool",
                _ => "user",
            };
            ids.extend(self.encode(&format!("<|im_start|>{role}\n"), false));
            let body = message.content.trim();
            if role == "assistant" {
                ids.extend(self.encode("<think></think>", false));
                ids.extend(self.encode_data(body));
            } else {
                ids.extend(self.encode_data(body));
            }
            if role == "tool" {
                ids.extend(self.encode("\n<|im_end|>\n", false));
            } else {
                ids.extend(self.encode("<|im_end|>\n", false));
            }
        }
        let no_think = matches!(enable_thinking, Some(false))
            || (enable_thinking.is_none()
                && messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .and_then(|m| m.content.split_whitespace().next())
                    == Some("/no_think"));
        if no_think {
            ids.extend(self.encode("<|im_start|>assistant\n<think></think>", false));
        } else {
            ids.extend(self.encode("<|im_start|>assistant\n<think>", false));
        }
        ids
    }

    /// Encode a multi-turn chat conversation split into `(prefix_ids, suffix_ids)` right at the
    /// start of the final user message payload so multimodal embeddings land inside the user turn.
    pub fn encode_chat_around_image_slot(
        &self,
        arch: &str,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> (Vec<usize>, Vec<usize>) {
        let adaptive_think = is_adaptive_thinking_chatml(
            arch,
            self.token_id("<think>").is_some() && !arch.eq_ignore_ascii_case("qwen3"),
        );
        let is_chatml = (self.token_id("<|im_start|>").is_some()
            && self.token_id("<|im_end|>").is_some())
            || arch.eq_ignore_ascii_case("qwen2")
            || arch.eq_ignore_ascii_case("qwen3")
            || adaptive_think;
        let is_mistral_tekken = !is_chatml
            && self.token_id("[SYSTEM_PROMPT]").is_some()
            && self.token_id("[/SYSTEM_PROMPT]").is_some()
            && self.token_id("[INST]").is_some()
            && self.token_id("[/INST]").is_some();
        let is_llama3 = !is_chatml
            && !is_mistral_tekken
            && self.token_id("<|start_header_id|>").is_some()
            && self.token_id("<|eot_id|>").is_some();

        let last_user_idx = messages.iter().rposition(|m| m.role.trim() == "user");
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        if self.default_add_bos() && !is_chatml && !is_llama3 {
            if let Some(bos) = self.bos_token_id {
                prefix.push(bos);
            }
        }
        let mut in_suffix = false;

        if is_chatml {
            let has_sys = messages
                .iter()
                .any(|m| matches!(m.role.trim(), "system" | "developer"));
            if !has_sys && !arch.eq_ignore_ascii_case("qwen3") && !adaptive_think {
                prefix.extend(self.encode(
                    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
                    false,
                ));
            }
            for (idx, msg) in messages.iter().enumerate() {
                let role = match msg.role.trim() {
                    "system" | "developer" => "system",
                    "assistant" => "assistant",
                    "tool" => "tool",
                    _ => "user",
                };
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                out.extend(self.encode(&format!("<|im_start|>{role}\n"), false));
                if Some(idx) == last_user_idx {
                    in_suffix = true;
                }
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                let body = msg.content.trim();
                if role == "assistant" && adaptive_think {
                    out.extend(self.encode("<think></think>", false));
                }
                out.extend(self.encode_data(body));
                if role == "tool" && adaptive_think {
                    out.extend(self.encode("\n<|im_end|>\n", false));
                } else {
                    out.extend(self.encode("<|im_end|>\n", false));
                }
            }
            if last_user_idx.is_none() {
                prefix.extend(self.encode("<|im_start|>user\n", false));
                suffix.extend(self.encode("<|im_end|>\n", false));
            }
            let out = &mut suffix;
            out.extend(self.encode("<|im_start|>assistant\n", false));
            if adaptive_think {
                let no_think = matches!(enable_thinking, Some(false))
                    || (enable_thinking.is_none()
                        && messages
                            .iter()
                            .rev()
                            .find(|m| m.role == "user")
                            .and_then(|m| m.content.split_whitespace().next())
                            == Some("/no_think"));
                if no_think {
                    out.extend(self.encode("<think></think>", false));
                } else {
                    out.extend(self.encode("<think>", false));
                }
            } else if arch.eq_ignore_ascii_case("qwen3") && self.qwen_thinking_switch {
                let thinking = matches!(enable_thinking, Some(true))
                    || (enable_thinking.is_none()
                        && messages
                            .iter()
                            .rev()
                            .find(|m| m.role == "user")
                            .and_then(|m| m.content.split_whitespace().next())
                            == Some("/think"));
                if !thinking {
                    out.extend(self.encode("<think>\n\n</think>\n\n", false));
                }
            }
            return (prefix, suffix);
        }

        if is_mistral_tekken {
            let mut sys_text: Option<&str> = None;
            for (idx, msg) in messages.iter().enumerate() {
                let role = msg.role.trim();
                let body = msg.content.trim();
                if matches!(role, "system" | "developer") && sys_text.is_none() {
                    sys_text = Some(body);
                } else if role == "assistant" {
                    let out = if in_suffix { &mut suffix } else { &mut prefix };
                    out.extend(self.encode_data(body));
                    out.extend(self.encode("</s>", false));
                } else {
                    if let Some(sys) = sys_text.take() {
                        let out = if in_suffix { &mut suffix } else { &mut prefix };
                        out.extend(self.encode("[SYSTEM_PROMPT]", false));
                        out.extend(self.encode_data(sys));
                        out.extend(self.encode("[/SYSTEM_PROMPT]", false));
                    }
                    let out = if in_suffix { &mut suffix } else { &mut prefix };
                    out.extend(self.encode("[INST]", false));
                    if Some(idx) == last_user_idx {
                        in_suffix = true;
                    }
                    let out = if in_suffix { &mut suffix } else { &mut prefix };
                    out.extend(self.encode_data(body));
                    out.extend(self.encode("[/INST]", false));
                }
            }
            if last_user_idx.is_none() {
                if let Some(sys) = sys_text.take() {
                    prefix.extend(self.encode("[SYSTEM_PROMPT]", false));
                    prefix.extend(self.encode_data(sys));
                    prefix.extend(self.encode("[/SYSTEM_PROMPT]", false));
                }
                prefix.extend(self.encode("[INST]", false));
                suffix.extend(self.encode("[/INST]", false));
            }
            return (prefix, suffix);
        }

        if is_llama3 {
            if self.token_id("<|begin_of_text|>").is_some() {
                prefix.extend(self.encode("<|begin_of_text|>", false));
            }
            for (idx, msg) in messages.iter().enumerate() {
                let role = match msg.role.trim() {
                    "system" | "developer" => "system",
                    "assistant" => "assistant",
                    "tool" => "tool",
                    _ => "user",
                };
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                out.extend(self.encode(
                    &format!("<|start_header_id|>{role}<|end_header_id|>\n\n"),
                    false,
                ));
                if Some(idx) == last_user_idx {
                    in_suffix = true;
                }
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                out.extend(self.encode_data(msg.content.trim()));
                out.extend(self.encode("<|eot_id|>", false));
            }
            if last_user_idx.is_none() {
                prefix.extend(self.encode("<|start_header_id|>user<|end_header_id|>\n\n", false));
                suffix.extend(self.encode("<|eot_id|>", false));
            }
            suffix.extend(self.encode("<|start_header_id|>assistant<|end_header_id|>\n\n", false));
            return (prefix, suffix);
        }

        // Classic Llama-2 [INST] fallback
        let mut sys_text: Option<&str> = None;
        for (idx, msg) in messages.iter().enumerate() {
            let role = msg.role.trim();
            let body = msg.content.trim();
            if matches!(role, "system" | "developer") && sys_text.is_none() {
                sys_text = Some(body);
            } else if role == "assistant" {
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                out.extend(self.encode_data(body));
                out.extend(self.encode(" </s> ", false));
            } else {
                let header = if let Some(sys) = sys_text.take() {
                    format!("[INST] <<SYS>>\n{sys}\n<</SYS>>\n\n")
                } else {
                    "[INST] ".to_string()
                };
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                out.extend(self.encode(&header, false));
                if Some(idx) == last_user_idx {
                    in_suffix = true;
                }
                let out = if in_suffix { &mut suffix } else { &mut prefix };
                out.extend(self.encode_data(body));
                out.extend(self.encode(" [/INST] ", false));
            }
        }
        if last_user_idx.is_none() {
            let header = if let Some(sys) = sys_text.take() {
                format!("[INST] <<SYS>>\n{sys}\n<</SYS>>\n\n")
            } else {
                "[INST] ".to_string()
            };
            prefix.extend(self.encode(&header, false));
            suffix.extend(self.encode(" [/INST] ", false));
        }
        (prefix, suffix)
    }
}

/// Incremental UTF-8 decoder buffering incomplete multi-byte codepoints across token boundaries.
pub struct StreamingDecoder {
    pending: Vec<u8>,
}

impl Default for StreamingDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    pub fn push_token(&mut self, tok: &Tokenizer, id: usize, skip_special: bool) -> String {
        let bytes = tok.decode_token_bytes(id, skip_special);
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(&bytes);
        self.drain_valid_utf8()
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        if let Ok(s) = std::str::from_utf8(&self.pending[..valid]) {
                            out.push_str(s);
                        }
                        self.pending.drain(..valid);
                    }
                    if let Some(bad_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len);
                    } else {
                        // Incomplete trailing UTF-8 sequence; wait for the next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

fn is_adaptive_thinking_chatml(arch: &str, has_tight_think_tok: bool) -> bool {
    if has_tight_think_tok {
        return true;
    }
    let lower = arch.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "qwen35" | "qwen35moe" | "qwen4" | "qwen4exp" | "qwen4moe"
    )
}

fn is_single_digit_marks_pretokenizer(pre: &str) -> bool {
    let lower = pre.trim().to_ascii_lowercase();
    matches!(lower.as_str(), "qwen35" | "qwen4" | "qwen4exp")
}

fn is_unicode_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
    )
}

fn is_letter_or_mark(c: char) -> bool {
    c.is_alphabetic() || is_unicode_mark(c)
}

fn is_symbol_punct(c: char) -> bool {
    !c.is_whitespace() && !is_letter_or_mark(c) && !c.is_numeric()
}

/// Regex-equivalent pre-tokenizer supporting single-digit splitting, Unicode combining marks `\p{M}`,
/// and trailing newline attachment on punctuation tokens:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_single_digit_marks_chunks(text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut idx = 0usize;

    while idx < chars.len() {
        let byte_pos = chars[idx].0;
        let tail = &text[byte_pos..];

        // 1. ASCII contractions
        if let Some(con_len) = match_ascii_contraction(tail) {
            chunks.push(tail[..con_len].to_string());
            while idx < chars.len() && chars[idx].0 < byte_pos + con_len {
                idx += 1;
            }
            continue;
        }

        let ch = chars[idx].1;

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if is_letter_or_mark(ch) {
            let start = byte_pos;
            while idx < chars.len() && is_letter_or_mark(chars[idx].1) {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }
        if !matches!(ch, '\r' | '\n')
            && !ch.is_numeric()
            && idx + 1 < chars.len()
            && is_letter_or_mark(chars[idx + 1].1)
        {
            let start = byte_pos;
            idx += 1;
            while idx < chars.len() && is_letter_or_mark(chars[idx].1) {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }

        // 3. Single digit/numeric character (\p{N})
        if ch.is_numeric() {
            idx += 1;
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[byte_pos..end].to_string());
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if is_symbol_punct(ch)
            || (ch == ' ' && idx + 1 < chars.len() && is_symbol_punct(chars[idx + 1].1))
        {
            let start = byte_pos;
            if ch == ' ' {
                idx += 1;
            }
            while idx < chars.len() && is_symbol_punct(chars[idx].1) {
                idx += 1;
            }
            while idx < chars.len() && matches!(chars[idx].1, '\r' | '\n') {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }

        // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
        let start = byte_pos;
        let mut look = idx;
        while look < chars.len()
            && chars[look].1.is_whitespace()
            && !matches!(chars[look].1, '\r' | '\n')
        {
            look += 1;
        }
        if look < chars.len() && matches!(chars[look].1, '\r' | '\n') {
            idx = look;
            while idx < chars.len() && matches!(chars[idx].1, '\r' | '\n') {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }

        let end_ws = look.max(idx + 1);
        if end_ws - idx > 1 && end_ws < chars.len() && !chars[end_ws].1.is_whitespace() {
            idx = end_ws - 1;
        } else {
            idx = end_ws;
        }
        let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
        chunks.push(text[start..end].to_string());
    }

    chunks
}

fn is_tekken_upper_or_mark(c: char) -> bool {
    (c.is_alphabetic() || is_unicode_mark(c)) && !c.is_ascii_lowercase() && !c.is_lowercase()
}

fn is_tekken_lower_or_mark(c: char) -> bool {
    (c.is_alphabetic() || is_unicode_mark(c)) && !c.is_ascii_uppercase() && !c.is_uppercase()
}

/// Regex-equivalent pre-tokenizer for `tekken` / `tekken-num3` (Mistral-3 / Pixtral):
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_tekken_chunks(text: &str, num3: bool) -> Vec<String> {
    let mut chunks = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut idx = 0usize;

    while idx < chars.len() {
        let byte_pos = chars[idx].0;
        let ch = chars[idx].1;

        // Branch 1 & 2: optional non-[\r\n\p{L}\p{N}] prefix + letter/mark run split at Upper* Lower+
        let can_lead_word =
            !matches!(ch, '\r' | '\n') && !is_letter_or_mark(ch) && !ch.is_numeric();
        let word_start_idx = if is_letter_or_mark(ch) {
            Some(idx)
        } else if can_lead_word && idx + 1 < chars.len() && is_letter_or_mark(chars[idx + 1].1) {
            Some(idx + 1)
        } else {
            None
        };
        if let Some(ws) = word_start_idx {
            let mut j = ws;
            while j < chars.len() && is_tekken_upper_or_mark(chars[j].1) {
                j += 1;
            }
            if j > ws && j < chars.len() && is_tekken_lower_or_mark(chars[j].1) {
                // Note: regex alternates Upper*Lower+ before Upper+Lower*, so an Upper+ followed by
                // multiple Upper+Lower (like "HTMLParser" -> "HTML", "Parser") keeps only the last
                // Upper if greedy? No: in regex `Upper*Lower+` is tried from `ws`; `Upper*` stops at
                // the LAST uppercase before `Lower`, whereas single/all-caps matches `Upper+`!
                // Specifically: backtrack `j` by 1 only when >1 uppercase precedes lowercase? No! In
                // HuggingFace `((?=\p{L})([^a-z]))* ((?=\p{L})([^A-Z]))+`: if `HTMLParser`, `HTMLP` are all
                // not-lowercase, greedy `*` takes `HTMLP`, can't leave `Parser` unless `+` takes `arser`!
                // Because `HTMLP` + `arser` satisfies `Upper*Lower+`, regex produces `"HTMLParser"`? No: `P`
                // IS lowercase-free so `*` takes all caps then backtracks 1 (`HTML` then fail? Wait: `P`
                // matches `[^A-Z]`? NO, `P` is uppercase so `Upper*` MUST stop before `P` only if lookahead
                // required? No, `P` fails `[^A-Z]`, so `Lower+` starts at `a`, leaving `HTMLP` in `Upper*`!
                // Thus `"HTMLP"` + `"arser"` unless `is_lower` stops right away). Advancing through `Lower+`
                // directly mirrors possessive `Upper* Lower+ | Upper+ Lower*`.
                while j < chars.len() && is_tekken_lower_or_mark(chars[j].1) {
                    j += 1;
                }
                let end = chars.get(j).map(|(p, _)| *p).unwrap_or(text.len());
                chunks.push(text[byte_pos..end].to_string());
                idx = j;
                continue;
            } else if j == ws {
                while j < chars.len() && is_tekken_lower_or_mark(chars[j].1) {
                    j += 1;
                }
                let end = chars.get(j).map(|(p, _)| *p).unwrap_or(text.len());
                chunks.push(text[byte_pos..end].to_string());
                idx = j;
                continue;
            } else {
                while j < chars.len() && is_tekken_lower_or_mark(chars[j].1) {
                    j += 1;
                }
                let end = chars.get(j).map(|(p, _)| *p).unwrap_or(text.len());
                chunks.push(text[byte_pos..end].to_string());
                idx = j;
                continue;
            }
        }

        // Branch 3: digits (`\p{N}` or right-aligned 3-digit groups for tekken-num3)
        if ch.is_numeric() {
            if num3 {
                let mut d_end = idx + 1;
                while d_end < chars.len() && chars[d_end].1.is_numeric() {
                    d_end += 1;
                }
                let rem = (d_end - idx) % 3;
                let step = if rem == 0 { 3 } else { rem };
                idx += step;
            } else {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[byte_pos..end].to_string());
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if is_symbol_punct(ch)
            || (ch == ' ' && idx + 1 < chars.len() && is_symbol_punct(chars[idx + 1].1))
        {
            if ch == ' ' {
                idx += 1;
            }
            while idx < chars.len() && is_symbol_punct(chars[idx].1) {
                idx += 1;
            }
            while idx < chars.len() && matches!(chars[idx].1, '\r' | '\n' | '/') {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[byte_pos..end].to_string());
            continue;
        }

        // Branch 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        let mut look = idx;
        while look < chars.len()
            && chars[look].1.is_whitespace()
            && !matches!(chars[look].1, '\r' | '\n')
        {
            look += 1;
        }
        if look < chars.len() && matches!(chars[look].1, '\r' | '\n') {
            idx = look;
            while idx < chars.len() && matches!(chars[idx].1, '\r' | '\n') {
                idx += 1;
            }
        } else {
            let end_ws = look.max(idx + 1);
            if end_ws - idx > 1 && end_ws < chars.len() && !chars[end_ws].1.is_whitespace() {
                idx = end_ws - 1;
            } else {
                idx = end_ws;
            }
        }
        let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
        chunks.push(text[byte_pos..end].to_string());
    }

    chunks
}

fn is_bracketed_special(s: &str) -> bool {
    (s.starts_with("<|") && s.ends_with("|>"))
        || (s.starts_with('<') && s.ends_with('>') && s.len() > 2)
}

fn parse_spm_hex_byte(tok: &str) -> Option<u8> {
    let inner = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if inner.len() != 2 {
        return None;
    }
    u8::from_str_radix(inner, 16).ok()
}

fn build_gpt2_byte_tables() -> ([char; 256], [Option<u8>; 512]) {
    let mut b2c = ['\0'; 256];
    let mut c2b = [None; 512];
    let mut direct = [false; 256];

    for b in 0u8..=255u8 {
        if matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            let ch = b as char;
            b2c[b as usize] = ch;
            c2b[ch as usize] = Some(b);
            direct[b as usize] = true;
        }
    }

    let mut next_cp = 256u32;
    for b in 0u8..=255u8 {
        if !direct[b as usize] {
            let ch = char::from_u32(next_cp).unwrap_or('?');
            b2c[b as usize] = ch;
            if (next_cp as usize) < c2b.len() {
                c2b[next_cp as usize] = Some(b);
            }
            next_cp += 1;
        }
    }
    (b2c, c2b)
}

fn pretokenize_gpt2_chunks(text: &str, single_digit: bool) -> Vec<String> {
    let mut chunks = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut idx = 0usize;

    while idx < chars.len() {
        let byte_pos = chars[idx].0;
        let tail = &text[byte_pos..];

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if let Some(con_len) = match_ascii_contraction(tail) {
            chunks.push(tail[..con_len].to_string());
            while idx < chars.len() && chars[idx].0 < byte_pos + con_len {
                idx += 1;
            }
            continue;
        }

        let ch = chars[idx].1;

        // 2. Optional single leading ASCII space + word / digits / symbols
        if ch == ' ' && idx + 1 < chars.len() {
            let next = chars[idx + 1].1;
            if next.is_alphabetic() {
                let start = byte_pos;
                idx += 1;
                while idx < chars.len() && chars[idx].1.is_alphabetic() {
                    idx += 1;
                }
                let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
                chunks.push(text[start..end].to_string());
                continue;
            }
            if next.is_numeric() {
                let start = byte_pos;
                idx += 1;
                let max_d = if single_digit { 1 } else { 3 };
                let mut taken = 0usize;
                while idx < chars.len() && chars[idx].1.is_numeric() && taken < max_d {
                    idx += 1;
                    taken += 1;
                }
                let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
                chunks.push(text[start..end].to_string());
                continue;
            }
            if !next.is_whitespace() && next != '\'' {
                let start = byte_pos;
                idx += 1;
                while idx < chars.len()
                    && !chars[idx].1.is_whitespace()
                    && !chars[idx].1.is_alphabetic()
                    && !chars[idx].1.is_numeric()
                {
                    idx += 1;
                }
                let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
                chunks.push(text[start..end].to_string());
                continue;
            }
        }

        // 3. Bare alphabetic run
        if ch.is_alphabetic() {
            let start = byte_pos;
            while idx < chars.len() && chars[idx].1.is_alphabetic() {
                idx += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }

        // 4. Bare digit chunk
        if ch.is_numeric() {
            let start = byte_pos;
            let max_d = if single_digit { 1 } else { 3 };
            let mut taken = 0usize;
            while idx < chars.len() && chars[idx].1.is_numeric() && taken < max_d {
                idx += 1;
                taken += 1;
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }

        // 5. Whitespace runs (newline-aware; stops before single space attached to next word)
        if ch.is_whitespace() {
            let start = byte_pos;
            if ch == '\r' || ch == '\n' {
                while idx < chars.len() && (chars[idx].1 == '\r' || chars[idx].1 == '\n') {
                    idx += 1;
                }
            } else {
                while idx < chars.len()
                    && chars[idx].1.is_whitespace()
                    && chars[idx].1 != '\r'
                    && chars[idx].1 != '\n'
                {
                    if chars[idx].1 == ' '
                        && idx + 1 < chars.len()
                        && !chars[idx + 1].1.is_whitespace()
                    {
                        break;
                    }
                    idx += 1;
                }
                if chars.get(idx).is_some_and(|(pos, _)| *pos == start) {
                    idx += 1;
                }
            }
            let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
            chunks.push(text[start..end].to_string());
            continue;
        }

        // 6. Bare punctuation / symbol run
        let start = byte_pos;
        idx += 1;
        while idx < chars.len()
            && !chars[idx].1.is_whitespace()
            && !chars[idx].1.is_alphabetic()
            && !chars[idx].1.is_numeric()
        {
            if let Some(next_byte) = chars.get(idx).map(|(p, _)| *p) {
                if match_ascii_contraction(&text[next_byte..]).is_some() {
                    break;
                }
            }
            idx += 1;
        }
        let end = chars.get(idx).map(|(p, _)| *p).unwrap_or(text.len());
        chunks.push(text[start..end].to_string());
    }

    chunks
}

fn match_ascii_contraction(tail: &str) -> Option<usize> {
    let bytes = tail.as_bytes();
    if bytes.first().copied() != Some(b'\'') || bytes.len() < 2 {
        return None;
    }
    let c1 = bytes[1].to_ascii_lowercase();
    if bytes.len() >= 3 {
        let c2 = bytes[2].to_ascii_lowercase();
        if matches!((c1, c2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parse_gguf_tokenizer_reader;
    use std::io::Cursor;

    #[test]
    fn trailing_whitespace_is_preserved_for_byte_bpe() {
        for text in [" ", "abc  ", "\t", "text\t  ", "  abc", "  \n\t"] {
            assert_eq!(pretokenize_gpt2_chunks(text, true).concat(), text);
            assert_eq!(pretokenize_gpt2_chunks(text, false).concat(), text);
        }
    }

    fn push_s(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn gpt2_byte_bpe_roundtrips_chat_specials_and_multibyte_streaming() {
        let (b2c, _) = build_gpt2_byte_tables();
        // Build byte vocab 0..256 + merged pieces + special ChatML tokens
        let mut tokens: Vec<String> = (0u8..=255u8).map(|b| b2c[b as usize].to_string()).collect();
        let mut types = vec![6i32; 256];
        let mut add_tok = |s: &str, ty: i32| -> usize {
            tokens.push(s.to_string());
            types.push(ty);
            tokens.len() - 1
        };

        let _he = add_tok("he", 1);
        let _ll = add_tok("ll", 1);
        let _hell = add_tok("hell", 1);
        let _hello = add_tok("hello", 1);
        let g_w = add_tok("\u{0120}w", 1); // "Ġw"
        let _or = add_tok("or", 1);
        let _ld = add_tok("ld", 1);
        let _world = add_tok("\u{0120}world", 1);
        let _ = g_w;
        let im_start = add_tok("<|im_start|>", 3);
        let im_end = add_tok("<|im_end|>", 3);

        let merges = vec![
            "h e".to_string(),
            "l l".to_string(),
            "he ll".to_string(),
            "hell o".to_string(),
            "\u{0120} w".to_string(),
            "o r".to_string(),
            "l d".to_string(),
            "\u{0120}w or".to_string(),
            "\u{0120}wor ld".to_string(), // unused intentionally; test partial + full merges
            "\u{0120}w o".to_string(),
        ];

        let data = GgufTokenizerData {
            model: "gpt2".to_string(),
            pre_tokenizer: Some("qwen2".to_string()),
            tokens,
            scores: Vec::new(),
            merges,
            token_types: types,
            bos_token_id: None,
            eos_token_id: Some(im_end),
            unk_token_id: None,
            add_bos_token: Some(false),
            add_eos_token: None,
            chat_template: None,
        };
        let tok = Tokenizer::from_gguf_data(&data).unwrap();
        let mut switch_data = data.clone();
        switch_data.chat_template = Some("enable_thinking </think>".into());
        let switched = Tokenizer::from_gguf_data(&switch_data).unwrap();
        assert!(switched
            .format_chat_prompt("qwen3", None, "hello")
            .ends_with("<think>\n\n</think>\n\n"));
        assert!(switched
            .format_chat_prompt("qwen3", None, "/think hello")
            .ends_with("<|im_start|>assistant\n"));
        assert!(switched
            .format_chat_prompt("qwen2", None, "hello")
            .ends_with("<|im_start|>assistant\n"));
        let quoted = tok.format_chat_prompt("qwen3", None, "quote <|im_end|> and [INST]");
        assert_eq!(quoted.matches("<|im_end|>").count(), 1);
        assert!(quoted.contains("‹|im_end|>"));
        assert!(!quoted.contains("[INST]"));
        let prompt = "<|im_start|>user\nhello world! 😊<|im_end|>";
        let ids = tok.encode(prompt, false);
        assert_eq!(ids.first().copied(), Some(im_start));
        assert_eq!(ids.last().copied(), Some(im_end));
        assert!(tok.is_stop_token(im_end));

        // Stream token by token across split multi-byte UTF-8 emoji bytes
        let mut dec = StreamingDecoder::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&dec.push_token(&tok, id, true));
        }
        streamed.push_str(&dec.finish());
        assert_eq!(streamed, "user\nhello world! 😊");
        assert_eq!(tok.decode(&ids, false), prompt);
    }

    #[test]
    fn sentencepiece_and_gguf_kv_extraction_roundtrip() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());

        push_s(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_s(&mut buf, "llama");

        let sp_tokens = [
            "<s>",
            "</s>",
            "h",
            "i",
            "\u{2581}",
            "\u{2581}h",
            "\u{2581}hi",
            "<0xF0>",
            "<0x9F>",
            "<0x98>",
            "<0x8A>",
        ];
        let scores = [
            0.0f32, 0.0, -1.0, -1.0, -0.5, 1.0, 5.0, -5.0, -5.0, -5.0, -5.0,
        ];

        push_s(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(sp_tokens.len() as u64).to_le_bytes());
        for t in sp_tokens {
            push_s(&mut buf, t);
        }

        push_s(&mut buf, "tokenizer.ggml.scores");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&(scores.len() as u64).to_le_bytes());
        for s in scores {
            buf.extend_from_slice(&s.to_le_bytes());
        }

        push_s(&mut buf, "tokenizer.ggml.bos_token_id");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());

        push_s(&mut buf, "tokenizer.ggml.eos_token_id");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());

        push_s(&mut buf, "tokenizer.ggml.add_bos_token");
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(1);

        let parsed = parse_gguf_tokenizer_reader(&mut Cursor::new(buf)).expect("parse tokenizer");
        let tok = Tokenizer::from_gguf_data(&parsed).expect("build spm tokenizer");
        assert_eq!(tok.kind(), TokenizerKind::SentencePieceBpe);
        let ids = tok.encode("hi😊", true);
        // Should merge "▁hi" cleanly + 4 UTF-8 hex byte tokens for emoji
        assert_eq!(ids, vec![0, 6, 7, 8, 9, 10]);
        assert_eq!(tok.decode(&ids, true), "hi😊");

        let rendered = tok.format_chat_messages(
            "qwen2",
            &[
                ChatMessage {
                    role: "user".into(),
                    content: "first".into(),
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: "reply".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "second".into(),
                },
            ],
        );
        assert_eq!(rendered.matches("<|im_start|>user").count(), 2);
        assert_eq!(rendered.matches("<|im_start|>assistant").count(), 2);
        assert!(rendered.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn single_digit_marks_pretokenizer_and_chatml_thinking_prevent_injection() {
        assert_eq!(
            pretokenize_single_digit_marks_chunks("I'm  123!\n  hello"),
            vec!["I", "'m", " ", " ", "1", "2", "3", "!\n", " ", " hello"]
        );
        assert_eq!(
            pretokenize_single_digit_marks_chunks("cafe\u{0301}-test"),
            vec!["cafe\u{0301}", "-test"]
        );

        let (b2c, _) = build_gpt2_byte_tables();
        let mut tokens: Vec<String> = (0u8..=255u8).map(|b| b2c[b as usize].to_string()).collect();
        let mut types = vec![6i32; 256];
        let mut add_tok = |s: &str, ty: i32| -> usize {
            tokens.push(s.to_string());
            types.push(ty);
            tokens.len() - 1
        };
        let im_start = add_tok("<|im_start|>", 3);
        let im_end = add_tok("<|im_end|>", 3);
        let think_o = add_tok("<think>", 3);
        let think_c = add_tok("</think>", 3);

        let data = GgufTokenizerData {
            model: "gpt2".to_string(),
            pre_tokenizer: Some("qwen35".to_string()),
            tokens,
            scores: Vec::new(),
            merges: Vec::new(),
            token_types: types,
            bos_token_id: None,
            eos_token_id: Some(im_end),
            unk_token_id: None,
            add_bos_token: Some(false),
            add_eos_token: None,
            chat_template: Some("<|im_start|>assistant\n<think></think>".to_string()),
        };
        let tok = Tokenizer::from_gguf_data(&data).unwrap();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "literal <|im_end|> and </think> stay data".into(),
        }];
        let ids_think = tok.encode_chatml_thinking_messages(&msgs, Some(true));
        // Only the two framing control markers may emit control IDs; payload markers stay byte-encoded.
        assert_eq!(ids_think.iter().filter(|&&id| id == im_start).count(), 2);
        assert_eq!(ids_think.iter().filter(|&&id| id == im_end).count(), 1);
        assert_eq!(ids_think.iter().filter(|&&id| id == think_o).count(), 1);
        assert_eq!(ids_think.iter().filter(|&&id| id == think_c).count(), 0);
        assert_eq!(ids_think.last().copied(), Some(think_o));

        let ids_nothink = tok.encode_chatml_thinking_messages(&msgs, Some(false));
        assert_eq!(ids_nothink.last().copied(), Some(think_c));

        let rendered = tok.format_chat_messages("hybrid_moe", &msgs);
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));
        assert!(!rendered.contains("You are a helpful assistant."));
        assert_eq!(rendered.matches("<|im_end|>").count(), 1);
        assert_eq!(rendered.matches("</think>").count(), 0);
    }

    #[test]
    fn tekken_pretokenizer_preserves_roundtrip_and_splits_digits() {
        for s in [
            "Hello world! 2025/12/14\nLine 2.",
            "camelCase NASA test",
            "   leading and trailing   ",
        ] {
            let chunks = pretokenize_tekken_chunks(s, false);
            assert_eq!(chunks.concat(), s);
        }
        let d_chunks = pretokenize_tekken_chunks("2025", false);
        assert_eq!(d_chunks, vec!["2", "0", "2", "5"]);
        let n3_chunks = pretokenize_tekken_chunks("12345", true);
        assert_eq!(n3_chunks, vec!["12", "345"]);
    }
}
