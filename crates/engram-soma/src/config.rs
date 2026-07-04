use serde::{Deserialize, Serialize};

/// Ollama's OpenAI-compatible endpoint (this machine's default engine).
const DEFAULT_BASE_URL: &str = "http://localhost:11434/v1";
/// Reasoner model with solid tool-use that fits 8 GB VRAM at Q4.
const DEFAULT_MODEL: &str = "qwen2.5:7b-instruct";
/// Ollama ignores the key, but the client requires a non-empty value.
const DEFAULT_API_KEY: &str = "ollama";

/// Connection + sampling config for the [`crate::SomaClient`].
///
/// The `base_url` is the swap point between engines: `http://localhost:11434/v1`
/// for Ollama here, a vLLM endpoint on bigger hardware — same code.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SomaConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

impl Default for SomaConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key: DEFAULT_API_KEY.to_string(),
            // Low temperature: agent/tool-use wants determinism, not creativity.
            temperature: Some(0.2),
            max_tokens: None,
        }
    }
}

impl SomaConfig {
    /// Read overrides from `SOMA_BASE_URL` / `SOMA_MODEL` / `SOMA_API_KEY`,
    /// falling back to the defaults above.
    pub fn from_env() -> Self {
        let d = Self::default();
        Self {
            base_url: std::env::var("SOMA_BASE_URL").unwrap_or(d.base_url),
            model: std::env::var("SOMA_MODEL").unwrap_or(d.model),
            api_key: std::env::var("SOMA_API_KEY").unwrap_or(d.api_key),
            temperature: d.temperature,
            max_tokens: d.max_tokens,
        }
    }
}
