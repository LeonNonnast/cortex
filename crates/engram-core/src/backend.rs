//! The `Backend` trait: the seam between engram-core and an inference engine.
//!
//! Everything that crosses this boundary is engine-neutral and (where it needs
//! to be persisted) `serde`-serializable. The candle adapter converts its
//! `Tensor`s to/from these plain types.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Where inference runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cpu => write!(f, "cpu"),
            Device::Cuda(i) => write!(f, "cuda:{i}"),
        }
    }
}

/// Sampling configuration for a continuation request.
///
/// NB: a `SamplerConfig` is **not** part of a snapshot — it parameterizes a
/// branch. The same frozen state can be continued under different samplers,
/// which is exactly what enables what-if branching (SPEC.md §3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplerConfig {
    /// `0.0` => greedy (argmax), fully deterministic.
    pub temperature: f64,
    pub top_p: Option<f64>,
    /// Seed for the sampler RNG (only relevant when `temperature > 0`).
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: None, seed: 42 }
    }
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        Self::default()
    }
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }
}

/// Per-layer hidden-state activations captured at one generation step.
///
/// Backend-agnostic on purpose: plain `f32` vectors so engram-core needs no
/// tensor library. Index 0 is the embedding output; subsequent entries are the
/// output of each decoder layer, for the *current* token position.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerActivations {
    pub per_layer: Vec<Vec<f32>>,
    pub hidden_size: usize,
}

impl LayerActivations {
    pub fn num_layers(&self) -> usize {
        self.per_layer.len()
    }
}

/// Result of advancing generation by one token.
#[derive(Clone, Debug)]
pub struct StepResult {
    /// The token the backend sampled at this step.
    pub token: u32,
    /// Hidden states per layer at the position that produced `token`.
    pub activations: LayerActivations,
    /// The full next-token distribution as raw (pre-softmax) logits over the
    /// vocabulary, for the position that produced `token`. This is what the
    /// model "would say next"; fidelity metrics (KL between two runs) read it.
    /// Independent of the sampler — `token` is one draw from this distribution.
    pub logits: Vec<f32>,
}

/// The serializable payload of a snapshot.
///
/// `kv_blob` is opaque to the core — the backend owns its (de)serialization
/// (e.g. safetensors). Metadata is engine-neutral so the branch tree and CLI
/// can reason about a snapshot without loading the heavy KV bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuntimeState {
    pub schema_version: u32,
    pub token_ids: Vec<u32>,
    pub position: usize,
    pub rng_seed: u64,
    /// Number of RNG draws made since the seed — lets a restore fast-forward the
    /// RNG to its exact state, so temperature>0 resume is bit-exact too.
    pub rng_draws: u64,
    /// Backend-owned serialization of the KV-cache.
    pub kv_blob: Vec<u8>,
}

/// A lossy transform applied to a snapshot's KV-cache to probe how much of the
/// runtime state is actually needed to preserve understanding — the compression
/// curve (SPEC §11). Applied between freeze and restore; fidelity is then the KL
/// of the restored run against the uncompressed (full-KV) run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compression {
    /// Keep the full f32 KV — the fidelity anchor (lossless).
    None,
    /// Symmetric quantization of the KV. `bits` ∈ {8, 4}. `per_vector` scales each
    /// head_dim vector by its own max (per-(head,position) granularity) instead of
    /// one scale per whole tensor — the fix for the per-tensor int4 cliff.
    Quant { bits: u8, per_vector: bool },
    /// Token eviction: keep `keep` KV positions total — the first `sink` of them
    /// (StreamingLLM "attention sink" tokens) plus the most recent `keep - sink`.
    /// `sink = 0` is pure recency (sliding window). Byte savings ∝ keep / total.
    /// If `importance` is set, the recent window is replaced by the highest
    /// attention-mass key positions (H2O-style heavy hitters).
    Evict { keep: usize, sink: usize, importance: bool },
    /// Not a KV transform: the text baseline. Re-prefill from the last `keep`
    /// document tokens (no snapshot restore). The competitor latent state must
    /// beat — text is ~four orders of magnitude denser per byte than the KV.
    Text { keep: usize },
    /// Not a KV transform: the *smart* text baseline. Rather than keeping the
    /// last `keep` tokens (recency truncation, which drops a mid-document fact),
    /// keep the `keep`-token budget of sentences most relevant to the probe
    /// question — scored with BM25, the mechanism a query-aware text compressor
    /// (e.g. Headroom's relevance module) uses — re-emitted in original document
    /// order, then re-prefill. The *hard* text competitor for the compression
    /// curve: a compressor that actively tries to retain the queried fact within
    /// the same byte/token budget, so latent state has to beat smart text, not
    /// just truncated text. Handled before `degrade_state` (no KV path).
    TextSmart { keep: usize },
    /// State-editing probe (not compression): perturb every KV value by a
    /// uniform `±pct%`. Measures how robust the stored understanding is to an
    /// edited state — the first step toward steering toward states no prompt
    /// could produce. Bytes are unchanged.
    Noise { pct: usize },
}

/// What a [`Compression`] cost and kept — the x-axis of the compression curve.
#[derive(Clone, Copy, Debug)]
pub struct CompressionStats {
    /// Bytes of the full, uncompressed (f32) KV blob.
    pub full_bytes: usize,
    /// Honest storage cost of the chosen representation.
    pub effective_bytes: usize,
    /// Token positions retained in the KV after compression.
    pub kept_tokens: usize,
}

/// A loaded inference engine that engram-core drives.
pub trait Backend {
    fn model_id(&self) -> &str;
    fn device(&self) -> Device;
    /// Number of captured activation layers (embedding + decoder layers).
    fn num_layers(&self) -> usize;

    fn tokenize(&self, text: &str) -> Result<Vec<u32>>;
    fn detokenize(&self, tokens: &[u32]) -> Result<String>;

    /// Run the full prompt forward and sample the first continuation token.
    fn prefill(&mut self, tokens: &[u32], sampler: &SamplerConfig) -> Result<StepResult>;

    /// Feed `input_token` (the previously sampled token) and sample the next one.
    fn step(&mut self, input_token: u32, sampler: &SamplerConfig) -> Result<StepResult>;

    /// Freeze the current runtime state (KV-cache + position + tokens + rng).
    /// Implemented in Slice 1.
    fn get_state(&self) -> Result<RuntimeState>;

    /// Restore a previously frozen state. Implemented in Slice 1.
    fn set_state(&mut self, state: &RuntimeState) -> Result<()>;
}
