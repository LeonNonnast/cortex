//! Latent-memory scratchpad (two-tier, with a genuine latent round-trip).
//!
//! Tier 1 — a resident index (`id`, `text`, `tags`, `embedding`): tiny, always
//! in RAM, answers "which memory?" via cosine top-k.
//! Tier 2 — the latent payload (the candle KV snapshot, `RuntimeState`): large,
//! persisted to disk in the persistent store and loaded LAZILY, only for the
//! memories a recall actually selects.
//!
//! `recall` returns text (the M4 baseline). `recall_latent` is the vision: it
//! restores a memory's stored KV via `set_state` and continues generation with
//! `step` — the model resumes from the stored latent state, not from re-fed text.
//! KV-gist compression (M6 Step C) is NOT wired — see the note on [`MemoryStore`].

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use engram_backend_candle::CandleBackend;
use engram_core::backend::{Device, RuntimeState, SamplerConfig};
use engram_core::Backend;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::tool::{tool_spec, Tool};
use engram_soma::ToolSpec;

// ─────────────────────────── Embedders ───────────────────────────

/// An embedding vector plus (optionally) the latent KV snapshot that produced it.
pub struct Embedding {
    pub vector: Vec<f32>,
    /// The candle KV snapshot — the real latent trace. `None` for embedders that
    /// don't run an instrumented model (e.g. [`HashEmbedder`]).
    pub state: Option<RuntimeState>,
    pub tokens: usize,
}

pub trait Embedder: Send + Sync {
    fn embed(&self, text: &str) -> Result<Embedding>;
    fn dim(&self) -> usize;

    /// Resume generation from a stored latent KV state (the vision path):
    /// restore the state and continue for up to `max_tokens` tokens, returning
    /// the continuation text. Returns `Ok(None)` for embedders without a real
    /// model (the default).
    fn resume_from_state(
        &self,
        _state: &RuntimeState,
        _max_tokens: usize,
    ) -> Result<Option<String>> {
        Ok(None)
    }

    /// Self-aware uncertainty about continuing from `text`, normalized to `[0,1]`
    /// (0 = fully confident, 1 = maximally uncertain). This is the signal behind
    /// the SeaKR-style [`crate::router::UncertaintyRouter`]: the model's own
    /// next-token predictive entropy over the vocabulary. Returns `Ok(None)` for
    /// embedders without a real model (the default) — only a model that exposes
    /// logits (candle) can produce it.
    fn uncertainty(&self, _text: &str) -> Result<Option<f32>> {
        Ok(None)
    }

    /// SeaKR-style *selection* signal: the model's uncertainty about `query`
    /// **after** restoring a stored latent `state` and reading the query from it.
    /// A lower value means this memory better reduces the model's uncertainty
    /// about the query — so it is the memory to prefer. Returns `Ok(None)` for
    /// embedders without a latent model (the default) or an empty query.
    fn uncertainty_given_state(&self, _state: &RuntimeState, _query: &str) -> Result<Option<f32>> {
        Ok(None)
    }
}

/// Deterministic, non-semantic embedder (FNV token hashing → bag of words).
/// For wiring/tests without loading a model; recall quality is weak by design,
/// and it produces no latent state (so `recall_latent` is unavailable).
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(1) }
    }
}

impl Embedder for HashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Embedding> {
        let mut v = vec![0f32; self.dim];
        let mut tokens = 0usize;
        for tok in text.split_whitespace() {
            tokens += 1;
            let mut h = 1469598103934665603u64; // FNV-1a offset basis
            for b in tok.to_lowercase().bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            v[(h % self.dim as u64) as usize] += 1.0;
        }
        l2_normalize(&mut v);
        Ok(Embedding {
            vector: v,
            state: None,
            tokens,
        })
    }
}

/// The vision-native embedder: runs the instrumented candle model, uses the
/// last decoder layer's final-token hidden state as the embedding, and keeps the
/// KV snapshot as the latent trace. The same backend is reused for `recall_latent`
/// (restore KV + continue generation).
pub struct CandleEmbedder {
    backend: Mutex<CandleBackend>,
    dim: usize,
}

impl CandleEmbedder {
    /// Load the model (downloads on first use via hf-hub). Runs on CPU by
    /// default so it doesn't contend with the reasoner's GPU.
    pub fn load(model_id: &str, device: Device) -> Result<Self> {
        let mut backend =
            CandleBackend::load(model_id, device).context("loading candle embedder backend")?;
        let probe = backend.tokenize("probe")?;
        let step = backend.prefill(&probe, &SamplerConfig::greedy())?;
        let dim = step.activations.hidden_size;
        Ok(Self {
            backend: Mutex::new(backend),
            dim,
        })
    }
}

impl Embedder for CandleEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Result<Embedding> {
        let mut b = self.backend.lock().expect("candle embedder mutex poisoned");
        let tokens = b.tokenize(text)?;
        // prefill clears the KV cache + resets position, so each embed is independent.
        let step = b.prefill(&tokens, &SamplerConfig::greedy())?;
        let mut vector = step
            .activations
            .per_layer
            .last()
            .cloned()
            .context("candle returned no activation layers")?;
        l2_normalize(&mut vector);
        let state = b.get_state().ok();
        Ok(Embedding {
            vector,
            state,
            tokens: tokens.len(),
        })
    }

    fn uncertainty(&self, text: &str) -> Result<Option<f32>> {
        let mut b = self.backend.lock().expect("candle embedder mutex poisoned");
        let tokens = b.tokenize(text)?;
        // prefill returns the raw, sampler-independent next-token logits for the
        // position after the prompt — the model's own "what comes next" belief.
        let step = b.prefill(&tokens, &SamplerConfig::greedy())?;
        Ok(Some(normalized_entropy(&step.logits)))
    }

    fn uncertainty_given_state(&self, state: &RuntimeState, query: &str) -> Result<Option<f32>> {
        let mut b = self.backend.lock().expect("candle embedder mutex poisoned");
        let tokens = b.tokenize(query)?;
        if tokens.is_empty() {
            return Ok(None);
        }
        // Restore the memory's KV, then teacher-force the query tokens on top of
        // it. The logits after the final query token are P(next | memory, query);
        // their entropy is how uncertain the model is about the query *given this
        // memory* — SeaKR's "which snippet reduces uncertainty the most".
        b.set_state(state)?;
        let sampler = SamplerConfig::greedy();
        let mut last_logits = None;
        for &t in &tokens {
            let step = b.step(t, &sampler)?;
            last_logits = Some(step.logits);
        }
        Ok(last_logits.map(|l| normalized_entropy(&l)))
    }

    fn resume_from_state(&self, state: &RuntimeState, max_tokens: usize) -> Result<Option<String>> {
        let mut b = self.backend.lock().expect("candle embedder mutex poisoned");
        // Import the stored KV directly (no re-forward of the prompt) — the round-trip.
        b.set_state(state)?;
        let sampler = SamplerConfig::greedy();
        // At store time, prefill sampled the first continuation token and appended
        // it to token_ids without forwarding it (position stayed at prompt length).
        // So token_ids.last() is that token: the input to the first step.
        let first = *state
            .token_ids
            .last()
            .context("stored state has no tokens to resume from")?;
        let mut generated = vec![first];
        let mut input = first;
        for _ in 0..max_tokens.max(1).saturating_sub(1) {
            let step = b.step(input, &sampler)?;
            input = step.token;
            generated.push(step.token);
        }
        Ok(Some(b.detokenize(&generated)?))
    }
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    // Vectors are L2-normalized, so the dot product is the cosine similarity.
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Shannon entropy of `softmax(logits)`, normalized by `ln(vocab)` so the result
/// lands in `[0,1]` regardless of vocabulary size — a peaked (confident)
/// distribution → ~0, a uniform one → ~1. Softmax is computed max-shifted for
/// numerical stability; accumulation is in f64.
fn normalized_entropy(logits: &[f32]) -> f32 {
    if logits.len() <= 1 {
        return 0.0;
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0f64;
    for &l in logits {
        sum_exp += ((l - max) as f64).exp();
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return 0.0;
    }
    let mut entropy = 0f64;
    for &l in logits {
        let p = ((l - max) as f64).exp() / sum_exp;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    let norm = (logits.len() as f64).ln();
    if norm <= 0.0 {
        return 0.0;
    }
    (entropy / norm).clamp(0.0, 1.0) as f32
}

// ─────────────────────────── Store ───────────────────────────

/// A scored recall result from [`MemoryStore::search`].
#[derive(Debug, Clone)]
pub struct Hit {
    pub memory_id: String,
    pub text: String,
    pub tags: Vec<String>,
    /// Cosine similarity to the query (vectors are L2-normalized, so in `[-1,1]`).
    pub score: f32,
}

/// A recall candidate with its SeaKR residual uncertainty attached
/// ([`MemoryStore::rank_by_uncertainty`]): `residual_uncertainty` is the model's
/// uncertainty about the query *after* injecting this memory's latent state —
/// lower means the memory helps more. `None` when no latent signal is available.
/// `combined_score` is the final ranking key: cosine similarity penalized by the
/// residual uncertainty (`cosine - lambda * residual`); higher ranks first.
#[derive(Debug, Clone)]
pub struct Ranked {
    pub hit: Hit,
    pub residual_uncertainty: Option<f32>,
    pub combined_score: f32,
}

/// Tier-1 index entry: always resident, small.
struct Entry {
    id: String,
    text: String,
    tags: Vec<String>,
    embedding: Vec<f32>,
    /// Tier-2 latent payload held in RAM (in-memory store only). In the
    /// persistent store this is `None` and the payload lives on disk (lazy).
    state: Option<RuntimeState>,
}

/// A two-tier latent-memory store. The embedding index is always resident; the
/// KV payload is either kept in RAM ([`MemoryStore::new`]) or persisted to disk
/// and loaded lazily ([`MemoryStore::new_persistent`]).
///
/// NOTE: KV-gist compression (M6 Step C) is deliberately NOT wired. The candle
/// `learn_kv_gist` API is a question-conditioned training loop (it needs a
/// `question` + `answer_tokens` and optimizes a gist to preserve *that* answer
/// via AdamW), returning KL metrics — not a reusable gist blob that plugs into
/// `set_state`. It does not compose into a general store/recall path, so recall
/// uses the full KV snapshot. See docs/impl-plan-soma-agent.md §7.
pub struct MemoryStore {
    embedder: Arc<dyn Embedder>,
    entries: Mutex<Vec<Entry>>,
    counter: AtomicUsize,
    /// When set, KV payloads are persisted here and loaded lazily.
    dir: Option<PathBuf>,
    /// Weight of the SeaKR residual-uncertainty penalty in the combined selection
    /// score (`cosine - select_lambda * residual`). Small by design — see
    /// [`DEFAULT_SELECT_LAMBDA`].
    select_lambda: f32,
}

/// Default weight of the uncertainty penalty in the combined selection score.
///
/// Cosine lives in `[-1, 1]` and the residual uncertainty in `[0, 1]`, so with
/// `lambda = 0.15` the penalty is bounded to `[0, 0.15]`: uncertainty can only
/// reorder candidates whose cosine scores are within ~0.15 of each other (a near
/// tie), and can never overturn a clear cosine lead. This keeps selection from
/// *degrading* cosine — the failure the SeaKR stress test exposed on 1.5B/CPU,
/// where the single-pass entropy signal was too weak to trust as a pure ranker —
/// while still letting a confident signal break ties. See
/// `docs/memory-injection-implementation.md` §7/§9.
pub const DEFAULT_SELECT_LAMBDA: f32 = 0.15;

impl MemoryStore {
    /// In-memory store: the KV payload stays in RAM.
    pub fn new(embedder: Arc<dyn Embedder>) -> Self {
        Self {
            embedder,
            entries: Mutex::new(Vec::new()),
            counter: AtomicUsize::new(0),
            dir: None,
            select_lambda: DEFAULT_SELECT_LAMBDA,
        }
    }

    /// Persistent store: only the small index is resident; each memory's KV
    /// payload is written to `dir/<id>.json` and loaded on demand.
    pub fn new_persistent(dir: PathBuf, embedder: Arc<dyn Embedder>) -> Self {
        Self {
            embedder,
            entries: Mutex::new(Vec::new()),
            counter: AtomicUsize::new(0),
            dir: Some(dir),
            select_lambda: DEFAULT_SELECT_LAMBDA,
        }
    }

    /// Override the uncertainty-penalty weight for SeaKR selection (see
    /// [`DEFAULT_SELECT_LAMBDA`]). `0.0` disables the penalty (pure cosine);
    /// larger values let the uncertainty signal reorder wider cosine gaps.
    /// Clamped to be non-negative.
    pub fn with_select_lambda(mut self, lambda: f32) -> Self {
        self.select_lambda = lambda.max(0.0);
        self
    }

    /// True if this store lazily persists KV payloads to disk.
    pub fn is_persistent(&self) -> bool {
        self.dir.is_some()
    }

    fn payload_path(&self, id: &str) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("{id}.json")))
    }

    pub fn store(&self, content: &str, tags: Vec<String>) -> Result<Value> {
        let emb = self.embedder.embed(content)?;
        let id = format!("m_{:03}", self.counter.fetch_add(1, Ordering::SeqCst) + 1);
        let has_latent = emb.state.is_some();

        // Route the KV payload: persistent → disk (lazy), else keep in RAM.
        let mut persisted = false;
        let ram_state = match (&self.dir, emb.state) {
            (Some(dir), Some(state)) => {
                std::fs::create_dir_all(dir).context("creating memory dir")?;
                let path = dir.join(format!("{id}.json"));
                std::fs::write(&path, serde_json::to_vec(&state)?)
                    .with_context(|| format!("persisting KV payload to {path:?}"))?;
                persisted = true;
                None
            }
            (_, other) => other,
        };

        self.entries.lock().unwrap().push(Entry {
            id: id.clone(),
            text: content.to_string(),
            tags,
            embedding: emb.vector,
            state: ram_state,
        });
        Ok(json!({
            "memory_id": id,
            "tokens_in": emb.tokens,
            "latent_snapshot": has_latent,
            "persisted": persisted,
        }))
    }

    /// Cosine top-k over the resident embedding index. The typed core of recall;
    /// [`recall`](Self::recall) wraps it for the tool surface, and the routers in
    /// [`crate::router`] use it directly for priming. Never touches tier-2 KV.
    pub fn search(&self, query: &str, top_k: usize) -> Result<Vec<Hit>> {
        let q = self.embedder.embed(query)?.vector;
        let entries = self.entries.lock().unwrap();
        let mut scored: Vec<Hit> = entries
            .iter()
            .map(|e| Hit {
                memory_id: e.id.clone(),
                text: e.text.clone(),
                tags: e.tags.clone(),
                score: cosine(&q, &e.embedding),
            })
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(top_k.max(1));
        Ok(scored)
    }

    /// Format hits (keeping only those with `score >= min_score`) into a compact
    /// text block for priming the reasoner, or `None` if nothing qualifies. Pass
    /// `f32::NEG_INFINITY` to keep all hits.
    pub fn format_hits(&self, hits: &[Hit], min_score: f32) -> Option<String> {
        let mut block = String::new();
        for h in hits.iter().filter(|h| h.score >= min_score) {
            block.push_str(&format!("- [{}] {}\n", h.memory_id, h.text));
        }
        if block.is_empty() {
            None
        } else {
            Some(block)
        }
    }

    /// The model's self-aware uncertainty about continuing from `text`
    /// (normalized predictive entropy in `[0,1]`), or `None` if this store's
    /// embedder has no latent model. Powers the SeaKR-style trigger.
    pub fn uncertainty(&self, text: &str) -> Result<Option<f32>> {
        self.embedder.uncertainty(text)
    }

    /// SeaKR-style ranking with the numbers exposed: the cosine top-`prefilter`
    /// candidates, each scored by a **combined** key `cosine - lambda * residual`
    /// (see [`DEFAULT_SELECT_LAMBDA`]), sorted descending (higher = better). The
    /// residual is how much a memory's latent state reduces the model's
    /// uncertainty about `query` (lower = better); candidates with no latent state
    /// / no signal (e.g. a non-candle store) contribute a `0` penalty, so their
    /// combined score is pure cosine — graceful degradation to
    /// [`search`](Self::search). Because the penalty is bounded to `[0, lambda]`,
    /// uncertainty only reorders near-cosine-ties and never overturns a clear
    /// cosine lead. Useful for inspection;
    /// [`select_by_uncertainty`](Self::select_by_uncertainty) wraps it for routing.
    pub fn rank_by_uncertainty(&self, query: &str, prefilter: usize) -> Result<Vec<Ranked>> {
        let candidates = self.search(query, prefilter.max(1))?;
        let mut scored: Vec<Ranked> = Vec::with_capacity(candidates.len());
        for hit in candidates {
            let residual_uncertainty = match self.load_state(&hit.memory_id)? {
                Some(state) => self.embedder.uncertainty_given_state(&state, query)?,
                None => None,
            };
            // No signal → 0 penalty → combined score is pure cosine.
            let combined_score =
                hit.score - self.select_lambda * residual_uncertainty.unwrap_or(0.0);
            scored.push(Ranked {
                hit,
                residual_uncertainty,
                combined_score,
            });
        }
        // Descending by combined score. `search` already returns cosine-descending
        // order and `sort_by` is stable, so equal combined scores (and the whole
        // no-signal case) preserve that cosine order.
        scored.sort_by(|a, b| {
            b.combined_score
                .partial_cmp(&a.combined_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(scored)
    }

    /// SeaKR-style *selection*: the cosine top-`prefilter` candidates re-ranked by
    /// uncertainty-reduction (see [`rank_by_uncertainty`](Self::rank_by_uncertainty)),
    /// keeping the best `top_k`.
    pub fn select_by_uncertainty(
        &self,
        query: &str,
        prefilter: usize,
        top_k: usize,
    ) -> Result<Vec<Hit>> {
        let ranked = self.rank_by_uncertainty(query, prefilter.max(top_k))?;
        Ok(ranked
            .into_iter()
            .take(top_k.max(1))
            .map(|r| r.hit)
            .collect())
    }

    /// Text recall: search the resident embedding index, return the top-k texts.
    /// Never touches the tier-2 KV payload.
    pub fn recall(&self, query: &str, top_k: usize) -> Result<Value> {
        let hits = self.search(query, top_k)?;
        let hits: Vec<Value> = hits
            .into_iter()
            .map(|h| json!({ "memory_id": h.memory_id, "text": h.text, "tags": h.tags, "score": h.score }))
            .collect();
        Ok(json!({ "hits": hits }))
    }

    /// Load a memory's tier-2 KV payload — from RAM (in-memory store) or lazily
    /// from disk (persistent store). Returns `None` if there is no latent payload.
    pub fn load_state(&self, id: &str) -> Result<Option<RuntimeState>> {
        if let Some(state) = self
            .entries
            .lock()
            .unwrap()
            .iter()
            .find(|e| e.id == id)
            .and_then(|e| e.state.clone())
        {
            return Ok(Some(state));
        }
        if let Some(path) = self.payload_path(id) {
            if path.exists() {
                let bytes =
                    std::fs::read(&path).with_context(|| format!("reading KV payload {path:?}"))?;
                let state: RuntimeState = serde_json::from_slice(&bytes)
                    .with_context(|| format!("decoding KV payload {path:?}"))?;
                return Ok(Some(state));
            }
        }
        Ok(None)
    }

    /// Latent recall (the vision): restore a memory's stored KV and continue
    /// generation from that latent state. Loads the payload lazily.
    pub fn recall_latent(&self, memory_id: &str, max_tokens: usize) -> Result<Value> {
        let state = self
            .load_state(memory_id)?
            .ok_or_else(|| anyhow!("no latent state stored for memory '{memory_id}'"))?;
        match self.embedder.resume_from_state(&state, max_tokens)? {
            Some(continuation) => Ok(json!({
                "memory_id": memory_id,
                "resumed_from": "kv_snapshot",
                "continuation": continuation,
            })),
            None => Err(anyhow!(
                "this store's embedder has no latent model (use the candle embedder)"
            )),
        }
    }

    pub fn forget(&self, id: &str) -> Result<Value> {
        let mut entries = self.entries.lock().unwrap();
        let before = entries.len();
        entries.retain(|e| e.id != id);
        let removed = before != entries.len();
        drop(entries);
        if let Some(path) = self.payload_path(id) {
            let _ = std::fs::remove_file(path); // best-effort
        }
        Ok(json!({ "memory_id": id, "forgotten": removed }))
    }
}

// ─────────────────────────── Tools ───────────────────────────

fn default_top_k() -> usize {
    3
}
fn default_max_tokens() -> usize {
    32
}

#[derive(Deserialize, JsonSchema)]
struct StoreArgs {
    /// The information to remember for later turns or sessions.
    content: String,
    /// Optional tags to categorize the memory.
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Deserialize, JsonSchema)]
struct RecallArgs {
    /// A question or cue describing what to recall.
    query: String,
    /// How many memories to return (default 3).
    #[serde(default = "default_top_k")]
    top_k: usize,
}

#[derive(Deserialize, JsonSchema)]
struct ForgetArgs {
    /// The id of the memory to delete (as returned by memory_store).
    memory_id: String,
}

#[derive(Deserialize, JsonSchema)]
struct RecallLatentArgs {
    /// The id of the memory whose latent state to resume from.
    memory_id: String,
    /// How many tokens to continue generating (default 32).
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

struct StoreTool {
    store: Arc<MemoryStore>,
}
struct RecallTool {
    store: Arc<MemoryStore>,
}
struct ForgetTool {
    store: Arc<MemoryStore>,
}
struct RecallLatentTool {
    store: Arc<MemoryStore>,
}

#[async_trait]
impl Tool for StoreTool {
    fn spec(&self) -> ToolSpec {
        tool_spec::<StoreArgs>(
            "memory_store",
            "Save a piece of information to long-term memory so it can be recalled in later turns or sessions.",
        )
    }
    async fn call(&self, args: Value) -> Result<Value> {
        let a: StoreArgs = serde_json::from_value(args).context("invalid memory_store args")?;
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || store.store(&a.content, a.tags)).await?
    }
}

#[async_trait]
impl Tool for RecallTool {
    fn spec(&self) -> ToolSpec {
        tool_spec::<RecallArgs>(
            "memory_recall",
            "Search long-term memory for information relevant to a query and return the best matches as text.",
        )
    }
    async fn call(&self, args: Value) -> Result<Value> {
        let a: RecallArgs = serde_json::from_value(args).context("invalid memory_recall args")?;
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || store.recall(&a.query, a.top_k)).await?
    }
}

#[async_trait]
impl Tool for ForgetTool {
    fn spec(&self) -> ToolSpec {
        tool_spec::<ForgetArgs>("memory_forget", "Delete a memory by its id.")
    }
    async fn call(&self, args: Value) -> Result<Value> {
        let a: ForgetArgs = serde_json::from_value(args).context("invalid memory_forget args")?;
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || store.forget(&a.memory_id)).await?
    }
}

#[async_trait]
impl Tool for RecallLatentTool {
    fn spec(&self) -> ToolSpec {
        tool_spec::<RecallLatentArgs>(
            "memory_recall_latent",
            "Resume the model from a memory's stored latent KV state (not text) and return the continuation. Requires the candle latent memory.",
        )
    }
    async fn call(&self, args: Value) -> Result<Value> {
        let a: RecallLatentArgs =
            serde_json::from_value(args).context("invalid memory_recall_latent args")?;
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || store.recall_latent(&a.memory_id, a.max_tokens)).await?
    }
}

/// The memory tools sharing one [`MemoryStore`], ready to register in a
/// [`crate::ToolRegistry`]. Includes `memory_recall_latent` (the latent
/// round-trip); it errors at call time if the store lacks a latent model.
pub fn memory_tools(store: Arc<MemoryStore>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(StoreTool {
            store: store.clone(),
        }),
        Arc::new(RecallTool {
            store: store.clone(),
        }),
        Arc::new(RecallLatentTool {
            store: store.clone(),
        }),
        Arc::new(ForgetTool { store }),
    ]
}

/// Convenience constructor for the default in-memory CPU candle store.
pub fn candle_memory(model_id: &str) -> Result<Arc<MemoryStore>> {
    let embedder = CandleEmbedder::load(model_id, Device::Cpu)?;
    Ok(Arc::new(MemoryStore::new(Arc::new(embedder))))
}

/// Convenience constructor for a persistent CPU candle store (KV payloads on disk).
pub fn candle_memory_persistent(model_id: &str, dir: PathBuf) -> Result<Arc<MemoryStore>> {
    let embedder = CandleEmbedder::load(model_id, Device::Cpu)?;
    Ok(Arc::new(MemoryStore::new_persistent(
        dir,
        Arc::new(embedder),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_entropy_bounds() {
        // A peaked distribution → ~0; a uniform one → ~1.
        let peaked = [10.0f32, 0.0, 0.0, 0.0];
        let uniform = [1.0f32, 1.0, 1.0, 1.0];
        let ep = normalized_entropy(&peaked);
        let eu = normalized_entropy(&uniform);
        assert!(ep < 0.05, "peaked entropy should be near 0, got {ep}");
        assert!(eu > 0.99, "uniform entropy should be near 1, got {eu}");
        assert!(ep < eu);
    }

    #[test]
    fn normalized_entropy_degenerate_inputs() {
        assert_eq!(normalized_entropy(&[]), 0.0);
        assert_eq!(normalized_entropy(&[1.0]), 0.0);
    }

    #[test]
    fn hash_embedder_has_no_uncertainty_signal() {
        let e = HashEmbedder::new(64);
        assert_eq!(e.uncertainty("anything").unwrap(), None);
    }

    #[test]
    fn select_by_uncertainty_falls_back_to_cosine_without_states() {
        // HashEmbedder entries carry no latent state, so re-ranking has no signal
        // and must preserve cosine order (graceful degradation to `search`).
        let store = MemoryStore::new(Arc::new(HashEmbedder::new(256)));
        store.store("alpha beta gamma", vec![]).unwrap();
        store.store("delta epsilon", vec![]).unwrap();
        let by_cosine = store.search("alpha beta gamma", 2).unwrap();
        let selected = store
            .select_by_uncertainty("alpha beta gamma", 4, 2)
            .unwrap();
        let ids_c: Vec<_> = by_cosine.iter().map(|h| &h.memory_id).collect();
        let ids_s: Vec<_> = selected.iter().map(|h| &h.memory_id).collect();
        assert_eq!(ids_c, ids_s);
    }

    #[test]
    fn search_ranks_by_cosine_and_format_filters() {
        let store = MemoryStore::new(Arc::new(HashEmbedder::new(256)));
        store.store("alpha beta gamma", vec![]).unwrap();
        store.store("delta epsilon", vec![]).unwrap();
        let hits = store.search("alpha beta gamma", 2).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits[0].score >= hits[1].score);
        assert!(hits[0].text.contains("alpha"));
        // A threshold above the weaker hit keeps only the strong one.
        let block = store.format_hits(&hits, 0.9).unwrap();
        assert!(block.contains("alpha"));
        assert!(!block.contains("delta"));
    }

    /// A latent-bearing embedder with fully deterministic cosine + residual.
    /// A memory is stored as `"m|<cos>|<unc>"`; the query is any other string and
    /// embeds to the unit vector `[1,0]`, so `cosine(query, memory) == <cos>` and
    /// `uncertainty_given_state` reports `<unc>` (round-tripped through the state's
    /// first token). Lets us test the combined-score ranking without a real model.
    struct MockEmbedder;

    impl Embedder for MockEmbedder {
        fn dim(&self) -> usize {
            2
        }

        fn embed(&self, text: &str) -> Result<Embedding> {
            if let Some(rest) = text.strip_prefix("m|") {
                let parts: Vec<&str> = rest.split('|').collect();
                let cos: f32 = parts[0].parse().unwrap();
                let unc: f32 = parts[1].parse().unwrap();
                let state = RuntimeState {
                    schema_version: 0,
                    token_ids: vec![(unc * 1000.0).round() as u32],
                    position: 0,
                    rng_seed: 0,
                    rng_draws: 0,
                    kv_blob: vec![],
                };
                Ok(Embedding {
                    vector: vec![cos, 0.0],
                    state: Some(state),
                    tokens: 1,
                })
            } else {
                Ok(Embedding {
                    vector: vec![1.0, 0.0],
                    state: None,
                    tokens: 1,
                })
            }
        }

        fn uncertainty_given_state(
            &self,
            state: &RuntimeState,
            _query: &str,
        ) -> Result<Option<f32>> {
            Ok(state.token_ids.first().map(|c| *c as f32 / 1000.0))
        }
    }

    #[test]
    fn combined_score_does_not_overturn_a_clear_cosine_lead() {
        // m_001: cosine .90, uncertainty .90 → combined .90 - .15*.90 = .765
        // m_002: cosine .50, uncertainty .00 → combined .50
        let store = MemoryStore::new(Arc::new(MockEmbedder));
        store.store("m|0.90|0.90", vec![]).unwrap();
        store.store("m|0.50|0.00", vec![]).unwrap();
        let ranked = store.rank_by_uncertainty("q", 2).unwrap();
        assert_eq!(
            ranked[0].hit.memory_id, "m_001",
            "a clear cosine lead must survive a small uncertainty penalty"
        );
    }

    #[test]
    fn combined_score_breaks_a_near_tie_by_uncertainty() {
        // m_001: cosine .80, uncertainty .90 → combined .80 - .15*.90 = .665
        // m_002: cosine .78, uncertainty .00 → combined .78
        // Cosine alone ranks m_001 first; the uncertainty penalty flips it.
        let store = MemoryStore::new(Arc::new(MockEmbedder));
        store.store("m|0.80|0.90", vec![]).unwrap();
        store.store("m|0.78|0.00", vec![]).unwrap();
        let ranked = store.rank_by_uncertainty("q", 2).unwrap();
        assert_eq!(
            ranked[0].hit.memory_id, "m_002",
            "a near cosine tie should be broken by lower uncertainty"
        );
        assert!(
            ranked[0].hit.score < ranked[1].hit.score,
            "the winner has the lower cosine but the lower uncertainty"
        );
    }

    #[test]
    fn select_lambda_zero_is_pure_cosine() {
        // Same near-tie, but with the penalty disabled → highest cosine wins.
        let store = MemoryStore::new(Arc::new(MockEmbedder)).with_select_lambda(0.0);
        store.store("m|0.80|0.90", vec![]).unwrap();
        store.store("m|0.78|0.00", vec![]).unwrap();
        let ranked = store.rank_by_uncertainty("q", 2).unwrap();
        assert_eq!(
            ranked[0].hit.memory_id, "m_001",
            "lambda = 0 → pure cosine, highest cosine wins"
        );
    }
}
