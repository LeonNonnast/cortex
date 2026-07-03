//! The engram capability surface, exposed as transport-agnostic tools.
//!
//! Mirrors the CLI's orchestration (`engram-cli`) but against a SINGLE, in-memory
//! backend that is loaded once and reused across calls — the whole point of the
//! long-running Flight Decks (Roadmap 5.1): compute amortization. Every tool
//! begins with either `prefill` (which clears the KV cache + resets position) or
//! `set_state` (which fully restores it), so the reused backend never leaks state
//! between calls.
//!
//! It speaks ONLY through `engram-core` (`SnapshotStore`, `RuntimeState`,
//! `SamplerConfig`, `Compression`, `inspector`) plus the `CandleBackend` — no
//! model internals — proving the Tap boundary a second time.

use engram_backend_candle::CandleBackend;
use engram_core::backend::{Compression, Device, SamplerConfig};
use engram_core::inspector;
use engram_core::state::SnapshotStore;
use engram_core::Backend;
use serde_json::{json, Value};

/// One tool as advertised to a client (`tools/list` in MCP, `GET /tools` in web).
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    /// JSON Schema for the tool's arguments (a JSON object).
    pub input_schema: Value,
}

/// A tool call yields agent/human-readable text (JSON, here) or fails with a
/// message a frontend surfaces as an in-band error.
pub type ToolResult = Result<String, String>;

/// The transport-agnostic capability surface. A Flight Deck is a transport that
/// wraps a `Tools`; kept free of any protocol detail so it is trivially testable.
pub trait Tools {
    fn list(&self) -> Vec<ToolSpec>;
    fn call(&mut self, name: &str, args: &Value) -> ToolResult;
}

pub struct Engine {
    model_id: String,
    device: Device,
    dir: String,
    /// Loaded lazily on the first tool that needs inference (`tree` does not).
    backend: Option<CandleBackend>,
}

impl Engine {
    pub fn new(model_id: String, device: Device, dir: String) -> Self {
        Engine { model_id, device, dir, backend: None }
    }

    /// Load the model once (logging to stderr so stdout stays protocol-clean),
    /// then hand back the shared backend.
    fn backend(&mut self) -> Result<&mut CandleBackend, String> {
        if self.backend.is_none() {
            eprintln!("[engram-deck] loading model {} on {} …", self.model_id, self.device);
            let b = CandleBackend::load(&self.model_id, self.device).map_err(|e| e.to_string())?;
            eprintln!("[engram-deck] model ready ({} layers)", b.num_layers());
            self.backend = Some(b);
        }
        Ok(self.backend.as_mut().unwrap())
    }
}

// ---- argument extraction helpers (type errors surface as in-band tool errors) ----

fn req_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing required string argument '{key}'"))
}

fn opt_str(args: &Value, key: &str, default: &str) -> String {
    args.get(key).and_then(Value::as_str).unwrap_or(default).to_string()
}

fn opt_usize(args: &Value, key: &str, default: usize) -> Result<usize, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
    }
}

fn opt_u64(args: &Value, key: &str, default: u64) -> Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| format!("argument '{key}' must be a non-negative integer")),
    }
}

fn opt_f64(args: &Value, key: &str, default: f64) -> Result<f64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| format!("argument '{key}' must be a number")),
    }
}

fn opt_f64_opt(args: &Value, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| format!("argument '{key}' must be a number")),
    }
}

/// Parse a compression pipeline spec (subset of the CLI's `--compress`). Returns
/// an empty pipeline for "none". Text/TextSmart are rejected: they don't restore
/// a KV state (they re-prefill truncated text) so they can't go through the
/// snapshot round-trip this tool exposes.
fn parse_compression(spec: &str) -> Result<Vec<Compression>, String> {
    let spec = spec.trim();
    if spec.is_empty() || spec == "none" {
        return Ok(vec![]);
    }
    let mut pipeline = Vec::new();
    for stage in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = stage.split(':').collect();
        let comp = match parts.as_slice() {
            ["int8"] => Compression::Quant { bits: 8, per_vector: false },
            ["int8ch"] => Compression::Quant { bits: 8, per_vector: true },
            ["int4"] => Compression::Quant { bits: 4, per_vector: false },
            ["int4ch"] => Compression::Quant { bits: 4, per_vector: true },
            ["evict", keep, sink] => Compression::Evict {
                keep: keep.parse().map_err(|_| "evict:KEEP:SINK — KEEP must be an integer")?,
                sink: sink.parse().map_err(|_| "evict:KEEP:SINK — SINK must be an integer")?,
                importance: false,
            },
            ["evict-imp", keep, sink] => Compression::Evict {
                keep: keep.parse().map_err(|_| "evict-imp:KEEP:SINK — KEEP must be an integer")?,
                sink: sink.parse().map_err(|_| "evict-imp:KEEP:SINK — SINK must be an integer")?,
                importance: true,
            },
            ["noise", pct] => Compression::Noise {
                pct: pct.parse().map_err(|_| "noise:PCT — PCT must be an integer")?,
            },
            ["text"] | ["text-smart"] => {
                return Err(format!(
                    "compression '{stage}' has no KV round-trip; use the CLI text baseline instead"
                ))
            }
            _ => return Err(format!("unknown compression stage '{stage}'")),
        };
        pipeline.push(comp);
    }
    Ok(pipeline)
}

impl Engine {
    // ---- run: generate N tokens, report text + per-layer L2 norms ----
    fn run(&mut self, args: &Value) -> ToolResult {
        let prompt = req_str(args, "prompt")?;
        let tokens = opt_usize(args, "tokens", 16)?;
        let temperature = opt_f64(args, "temperature", 0.0)?;
        let top_p = opt_f64_opt(args, "top_p")?;
        let seed = opt_u64(args, "seed", 42)?;
        if tokens < 1 {
            return Err("tokens must be >= 1".into());
        }
        let sampler = SamplerConfig { temperature, top_p, seed };
        let b = self.backend()?;
        let pt = b.tokenize(&prompt).map_err(|e| e.to_string())?;
        // Roll out inline so we keep the final step's activations (the L2-norm
        // signal), which the shared `generate` helper discards.
        let mut sr = b.prefill(&pt, &sampler).map_err(|e| e.to_string())?;
        let mut gen = vec![sr.token];
        for _ in 1..tokens {
            sr = b.step(sr.token, &sampler).map_err(|e| e.to_string())?;
            gen.push(sr.token);
        }
        let norms = inspector::l2_norm_per_layer(&sr.activations);
        let text = b.detokenize(&gen).map_err(|e| e.to_string())?;
        Ok(json!({
            "prompt": prompt,
            "generated_text": text,
            "generated_tokens": gen,
            "full_text": format!("{prompt}{text}"),
            "final_l2_norm_per_layer": norms,
        })
        .to_string())
    }

    // ---- snapshot: generate then freeze state to disk ----
    fn snapshot(&mut self, args: &Value) -> ToolResult {
        let id = req_str(args, "id")?;
        let prompt = opt_str(args, "prompt", "The capital of France is");
        let tokens = opt_usize(args, "tokens", 5)?;
        let seed = opt_u64(args, "seed", 42)?;
        let dir = opt_str(args, "dir", &self.dir);
        let sampler = SamplerConfig { temperature: 0.0, top_p: None, seed };
        let b = self.backend()?;
        let pt = b.tokenize(&prompt).map_err(|e| e.to_string())?;
        let gen = generate(b, &pt, tokens, &sampler).map_err(|e| e.to_string())?;
        let state = b.get_state().map_err(|e| e.to_string())?;
        let text = b.detokenize(&gen).map_err(|e| e.to_string())?;
        let mut store = SnapshotStore::open(&dir).map_err(|e| e.to_string())?;
        let node = store
            .write_state(&id, None, &state, Some(prompt.clone()))
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "id": node.id,
            "position": node.position,
            "kv_file": node.kv_file,
            "text_so_far": format!("{prompt}{text}"),
        })
        .to_string())
    }

    // ---- branch: restore a snapshot, diverge, freeze the child ----
    fn branch(&mut self, args: &Value) -> ToolResult {
        let parent_id = req_str(args, "parent_id")?;
        let branch_id = req_str(args, "branch_id")?;
        let tokens = opt_usize(args, "tokens", 8)?;
        let temperature = opt_f64(args, "temperature", 0.0)?;
        let top_p = opt_f64_opt(args, "top_p")?;
        let seed = opt_u64(args, "seed", 42)?;
        let dir = opt_str(args, "dir", &self.dir);
        let sampler = SamplerConfig { temperature, top_p, seed };
        let b = self.backend()?;
        let mut store = SnapshotStore::open(&dir).map_err(|e| e.to_string())?;
        let parent = store.read_state(&parent_id).map_err(|e| e.to_string())?;
        b.set_state(&parent).map_err(|e| e.to_string())?;
        let feed = *b.token_ids().last().ok_or("parent snapshot has no tokens")?;
        let cont = continue_from(b, feed, tokens, &sampler).map_err(|e| e.to_string())?;
        let child = b.get_state().map_err(|e| e.to_string())?;
        let text = b.detokenize(&cont).map_err(|e| e.to_string())?;
        let node = store
            .write_state(&branch_id, Some(parent_id.clone()), &child, None)
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "branch_id": node.id,
            "parent_id": parent_id,
            "position": node.position,
            "continuation": text,
        })
        .to_string())
    }

    // ---- resume: restore a snapshot and continue greedily ----
    fn resume(&mut self, args: &Value) -> ToolResult {
        let id = req_str(args, "id")?;
        let tokens = opt_usize(args, "tokens", 8)?;
        let seed = opt_u64(args, "seed", 42)?;
        let dir = opt_str(args, "dir", &self.dir);
        let sampler = SamplerConfig { temperature: 0.0, top_p: None, seed };
        let b = self.backend()?;
        let store = SnapshotStore::open(&dir).map_err(|e| e.to_string())?;
        let state = store.read_state(&id).map_err(|e| e.to_string())?;
        let position = state.position;
        b.set_state(&state).map_err(|e| e.to_string())?;
        let feed = *b.token_ids().last().ok_or("snapshot has no tokens")?;
        let cont = continue_from(b, feed, tokens, &sampler).map_err(|e| e.to_string())?;
        let text = b.detokenize(&cont).map_err(|e| e.to_string())?;
        Ok(json!({
            "id": id,
            "resumed_at_position": position,
            "continuation": text,
        })
        .to_string())
    }

    // ---- tree: list the on-disk snapshot forest (no model needed) ----
    fn tree(&mut self, args: &Value) -> ToolResult {
        let dir = opt_str(args, "dir", &self.dir);
        let store = SnapshotStore::open(&dir).map_err(|e| e.to_string())?;
        let nodes: Vec<Value> = store
            .tree
            .nodes
            .iter()
            .map(|n| {
                json!({
                    "id": n.id,
                    "parent_id": n.parent_id,
                    "position": n.position,
                    "tokens": n.token_ids.len(),
                    "label": n.label,
                })
            })
            .collect();
        Ok(json!({ "dir": dir, "count": nodes.len(), "nodes": nodes }).to_string())
    }

    // ---- diff: per-layer cosine between two snapshots' next-step activations ----
    fn diff(&mut self, args: &Value) -> ToolResult {
        let a = req_str(args, "a")?;
        let b_id = req_str(args, "b")?;
        let dir = opt_str(args, "dir", &self.dir);
        let greedy = SamplerConfig { temperature: 0.0, top_p: None, seed: 0 };
        let bk = self.backend()?;
        let store = SnapshotStore::open(&dir).map_err(|e| e.to_string())?;

        let st_a = store.read_state(&a).map_err(|e| e.to_string())?;
        bk.set_state(&st_a).map_err(|e| e.to_string())?;
        let feed_a = *bk.token_ids().last().ok_or("snapshot 'a' has no tokens")?;
        let act_a = bk.step(feed_a, &greedy).map_err(|e| e.to_string())?.activations;

        let st_b = store.read_state(&b_id).map_err(|e| e.to_string())?;
        bk.set_state(&st_b).map_err(|e| e.to_string())?;
        let feed_b = *bk.token_ids().last().ok_or("snapshot 'b' has no tokens")?;
        let act_b = bk.step(feed_b, &greedy).map_err(|e| e.to_string())?.activations;

        let cos = inspector::cosine_diff(&act_a, &act_b).map_err(|e| e.to_string())?;
        let mean = if cos.is_empty() { 0.0 } else { cos.iter().sum::<f32>() / cos.len() as f32 };
        Ok(json!({
            "a": a, "b": b_id,
            "num_layers": cos.len(),
            "mean_cosine": mean,
            "cosine_per_layer": cos,
        })
        .to_string())
    }

    // ---- probe: fidelity of a (optionally compressed) KV snapshot vs full-KV ----
    fn probe(&mut self, args: &Value) -> ToolResult {
        let doc = req_str(args, "doc")?;
        let question = opt_str(
            args,
            "question",
            "Question: Who is the tower named after? Answer:",
        );
        let answer_tokens = opt_usize(args, "answer_tokens", 16)?;
        let id = opt_str(args, "id", "probe-doc");
        let dir = opt_str(args, "dir", &self.dir);
        let compress = opt_str(args, "compress", "none");
        if answer_tokens < 1 {
            return Err("answer_tokens must be >= 1".into());
        }
        let pipeline = parse_compression(&compress)?;
        let b = self.backend()?;
        let doc_tok = b.tokenize(&doc).map_err(|e| e.to_string())?;
        let q_tok = b.tokenize(&question).map_err(|e| e.to_string())?;

        // Baseline (full-KV teacher): condition on doc+question, roll out greedily.
        let (answer, dists_a) =
            baseline_answer(b, &doc_tok, &q_tok, answer_tokens).map_err(|e| e.to_string())?;

        // Restored (student): prefill doc → snapshot (optionally degraded) → reload
        // → replay question → teacher-force the baseline answer, capturing dists.
        let (dists_b, full_bytes, effective_bytes) =
            restored_answer_dists(b, &doc_tok, &q_tok, &answer, &id, &dir, &pipeline)
                .map_err(|e| e.to_string())?;

        // Per-position KL(teacher || student) + top-1 agreement.
        let mut kls = Vec::with_capacity(answer_tokens);
        let mut top1 = 0usize;
        for (pa, pb) in dists_a.iter().zip(&dists_b) {
            let kl = inspector::kl_divergence(pa, pb).map_err(|e| e.to_string())?;
            kls.push(kl);
            if inspector::argmax(pa) == inspector::argmax(pb) {
                top1 += 1;
            }
        }
        let n = kls.len().max(1);
        let mean_kl = kls.iter().sum::<f32>() / n as f32;
        let max_kl = kls.iter().cloned().fold(0.0f32, f32::max);
        let answer_text = b.detokenize(&answer).map_err(|e| e.to_string())?;
        Ok(json!({
            "compress": compress,
            "baseline_answer": answer_text,
            "answer_positions": kls.len(),
            "mean_kl_nats": mean_kl,
            "max_kl_nats": max_kl,
            "top1_match": top1,
            "top1_total": kls.len(),
            "full_bytes": full_bytes,
            "effective_bytes": effective_bytes,
            "compression_ratio": if effective_bytes > 0 { full_bytes as f64 / effective_bytes as f64 } else { 0.0 },
            "kl_per_position": kls,
        })
        .to_string())
    }
}

impl Tools for Engine {
    fn list(&self) -> Vec<ToolSpec> {
        let str_prop = |desc: &str| json!({ "type": "string", "description": desc });
        let int_prop = |desc: &str| json!({ "type": "integer", "minimum": 0, "description": desc });
        let num_prop = |desc: &str| json!({ "type": "number", "description": desc });
        vec![
            ToolSpec {
                name: "run",
                description: "Generate N tokens from a prompt (deterministic at temperature 0). Returns the generated text and token ids.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "prompt": str_prop("Prompt text to continue."),
                        "tokens": int_prop("Number of tokens to generate (default 16)."),
                        "temperature": num_prop("Sampling temperature; 0 = greedy (default 0)."),
                        "top_p": num_prop("Optional nucleus sampling top-p."),
                        "seed": int_prop("RNG seed, used only when temperature > 0 (default 42)."),
                    },
                    "required": ["prompt"],
                }),
            },
            ToolSpec {
                name: "snapshot",
                description: "Generate from a prompt then freeze the full latent runtime state (KV cache + position + RNG) to disk under an id.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "id": str_prop("Identifier to store the snapshot under."),
                        "prompt": str_prop("Prompt to generate from before freezing."),
                        "tokens": int_prop("Tokens to generate before the snapshot (default 5)."),
                        "seed": int_prop("RNG seed (default 42)."),
                        "dir": str_prop("Snapshot directory (default data/snapshots)."),
                    },
                    "required": ["id"],
                }),
            },
            ToolSpec {
                name: "branch",
                description: "Restore a snapshot and generate a divergent continuation, freezing the result as a child snapshot — one frozen state, many futures.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "parent_id": str_prop("Snapshot id to branch from."),
                        "branch_id": str_prop("Id to store the new child snapshot under."),
                        "tokens": int_prop("Tokens to generate for the branch (default 8)."),
                        "temperature": num_prop("Sampling temperature (default 0)."),
                        "top_p": num_prop("Optional nucleus sampling top-p."),
                        "seed": int_prop("RNG seed (default 42)."),
                        "dir": str_prop("Snapshot directory (default data/snapshots)."),
                    },
                    "required": ["parent_id", "branch_id"],
                }),
            },
            ToolSpec {
                name: "resume",
                description: "Restore a snapshot and continue generating greedily from the frozen state — communication with the model's future self.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "id": str_prop("Snapshot id to resume."),
                        "tokens": int_prop("Tokens to generate (default 8)."),
                        "seed": int_prop("RNG seed (default 42)."),
                        "dir": str_prop("Snapshot directory (default data/snapshots)."),
                    },
                    "required": ["id"],
                }),
            },
            ToolSpec {
                name: "tree",
                description: "List the on-disk snapshot forest (ids, parents, positions). Does not load the model.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "dir": str_prop("Snapshot directory (default data/snapshots)."),
                    },
                }),
            },
            ToolSpec {
                name: "diff",
                description: "Per-layer cosine similarity between the next-step hidden states of two snapshots — how far apart two latent states are, layer by layer.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "a": str_prop("First snapshot id."),
                        "b": str_prop("Second snapshot id."),
                        "dir": str_prop("Snapshot directory (default data/snapshots)."),
                    },
                    "required": ["a", "b"],
                }),
            },
            ToolSpec {
                name: "probe",
                description: "Measure how faithfully a (optionally compressed) KV snapshot of a document reproduces the full-KV answer: per-position KL and top-1 agreement vs the uncompressed run.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "doc": str_prop("Document text to store as KV state."),
                        "question": str_prop("Question appended after the doc."),
                        "answer_tokens": int_prop("Answer length to compare (default 16)."),
                        "id": str_prop("Snapshot id to stage the probe under (default probe-doc)."),
                        "compress": str_prop("Compression pipeline: none | int8 | int8ch | int4 | int4ch | evict:KEEP:SINK | evict-imp:KEEP:SINK | noise:PCT (default none)."),
                        "dir": str_prop("Snapshot directory (default data/snapshots)."),
                    },
                    "required": ["doc"],
                }),
            },
        ]
    }

    fn call(&mut self, name: &str, args: &Value) -> ToolResult {
        match name {
            "run" => self.run(args),
            "snapshot" => self.snapshot(args),
            "branch" => self.branch(args),
            "resume" => self.resume(args),
            "tree" => self.tree(args),
            "diff" => self.diff(args),
            "probe" => self.probe(args),
            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

// ---- orchestration helpers, mirroring engram-cli/src/main.rs ----

/// Prefill `prompt_tokens` then step `n-1` times; returns the generated tokens.
fn generate(
    b: &mut CandleBackend,
    prompt_tokens: &[u32],
    n: usize,
    sampler: &SamplerConfig,
) -> anyhow::Result<Vec<u32>> {
    anyhow::ensure!(n >= 1, "n must be >= 1");
    let mut out = Vec::with_capacity(n);
    let mut sr = b.prefill(prompt_tokens, sampler)?;
    out.push(sr.token);
    for _ in 1..n {
        sr = b.step(sr.token, sampler)?;
        out.push(sr.token);
    }
    Ok(out)
}

/// Continue an already-restored state by feeding `first_feed`, then step `m-1`.
fn continue_from(
    b: &mut CandleBackend,
    first_feed: u32,
    m: usize,
    sampler: &SamplerConfig,
) -> anyhow::Result<Vec<u32>> {
    anyhow::ensure!(m >= 1, "m must be >= 1");
    let mut out = Vec::with_capacity(m);
    let mut sr = b.step(first_feed, sampler)?;
    out.push(sr.token);
    for _ in 1..m {
        sr = b.step(sr.token, sampler)?;
        out.push(sr.token);
    }
    Ok(out)
}

/// Condition on doc+question (full KV), roll out the greedy answer, and capture
/// the softmaxed next-token distribution at every answer position.
fn baseline_answer(
    b: &mut CandleBackend,
    doc: &[u32],
    question: &[u32],
    answer_tokens: usize,
) -> anyhow::Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let greedy = SamplerConfig::greedy();
    let mut sr = b.prefill(doc, &greedy)?;
    for &q in question {
        sr = b.step(q, &greedy)?;
    }
    // `sr.logits` now predicts answer[0]; roll out greedily.
    let mut answer = Vec::with_capacity(answer_tokens);
    let mut dists = Vec::with_capacity(answer_tokens);
    let mut logits = sr.logits;
    for i in 0..answer_tokens {
        let p = inspector::softmax(&logits);
        let tok = inspector::argmax(&p) as u32;
        dists.push(p);
        answer.push(tok);
        if i + 1 < answer_tokens {
            logits = b.step(tok, &greedy)?.logits;
        }
    }
    Ok((answer, dists))
}

/// Prefill the doc, snapshot the KV state (optionally degraded), reload it,
/// replay the question, then teacher-force `answer`, capturing the distribution
/// that predicts each answer token. Returns (dists, full_bytes, effective_bytes).
fn restored_answer_dists(
    b: &mut CandleBackend,
    doc: &[u32],
    question: &[u32],
    answer: &[u32],
    id: &str,
    dir: &str,
    pipeline: &[Compression],
) -> anyhow::Result<(Vec<Vec<f32>>, usize, usize)> {
    let greedy = SamplerConfig::greedy();
    b.prefill(doc, &greedy)?;
    let state = b.get_state()?;
    let (state, full_bytes, effective_bytes) = if pipeline.is_empty() {
        let bytes = state.kv_blob.len();
        (state, bytes, bytes)
    } else {
        let (degraded, stats) = b.degrade_state(&state, pipeline, None)?;
        (degraded, stats.full_bytes, stats.effective_bytes)
    };
    let mut store = SnapshotStore::open(dir)?;
    store.write_state(id, None, &state, None)?;
    let reloaded = store.read_state(id)?;
    b.set_state(&reloaded)?;

    // Replay the question over the restored state; last step predicts answer[0].
    let mut sr = None;
    for &q in question {
        sr = Some(b.step(q, &greedy)?);
    }
    let mut logits = sr.expect("question must be non-empty").logits;
    let mut dists = Vec::with_capacity(answer.len());
    for (i, &tok) in answer.iter().enumerate() {
        dists.push(inspector::softmax(&logits));
        if i + 1 < answer.len() {
            logits = b.step(tok, &greedy)?.logits;
        }
    }
    Ok((dists, full_bytes, effective_bytes))
}
