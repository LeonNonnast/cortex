//! engram CLI — the first Flight Deck frontend.
//!
//! - `run`           — generate + export per-layer activation norms (Slice 0)
//! - `verify-resume` — bit-exact snapshot/restore acceptance test (Slice 1)
//! - `snapshot`      — generate K tokens, freeze state to disk (Slice 1)
//! - `resume`        — restore a snapshot and continue generating (Slice 1)

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use std::sync::Arc;
use std::time::{Duration, Instant};
use engram_agent::{memory_tools, AgentLoop, HashEmbedder, MemoryStore, ToolRegistry};
use engram_backend_candle::CandleBackend;
use engram_core::backend::{Device, LayerActivations};
use engram_core::state::SnapshotStore;
use engram_core::{
    inspector, Backend, Bus, Compression, CompressionStats, Controller, Event, Observer,
    SamplerConfig,
};
use engram_soma::SomaClient;

#[derive(Parser)]
#[command(name = "engram", about = "Latent-state snapshot runtime (Flight Deck CLI)")]
struct Cli {
    /// Inference device: `cpu`, `cuda` (= cuda:0), or `cuda:N`.
    /// CUDA requires building with `--features cuda`.
    #[arg(long, global = true, default_value = "cpu")]
    device: String,
    /// How the Flight Deck renders the engram event stream: pretty | json | off.
    #[arg(long, global = true, default_value = "pretty")]
    events: String,
    #[command(subcommand)]
    cmd: Cmd,
}

/// Build the Flight Deck observer selected by `--events`. The CLI only ever
/// consumes the typed [`Event`] protocol through this — never core internals.
fn make_observer(style: &str) -> Option<Box<dyn Observer>> {
    match style {
        "off" => None,
        "json" => Some(Box::new(JsonObserver)),
        _ => Some(Box::new(PrettyObserver)),
    }
}

fn new_bus(style: &str) -> Bus {
    let mut bus = Bus::new();
    if let Some(obs) = make_observer(style) {
        bus.subscribe(obs);
    }
    bus
}

/// Parse `--compress`:
/// `none` | `int8` | `int4` | `int8ch` | `int4ch` (ch = per-vector scale) |
/// `evict:K[:S]` (keep K KV tokens: first S sink + most recent K−S) |
/// `text[:K]` (text baseline: re-prefill the last K doc tokens; K omitted = all) |
/// `text-smart[:K]` (query-aware BM25 extractive baseline: re-prefill the
/// K-token budget of sentences most relevant to the question, in doc order).
fn parse_compression(s: &str) -> Result<Compression> {
    match s {
        "none" => Ok(Compression::None),
        "int8" => Ok(Compression::Quant { bits: 8, per_vector: false }),
        "int4" => Ok(Compression::Quant { bits: 4, per_vector: false }),
        "int8ch" => Ok(Compression::Quant { bits: 8, per_vector: true }),
        "int4ch" => Ok(Compression::Quant { bits: 4, per_vector: true }),
        "text" => Ok(Compression::Text { keep: usize::MAX }),
        "text-smart" => Ok(Compression::TextSmart { keep: usize::MAX }),
        other if other.starts_with("text-smart:") => {
            let keep = other["text-smart:".len()..]
                .parse::<usize>()
                .context("text-smart:K — K must be a positive integer")?;
            anyhow::ensure!(keep >= 1, "text-smart:K — K must be >= 1");
            Ok(Compression::TextSmart { keep })
        }
        other if other.starts_with("text:") => {
            let keep = other[5..].parse::<usize>().context("text:K — K must be a positive integer")?;
            anyhow::ensure!(keep >= 1, "text:K — K must be >= 1");
            Ok(Compression::Text { keep })
        }
        other if other.starts_with("noise:") => {
            let pct = other[6..].parse::<usize>().context("noise:P — P must be an integer percent")?;
            Ok(Compression::Noise { pct })
        }
        other => {
            // evict:K[:S] (recency) or h2o:K[:S] (importance / heavy-hitter).
            let (importance, rest) = match other.strip_prefix("h2o:") {
                Some(r) => (true, r),
                None => (
                    false,
                    other.strip_prefix("evict:").context(
                        "compress must be none | int8 | int4 | int8ch | int4ch | evict:K[:S] | h2o:K[:S] | text[:K] | text-smart[:K]",
                    )?,
                ),
            };
            let mut parts = rest.split(':');
            let keep = parts
                .next()
                .unwrap_or("")
                .parse::<usize>()
                .context("K must be a positive integer")?;
            let sink = match parts.next() {
                Some(s) => s.parse::<usize>().context("S must be an integer")?,
                None => 0,
            };
            anyhow::ensure!(keep >= 1, "K must be >= 1");
            anyhow::ensure!(sink < keep, "S must be < K (need room for >=1 non-sink token)");
            Ok(Compression::Evict { keep, sink, importance })
        }
    }
}

/// Canonical apply-rank of a transform in a composed pipeline. Eviction must run
/// before quantization so quant sees the already-shrunk token set (its scale
/// overhead is then counted on the survivors, not the discarded positions);
/// noise (a state-edit probe) runs last, on the final stored values.
fn transform_rank(c: &Compression) -> u8 {
    match c {
        Compression::Evict { .. } => 0,
        Compression::Quant { .. } => 1,
        Compression::Noise { .. } => 2,
        Compression::None | Compression::Text { .. } | Compression::TextSmart { .. } => 3,
    }
}

/// Parse a `--compress` spec into a *pipeline* of transforms composed with `+`
/// (e.g. `h2o:100:4+int8ch` = evict to 100 heavy-hitter tokens, then per-vector
/// int8 the survivors — Roadmap 2.3, orthogonal axes multiplied). A single spec
/// (no `+`) yields a one-element pipeline, identical to the old behaviour.
///
/// `none`, `text[:K]` and `text-smart[:K]` are whole-state modes, not
/// composable — they are only valid as a lone element.
fn parse_pipeline(s: &str) -> Result<Vec<Compression>> {
    let parts: Vec<&str> = s.split('+').collect();
    let mut pipeline: Vec<Compression> = parts
        .iter()
        .map(|p| parse_compression(p.trim()))
        .collect::<Result<_>>()?;
    if pipeline.len() > 1 {
        for c in &pipeline {
            anyhow::ensure!(
                !matches!(c, Compression::None | Compression::Text { .. } | Compression::TextSmart { .. }),
                "`none`, `text` and `text-smart` are whole-state modes and cannot be composed with `+`"
            );
        }
        // Reject duplicate transform kinds — two quants or two evicts in one
        // pipeline is almost certainly a mistake, not a meaningful composition.
        let mut ranks: Vec<u8> = pipeline.iter().map(transform_rank).collect();
        ranks.sort_unstable();
        anyhow::ensure!(
            ranks.windows(2).all(|w| w[0] != w[1]),
            "a pipeline may compose at most one of each transform kind (evict/quant/noise)"
        );
        // Apply in canonical order regardless of how the user wrote it.
        pipeline.sort_by_key(transform_rank);
    }
    Ok(pipeline)
}

/// Parse `--layers A:B` into a half-open layer band `[A, B)`; empty string = all.
fn parse_layers(s: &str) -> Result<Option<(usize, usize)>> {
    if s.is_empty() {
        return Ok(None);
    }
    let (a, b) = s.split_once(':').context("layers must be A:B")?;
    let a = a.parse::<usize>().context("layers A:B — A must be an integer")?;
    let b = b.parse::<usize>().context("layers A:B — B must be an integer")?;
    anyhow::ensure!(a < b, "layers A:B — need A < B");
    Ok(Some((a, b)))
}

fn parse_device(s: &str) -> Result<Device> {
    match s {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "gpu" => Ok(Device::Cuda(0)),
        other => other
            .strip_prefix("cuda:")
            .context("device must be cpu | cuda | cuda:N")?
            .parse()
            .map(Device::Cuda)
            .context("invalid cuda index"),
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Diagnostic: minimal candle autograd self-check (no model). Reports, per
    /// op, whether a gradient reaches a trainable Var — locates the L3 break.
    AutogradCheck,
    /// Load a model, generate N tokens, export per-layer activation norms.
    Run {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        tokens: usize,
        /// 0.0 = greedy (deterministic). >0 enables seeded sampling.
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        #[arg(long)]
        top_p: Option<f64>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "out/norms.csv")]
        out: String,
    },
    /// Bit-exact acceptance test: generate N uninterrupted, snapshot after K,
    /// restore into a fresh model, continue, and assert the tails are identical.
    VerifyResume {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 10)]
        tokens: usize,
        /// Snapshot after this many generated tokens (1 <= at < tokens).
        #[arg(long, default_value_t = 5)]
        at: usize,
        /// 0.0 = greedy. >0 exercises the bit-exact RNG-state restore.
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        #[arg(long)]
        top_p: Option<f64>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Slice 2: from one snapshot spawn divergent continuations; assert that
    /// different samplers diverge while the same sampler reproduces.
    VerifyBranch {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "Once upon a time")]
        prompt: String,
        /// Tokens generated before the branch point.
        #[arg(long, default_value_t = 5)]
        root: usize,
        /// Tokens generated in each branch.
        #[arg(long, default_value_t = 12)]
        branch_tokens: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Branch off an existing snapshot: continue with a sampler and save the
    /// result as a child node.
    Branch {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long)]
        parent_id: String,
        #[arg(long)]
        branch_id: String,
        #[arg(long, default_value_t = 8)]
        tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
        #[arg(long)]
        top_p: Option<f64>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
    },
    /// Print the snapshot branch tree.
    Tree {
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
    },
    /// Cosine-diff two snapshots' per-layer latent state (Viz roadmap #2).
    Diff {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long)]
        a: String,
        #[arg(long)]
        b: String,
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
        #[arg(long, default_value = "out/diff.csv")]
        out: String,
    },
    /// Generate K tokens and freeze the runtime state to disk under an id.
    Snapshot {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 5)]
        tokens: usize,
        #[arg(long)]
        id: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
    },
    /// Fidelity anchor (SPEC §11): read a document + question uninterrupted vs.
    /// snapshot-after-doc → reload-from-disk → ask. Teacher-forces the same
    /// answer in both and reports per-position KL. Full KV ⇒ KL≈0: the upper
    /// bound (100% fidelity at 100% bytes) every compression point is measured
    /// against.
    Probe {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        /// The document the model "reads" (its understanding is what we freeze).
        #[arg(long, default_value = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.")]
        doc: String,
        /// Read the document from a file instead (takes precedence over --doc).
        #[arg(long)]
        doc_file: Option<String>,
        /// The probe question asked after the document.
        #[arg(long, default_value = "Question: Who is the tower named after? Answer:")]
        question: String,
        /// Number of answer tokens to score.
        #[arg(long, default_value_t = 16)]
        answer_tokens: usize,
        /// Snapshot id the frozen post-document state is persisted under.
        #[arg(long, default_value = "probe-doc")]
        id: String,
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
        #[arg(long, default_value = "out/probe_kl.csv")]
        out: String,
        /// State transform between freeze and restore: `none` | `int8` | `int4` |
        /// `int8ch`/`int4ch` (per-vector scale) | `evict:K[:S]` (recency) |
        /// `h2o:K[:S]` (heavy-hitter) | `text[:K]` (text baseline) |
        /// `text-smart[:K]` (query-aware BM25 extractive baseline) | `noise:P`.
        #[arg(long, default_value = "none")]
        compress: String,
        /// Restrict compression to layer band `A:B` (half-open); empty = all
        /// layers. Probes *where* in the stack the state tolerates loss.
        #[arg(long, default_value = "")]
        layers: String,
    },
    /// Probe-*set* (Roadmap 1.2): run the fidelity probe over many cases from a
    /// JSONL file and aggregate — turns a single anecdote into statistics.
    /// Each line: {"doc"|"doc_file", "question", "expect"?, "fact_pos"?, "kind"?}.
    /// Reports mean/median/p90 KL, exact-match rate, fact-hit rate, sliced by
    /// `fact_pos` (start/mid/end) and `kind` (invented/real).
    ProbeSet {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        /// JSONL file of probe cases (one JSON object per line; `#` lines skipped).
        #[arg(long, default_value = "data/probes/starter.jsonl")]
        set: String,
        /// Number of answer tokens to score per case.
        #[arg(long, default_value_t = 8)]
        answer_tokens: usize,
        /// Same transform pipeline as `probe --compress` (composes with `+`).
        #[arg(long, default_value = "none")]
        compress: String,
        /// Restrict compression to layer band `A:B` (half-open); empty = all.
        #[arg(long, default_value = "")]
        layers: String,
        /// Scratch dir for the per-case snapshot round-trip.
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
        /// Per-case aggregate CSV.
        #[arg(long, default_value = "out/probe_set.csv")]
        out: String,
        /// Append-only analytics log (JSONL); one timestamped record per run.
        #[arg(long, default_value = "out/analytics.jsonl")]
        log: String,
    },
    /// Divergence geometry (Roadmap 3.2): for each compression point, measure the
    /// per-layer latent cosine between the full-KV and compressed continuation
    /// state AND the output KL, then correlate. Answers: does latent divergence
    /// (cheap to read) predict where compression breaks fidelity (expensive)?
    Geom {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.")]
        doc: String,
        #[arg(long)]
        doc_file: Option<String>,
        #[arg(long, default_value = "Question: Who is the tower named after? Answer:")]
        question: String,
        /// Comma-separated compression points to sweep (each may compose with `+`),
        /// e.g. `int8ch,int4ch,evict:100,h2o:100:4,int4`. Defaults are tuned to
        /// bite on the ~54-token default doc; raise the evict/h2o budgets for
        /// longer docs.
        #[arg(long, default_value = "int8ch,int8,int4ch,int4,evict:40:4,evict:20,h2o:30:4,h2o:15:4")]
        points: String,
        /// Scratch dir for the per-point snapshot round-trip.
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
        #[arg(long, default_value = "out/geom.csv")]
        out: String,
        /// Append-only analytics log (JSONL); one timestamped record per run.
        #[arg(long, default_value = "out/analytics.jsonl")]
        log: String,
    },
    /// Compute-axis benchmark: branching from one snapshot vs. re-prefilling the
    /// document N times (the text baseline). Measures unit costs in one process
    /// (model load excluded) and tabulates wall-clock + speedup over N.
    Bench {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.")]
        doc: String,
        #[arg(long)]
        doc_file: Option<String>,
        /// Tokens generated per branch / per re-prefill.
        #[arg(long, default_value_t = 16)]
        gen: usize,
        /// Timing repetitions to average each unit cost over.
        #[arg(long, default_value_t = 5)]
        reps: usize,
        /// CSV of unit costs + the N-table.
        #[arg(long, default_value = "out/bench.csv")]
        out: String,
        /// Append-only analytics log (JSONL); one timestamped record per run.
        #[arg(long, default_value = "out/analytics.jsonl")]
        log: String,
    },
    /// Latent-state engineering (L1): build a contrastive steering vector, sweep
    /// its coefficient α, and measure P(target token) — a continuous behavioral
    /// dial. Compares against a text-prompt baseline: can prompting match the
    /// calibrated control an off-manifold edit gives?
    Steer {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        /// Decoder layer after which to inject the steering vector.
        #[arg(long, default_value_t = 14)]
        layer: usize,
        /// Neutral probe prompt; we read the next-token distribution after it.
        #[arg(long, default_value = "All in all, the movie was")]
        probe: String,
        /// Positive / negative readout tokens (first sub-token is used).
        #[arg(long, default_value = " great")]
        pos_token: String,
        #[arg(long, default_value = " terrible")]
        neg_token: String,
        /// Tokens of steered continuation to print (coherence eyeball).
        #[arg(long, default_value_t = 12)]
        gen: usize,
    },
    /// Latent-state engineering (L2): blend two KV states element-wise,
    /// (1-t)·A + t·B, and sweep t. A state reachable by no single text — text is
    /// sequential, a blend is not. Reads P(A-token) vs P(B-token) across the mix.
    Blend {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "I really love cats. Cats are the best. My favorite animal is the")]
        ctx_a: String,
        #[arg(long, default_value = "I really love dogs. Dogs are the best. My favorite animal is the")]
        ctx_b: String,
        #[arg(long, default_value = " cat")]
        pos_token: String,
        #[arg(long, default_value = " dog")]
        neg_token: String,
        #[arg(long, default_value_t = 12)]
        gen: usize,
    },
    /// Latent-state engineering (L3): *learn* a steering vector to maximize
    /// P(target) by gradient-free SPSA (forward evaluations only) instead of
    /// deriving it contrastively. Reports the loss curve and how close the
    /// learned direction is to the contrastive one.
    LearnSteer {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value_t = 20)]
        layer: usize,
        #[arg(long, default_value = "All in all, the movie was")]
        probe: String,
        /// Token whose probability to maximize (first sub-token used).
        #[arg(long, default_value = " great")]
        target: String,
        #[arg(long, default_value_t = 60)]
        steps: usize,
        /// SPSA step size.
        #[arg(long, default_value_t = 0.5)]
        lr: f64,
        /// SPSA perturbation size.
        #[arg(long, default_value_t = 1.0)]
        c: f64,
    },
    /// Learned KV-gist (Roadmap 4.1 / L3b): learn `k` compact "gist" KV tokens per
    /// layer that reproduce a document's next-token behaviour, minimizing the KL
    /// against the full-KV run (the `probe` metric as a training loss) via AdamW.
    /// The transductive minimal-frontier: how few *learned* latent tokens re-enter
    /// the state? Reports initial→final KL and the byte ratio vs. the full KV.
    LearnKvGist {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long, default_value = "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.")]
        doc: String,
        #[arg(long)]
        doc_file: Option<String>,
        #[arg(long, default_value = "Question: Who is the tower named after? Answer:")]
        question: String,
        /// Answer tokens teacher-forced for the multi-position KL (whole answer,
        /// not just the first token).
        #[arg(long, default_value_t = 6)]
        answer_tokens: usize,
        /// Number of learned gist KV tokens per layer.
        #[arg(long, default_value_t = 8)]
        k: usize,
        #[arg(long, default_value_t = 80)]
        steps: usize,
        /// AdamW learning rate.
        #[arg(long, default_value_t = 0.05)]
        lr: f64,
        /// Also int8-per-vector quantize the learned gist and re-measure — pushes
        /// the byte frontier ~4× further left.
        #[arg(long)]
        quant: bool,
        /// Aggregate over a probe-set JSONL (learn a gist per case) instead of the
        /// single --doc; reports mean KL, exact-match and fact-hit across docs.
        #[arg(long)]
        set: Option<String>,
        /// Append-only analytics log (JSONL); one timestamped record per run.
        #[arg(long, default_value = "out/analytics.jsonl")]
        log: String,
    },
    /// Amortized KV-encoder (Roadmap 4.1 — the open frontier past L3b/#18): train
    /// ONE small cross-attention encoder over `--train` that projects a doc's full
    /// KV into `k` gist tokens, then apply it in a single forward pass to held-out
    /// `--eval` docs. Reports train vs. held-out KL — does latent→latent projection
    /// *generalize*? — plus exact/fact-hit and an optional transductive reference.
    LearnKvEncoder {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        /// Probe-set JSONL the encoder is trained on.
        #[arg(long, default_value = "data/probes/amortize_train.jsonl")]
        train: String,
        /// Held-out probe-set JSONL (disjoint entities) — the generalization test.
        #[arg(long, default_value = "data/probes/amortize_eval.jsonl")]
        eval: String,
        /// Answer tokens teacher-forced for the multi-position KL.
        #[arg(long, default_value_t = 1)]
        answer_tokens: usize,
        /// Gist KV tokens per layer (clamped to the shortest doc).
        #[arg(long, default_value_t = 8)]
        k: usize,
        /// AdamW optimizer steps.
        #[arg(long, default_value_t = 300)]
        steps: usize,
        /// Docs per minibatch (cycled deterministically across steps).
        #[arg(long, default_value_t = 8)]
        batch: usize,
        /// AdamW learning rate.
        #[arg(long, default_value_t = 0.02)]
        lr: f64,
        /// Also run the transductive gist on each eval doc (this many steps) as the
        /// reference frontier — the "amortization gap". 0 = skip.
        #[arg(long, default_value_t = 0)]
        vs_transductive: usize,
        /// Append-only analytics log (JSONL); one timestamped record per run.
        #[arg(long, default_value = "out/analytics.jsonl")]
        log: String,
    },
    /// Restore a snapshot by id and continue generating M tokens.
    Resume {
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        #[arg(long)]
        id: String,
        #[arg(long, default_value_t = 8)]
        tokens: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "data/snapshots")]
        dir: String,
    },
    /// Soma agent loop (engram-soma reasoner + engram-agent memory tools).
    /// Single-shot with `--prompt`, or an interactive REPL when omitted.
    Agent {
        /// Single-shot user message. Omit to start an interactive REPL.
        #[arg(long)]
        prompt: Option<String>,
        /// Memory embedder: `hash` (instant, non-semantic) or `candle` (latent).
        #[arg(long, default_value = "hash")]
        embedder: String,
        /// Candle embedder model id (only used when --embedder candle).
        #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
        model: String,
        /// Log each tool call/result to stderr.
        #[arg(long)]
        verbose: bool,
    },
}

/// Human-readable Flight Deck: renders the event stream as text.
struct PrettyObserver;

impl Observer for PrettyObserver {
    fn on_event(&mut self, event: &Event) {
        match event {
            Event::ModelLoaded { model_id, device, num_layers } => {
                println!("[loaded] {model_id} on {device} — {num_layers} captured layers");
            }
            Event::TokenGenerated { position, token, text } => {
                println!("[tok @{position}] id={token} {text:?}");
            }
            Event::ActivationCaptured { position, l2_per_layer } => {
                let n = l2_per_layer.len();
                let last = l2_per_layer.last().copied().unwrap_or_default();
                println!("[act @{position}] {n} layers, final-layer L2={last:.2}");
            }
            Event::SnapshotCreated { id, parent_id, position } => {
                let p = parent_id.as_deref().unwrap_or("∅");
                println!("[snapshot] id={id} parent={p} position={position}");
            }
            Event::BranchCreated { id, parent_id } => {
                println!("[branch] id={id} from={parent_id}");
            }
        }
    }
}

/// Machine-readable Flight Deck: one JSON record per event (the raw protocol).
struct JsonObserver;

impl Observer for JsonObserver {
    fn on_event(&mut self, event: &Event) {
        println!("{}", event.to_json_line());
    }
}

/// Generate `n` tokens from a fresh prefill; returns the generated token ids.
fn generate(
    b: &mut CandleBackend,
    prompt_tokens: &[u32],
    n: usize,
    sampler: &SamplerConfig,
) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(n);
    let mut sr = b.prefill(prompt_tokens, sampler)?;
    out.push(sr.token);
    for _ in 1..n {
        sr = b.step(sr.token, sampler)?;
        out.push(sr.token);
    }
    Ok(out)
}

/// Condition `b` on `doc` then `question` (each tokenized separately and fed
/// the *same way* in every run, so the KV is position-identical and the anchor
/// stays bit-exact), and return the raw logits for the first answer position.
fn condition(b: &mut CandleBackend, doc: &[u32], question: &[u32]) -> Result<Vec<f32>> {
    anyhow::ensure!(!doc.is_empty(), "probe needs a non-empty document");
    anyhow::ensure!(!question.is_empty(), "probe needs a non-empty --question");
    let greedy = SamplerConfig::greedy();
    let mut dist = b.prefill(doc, &greedy)?.logits;
    for &q in question {
        dist = b.step(q, &greedy)?.logits;
    }
    Ok(dist)
}

/// Baseline (uninterrupted) condition: read doc+question in one continuous run,
/// then greedily roll out `n` answer tokens, recording the next-token
/// distribution that produced each. Returns `(answer_tokens, distributions)`.
fn baseline_answer(
    b: &mut CandleBackend,
    doc: &[u32],
    question: &[u32],
    n: usize,
) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let greedy = SamplerConfig::greedy();
    let mut dist = condition(b, doc, question)?;
    let mut answer = Vec::with_capacity(n);
    let mut dists = Vec::with_capacity(n);
    for i in 0..n {
        let probs = inspector::softmax(&dist);
        let a = inspector::argmax(&probs) as u32;
        dists.push(probs);
        answer.push(a);
        if i + 1 < n {
            dist = b.step(a, &greedy)?.logits;
        }
    }
    Ok((answer, dists))
}

/// Restored condition: read the doc, freeze + persist the state to disk, reload
/// it from disk, then feed the question and **teacher-force** `answer` (feeding
/// the baseline's tokens, not B's own argmax) so the two runs stay aligned
/// position-by-position. Returns B's per-position distributions.
/// Teacher-force `answer` from a starting distribution `dist0` (the next-token
/// distribution for answer[0]), feeding the *given* answer tokens so the run
/// stays position-aligned with the baseline. Returns one distribution per token.
fn teacher_force(
    b: &mut CandleBackend,
    dist0: Vec<f32>,
    answer: &[u32],
) -> Result<Vec<Vec<f32>>> {
    let greedy = SamplerConfig::greedy();
    let mut dist = dist0;
    let mut dists = Vec::with_capacity(answer.len());
    for (i, &a) in answer.iter().enumerate() {
        dists.push(inspector::softmax(&dist));
        if i + 1 < answer.len() {
            dist = b.step(a, &greedy)?.logits;
        }
    }
    Ok(dists)
}

/// Split `text` into sentences, keeping each sentence's trailing whitespace so
/// re-concatenating a subset in order reconstructs correctly-spaced text. A
/// boundary is `.`/`!`/`?` followed by whitespace (or end). Iterates by char so
/// slices always land on UTF-8 boundaries; abbreviations may over-split, which
/// is harmless for BM25 scoring.
fn split_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if matches!(c, '.' | '!' | '?') {
            let ends = chars.peek().is_none_or(|&(_, nc)| nc.is_whitespace());
            if ends {
                let mut end = i + c.len_utf8();
                while let Some(&(j, nc)) = chars.peek() {
                    if nc.is_whitespace() {
                        end = j + nc.len_utf8();
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..end]);
                start = end;
            }
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Content terms for BM25: lowercase alphanumeric runs, dropping length-1 tokens
/// unless purely numeric (so fact-bearing digits like a model number survive).
fn bm25_terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2 || w.chars().all(|c| c.is_numeric()))
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Query-aware extractive text baseline. Score each sentence of the (detokenized)
/// document with BM25 against the probe question, then greedily keep the highest-
/// scoring sentences — re-emitted in original document order — until the retained
/// text hits the `budget` token count (`usize::MAX` = keep all). The retained
/// top-scoring sentence is always kept even if it alone exceeds the budget, so a
/// tiny budget never returns empty. Returns the retained text.
fn smart_extractive(
    b: &CandleBackend,
    doc: &[u32],
    question: &[u32],
    budget: usize,
) -> Result<String> {
    let doc_text = b.detokenize(doc)?;
    let q_text = b.detokenize(question)?;
    let sents = split_sentences(&doc_text);
    // Nothing to select from — return the whole doc (equivalent to `text`).
    if sents.len() <= 1 {
        return Ok(doc_text);
    }

    // BM25 (k1=1.5, b=0.75): sentences are the corpus, the question is the query.
    const K1: f32 = 1.5;
    const B: f32 = 0.75;
    let sent_terms: Vec<Vec<String>> = sents.iter().map(|s| bm25_terms(s)).collect();
    let n = sents.len() as f32;
    let avgdl = sent_terms.iter().map(|t| t.len()).sum::<usize>() as f32 / n.max(1.0);
    // Unique query terms.
    let mut q_terms: Vec<String> = bm25_terms(&q_text);
    q_terms.sort();
    q_terms.dedup();
    // idf per query term over the sentence corpus.
    let idf: std::collections::HashMap<&str, f32> = q_terms
        .iter()
        .map(|t| {
            let df = sent_terms.iter().filter(|s| s.iter().any(|w| w == t)).count() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            (t.as_str(), idf)
        })
        .collect();

    let mut scored: Vec<(usize, f32)> = sent_terms
        .iter()
        .enumerate()
        .map(|(i, terms)| {
            let dl = terms.len() as f32;
            let score = q_terms
                .iter()
                .map(|t| {
                    let f = terms.iter().filter(|w| *w == t).count() as f32;
                    if f == 0.0 {
                        return 0.0;
                    }
                    let idf = idf.get(t.as_str()).copied().unwrap_or(0.0);
                    idf * (f * (K1 + 1.0)) / (f + K1 * (1.0 - B + B * dl / avgdl.max(1e-6)))
                })
                .sum::<f32>();
            (i, score)
        })
        .collect();
    // Highest score first; ties broken by earlier document position.
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    // Greedily admit sentences whose combined re-tokenization fits the budget.
    let mut chosen: Vec<usize> = Vec::new();
    for &(idx, _) in &scored {
        let mut trial = chosen.clone();
        trial.push(idx);
        trial.sort_unstable();
        let text: String = trial.iter().map(|&i| sents[i]).collect();
        let toks = b.tokenize(&text)?.len();
        if toks <= budget {
            chosen = trial;
        } else if chosen.is_empty() {
            // Even the top sentence overflows — keep it anyway (never empty).
            chosen.push(idx);
            break;
        }
        // else: skip this sentence, a lower-ranked shorter one may still fit.
    }

    chosen.sort_unstable();
    Ok(chosen.iter().map(|&i| sents[i]).collect())
}

#[allow(clippy::too_many_arguments)] // a research harness knob-set; grouping would obscure it
fn restored_answer_dists(
    b: &mut CandleBackend,
    doc: &[u32],
    question: &[u32],
    answer: &[u32],
    id: &str,
    dir: &str,
    pipeline: &[Compression],
    layers: Option<(usize, usize)>,
) -> Result<(Vec<Vec<f32>>, CompressionStats)> {
    let greedy = SamplerConfig::greedy();

    // Text baseline: no KV restore at all. Re-prefill the (truncated) document
    // text + question. Bytes = UTF-8 length of the stored text — the dense
    // competitor the latent state has to beat. Text is only valid as a lone
    // transform (the parser rejects composing it with `+`).
    if let [Compression::Text { keep }] = pipeline {
        let k = (*keep).min(doc.len());
        let kept_doc = &doc[doc.len() - k..];
        b.prefill(doc, &greedy)?; // reference: what the full KV would have cost
        let full_bytes = b.get_state()?.kv_blob.len();
        let text_bytes = b.detokenize(kept_doc)?.len(); // String::len = UTF-8 byte count
        let dist0 = condition(b, kept_doc, question)?;
        let dists = teacher_force(b, dist0, answer)?;
        return Ok((dists, CompressionStats { full_bytes, effective_bytes: text_bytes, kept_tokens: k }));
    }

    // Smart text baseline: query-aware extractive compression. Instead of the
    // last K tokens, keep the K-token budget of the doc's *most question-
    // relevant* sentences (BM25), re-emitted in original order — the hard text
    // competitor for Finding #5. Byte accounting is identical to `text`.
    if let [Compression::TextSmart { keep }] = pipeline {
        let kept_text = smart_extractive(b, doc, question, *keep)?;
        let kept_doc = b.tokenize(&kept_text)?;
        anyhow::ensure!(!kept_doc.is_empty(), "text-smart selected an empty document");
        b.prefill(doc, &greedy)?; // reference: what the full KV would have cost
        let full_bytes = b.get_state()?.kv_blob.len();
        let text_bytes = kept_text.len(); // UTF-8 byte count of the retained text
        let dist0 = condition(b, &kept_doc, question)?;
        let dists = teacher_force(b, dist0, answer)?;
        return Ok((
            dists,
            CompressionStats { full_bytes, effective_bytes: text_bytes, kept_tokens: kept_doc.len() },
        ));
    }

    // KV path: read the doc, freeze, (optionally) compress, persist to disk,
    // reload into the wiped model, ask the question, teacher-force the answer.
    b.prefill(doc, &greedy)?;
    let state = b.get_state()?;
    let (state, stats) = b.degrade_state(&state, pipeline, layers)?;
    let mut store = SnapshotStore::open(dir)?;
    store.write_state(id, None, &state, None)?;
    let reloaded = SnapshotStore::open(dir)?.read_state(id)?;
    b.set_state(&reloaded)?;

    let mut dist = None;
    for &q in question {
        dist = Some(b.step(q, &greedy)?.logits);
    }
    let dist = dist.context("probe needs a non-empty --question")?;
    let dists = teacher_force(b, dist, answer)?;
    Ok((dists, stats))
}

/// Continue generating `m` tokens, feeding `first_feed` first (the unfed,
/// last-sampled token of a restored state).
fn continue_from(
    b: &mut CandleBackend,
    first_feed: u32,
    m: usize,
    sampler: &SamplerConfig,
) -> Result<Vec<u32>> {
    let mut out = Vec::with_capacity(m);
    let mut feed = first_feed;
    for _ in 0..m {
        let sr = b.step(feed, sampler)?;
        out.push(sr.token);
        feed = sr.token;
    }
    Ok(out)
}

/// One case in a `probe-set` JSONL file. `doc` (inline) or `doc_file` supplies
/// the passage; `question` is the probe. `expect`/`fact_pos`/`kind` are optional
/// labels used for the fact-hit metric and the sliced aggregates.
/// A tokenized probe triple `(doc_tokens, question_tokens, expect)` fed to the
/// amortized KV-encoder trainer.
type ProbeTriples = Vec<(Vec<u32>, Vec<u32>, Option<String>)>;

#[derive(Deserialize)]
struct ProbeCase {
    #[serde(default)]
    doc: String,
    #[serde(default)]
    doc_file: Option<String>,
    question: String,
    /// Substring the answer must contain to count as a "fact hit".
    #[serde(default)]
    expect: Option<String>,
    /// Where the probed fact sits in the doc: "start" | "mid" | "end".
    #[serde(default)]
    fact_pos: Option<String>,
    /// "invented" (only the state can know it) | "real" (pretraining control).
    #[serde(default)]
    kind: Option<String>,
}

/// The fidelity metrics of a single probe case.
struct CaseResult {
    n: usize,
    mean_kl: f32,
    max_kl: f32,
    top1: usize,
    exact: bool,
    /// `Some(true/false)` if the case had an `expect` string; `None` otherwise.
    fact_hit: Option<bool>,
    /// Stored size of the (compressed) state as a fraction of the full-KV bytes —
    /// the "space" axis for the quality-vs-size comparison.
    pct_of_full: f32,
}

/// Run one fidelity probe case (the shared core of `probe` and `probe-set`):
/// baseline answer vs. restored-from-(compressed)-state answer, teacher-forced.
#[allow(clippy::too_many_arguments)] // research harness knob-set
fn run_probe_case(
    b: &mut CandleBackend,
    doc: &[u32],
    question: &[u32],
    answer_tokens: usize,
    pipeline: &[Compression],
    layers: Option<(usize, usize)>,
    id: &str,
    dir: &str,
    expect: Option<&str>,
) -> Result<CaseResult> {
    let (answer, dists_a) = baseline_answer(b, doc, question, answer_tokens)?;
    let (dists_b, stats) =
        restored_answer_dists(b, doc, question, &answer, id, dir, pipeline, layers)?;
    let pct_of_full = stats.effective_bytes as f32 / stats.full_bytes.max(1) as f32;
    let mut kls = Vec::with_capacity(answer.len());
    let mut top1 = 0usize;
    for (pa, pb) in dists_a.iter().zip(&dists_b) {
        kls.push(inspector::kl_divergence(pa, pb)?);
        if inspector::argmax(pa) == inspector::argmax(pb) {
            top1 += 1;
        }
    }
    let n = kls.len();
    let mean_kl = if n > 0 { kls.iter().sum::<f32>() / n as f32 } else { 0.0 };
    let max_kl = kls.iter().cloned().fold(0.0f32, f32::max);
    let b_answer: Vec<u32> = dists_b.iter().map(|p| inspector::argmax(p) as u32).collect();
    let exact = b_answer == answer;
    let fact_hit = match expect {
        Some(s) if !s.is_empty() => Some(b.detokenize(&b_answer)?.contains(s)),
        _ => None,
    };
    Ok(CaseResult { n, mean_kl, max_kl, top1, exact, fact_hit, pct_of_full })
}

/// Percentile of an already-sorted slice via nearest-rank; 0.0 for empty.
fn pctl(sorted: &[f32], p: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f32) * p).round() as usize;
    sorted[idx]
}

/// Aggregate fidelity over a set of probe cases.
struct Agg {
    n: usize,
    mean_kl: f32,
    median_kl: f32,
    p90_kl: f32,
    top1_rate: f32,
    exact_rate: f32,
    fact_hits: usize,
    fact_total: usize,
}

fn aggregate(rs: &[&CaseResult]) -> Agg {
    let n = rs.len();
    let mut kls: Vec<f32> = rs.iter().map(|r| r.mean_kl).collect();
    kls.sort_by(f32::total_cmp);
    let mean_kl = if n > 0 { kls.iter().sum::<f32>() / n as f32 } else { 0.0 };
    let top1_num: usize = rs.iter().map(|r| r.top1).sum();
    let top1_den: usize = rs.iter().map(|r| r.n).sum();
    Agg {
        n,
        mean_kl,
        median_kl: pctl(&kls, 0.5),
        p90_kl: pctl(&kls, 0.9),
        top1_rate: if top1_den > 0 { top1_num as f32 / top1_den as f32 } else { 0.0 },
        exact_rate: if n > 0 { rs.iter().filter(|r| r.exact).count() as f32 / n as f32 } else { 0.0 },
        fact_hits: rs.iter().filter(|r| r.fact_hit == Some(true)).count(),
        fact_total: rs.iter().filter(|r| r.fact_hit.is_some()).count(),
    }
}

fn print_agg(label: &str, a: &Agg) {
    let fact = if a.fact_total > 0 {
        format!("{}/{} ({:.0}%)", a.fact_hits, a.fact_total, 100.0 * a.fact_hits as f32 / a.fact_total as f32)
    } else {
        "—".to_string()
    };
    println!(
        "{label:<16} {:>4}  {:>10.3e} {:>10.3e} {:>10.3e}  {:>6.1}%  {:>6.1}%  {fact}",
        a.n, a.mean_kl, a.median_kl, a.p90_kl, 100.0 * a.top1_rate, 100.0 * a.exact_rate
    );
}

/// Pearson correlation of two equal-length series; NaN if undefined (n<2 or a
/// constant series).
fn pearson(xs: &[f32], ys: &[f32]) -> f32 {
    let n = xs.len();
    if n < 2 || n != ys.len() {
        return f32::NAN;
    }
    let mx = xs.iter().sum::<f32>() / n as f32;
    let my = ys.iter().sum::<f32>() / n as f32;
    let (mut sxy, mut sxx, mut syy) = (0.0f32, 0.0f32, 0.0f32);
    for (&x, &y) in xs.iter().zip(ys) {
        let (dx, dy) = (x - mx, y - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return f32::NAN;
    }
    sxy / (sxx.sqrt() * syy.sqrt())
}

/// Restore the post-doc state (optionally degraded by `pipeline`), feed the
/// question, and return the last step's per-layer activations + next-token
/// distribution — the comparison point for `geom`'s latent-vs-output analysis.
fn probe_point(
    b: &mut CandleBackend,
    doc: &[u32],
    question: &[u32],
    pipeline: &[Compression],
    layers: Option<(usize, usize)>,
) -> Result<(LayerActivations, Vec<f32>)> {
    let greedy = SamplerConfig::greedy();
    b.prefill(doc, &greedy)?;
    let state = b.get_state()?;
    let (state, _stats) = b.degrade_state(&state, pipeline, layers)?;
    b.set_state(&state)?;
    let mut last = None;
    for &q in question {
        last = Some(b.step(q, &greedy)?);
    }
    let sr = last.context("geom needs a non-empty question")?;
    Ok((sr.activations, inspector::softmax(&sr.logits)))
}

/// Append one measurement record to an append-only analytics log (JSONL). Each
/// line is a self-contained JSON object stamped with wall-clock unix seconds, so
/// research runs accumulate into a traceable, greppable history. `record` is the
/// caller-supplied body (config + metrics); this adds `ts_unix`.
fn log_analytics(path: &str, mut record: serde_json::Value) -> Result<()> {
    use std::io::Write;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Some(obj) = record.as_object_mut() {
        obj.insert("ts_unix".to_string(), serde_json::json!(ts));
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).ok();
        }
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("open analytics log {path}"))?;
    writeln!(f, "{}", serde_json::to_string(&record)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let device = parse_device(&cli.device)?;
    let style = cli.events;
    match cli.cmd {
        Cmd::AutogradCheck => {
            println!("candle autograd self-check (Var through single ops):");
            print!("{}", engram_backend_candle::autograd_selfcheck()?);
        }
        Cmd::Run { model, prompt, tokens, temperature, top_p, seed, out } => {
            eprintln!("Loading {model} (first run downloads ~3 GB) …");
            let backend = CandleBackend::load(&model, device)?;
            let mut ctrl = Controller::new(backend);
            if let Some(obs) = make_observer(&style) {
                ctrl.bus.subscribe(obs);
            }
            ctrl.announce();

            let sampler = SamplerConfig { temperature, top_p, seed };
            let result = ctrl.generate(&prompt, tokens, &sampler)?;
            println!("\n=== Output ===\n{}{}\n", prompt, result.text);

            let norms = inspector::l2_norm_per_layer(&result.final_activations);
            let mut csv = String::from("layer,l2_norm\n");
            for (i, n) in norms.iter().enumerate() {
                csv.push_str(&format!("{i},{n}\n"));
            }
            std::fs::write(&out, csv)?;
            println!(
                "Wrote per-layer L2 norms to {out} ({} layers, hidden_size {})",
                norms.len(),
                result.final_activations.hidden_size
            );
        }

        Cmd::VerifyResume { model, prompt, tokens, at, temperature, top_p, seed } => {
            anyhow::ensure!(at >= 1 && at < tokens, "need 1 <= --at < --tokens");
            let sampler = SamplerConfig { temperature, top_p, seed };

            eprintln!("Run A (uninterrupted) — loading {model} …");
            let mut a = CandleBackend::load(&model, device)?;
            let pt = a.tokenize(&prompt)?;

            let mut full = Vec::with_capacity(tokens);
            let mut sr = a.prefill(&pt, &sampler)?;
            full.push(sr.token);
            let mut snap = if full.len() == at { Some(a.get_state()?) } else { None };
            for _ in 1..tokens {
                sr = a.step(sr.token, &sampler)?;
                full.push(sr.token);
                if full.len() == at {
                    snap = Some(a.get_state()?);
                }
            }
            let snap = snap.context("snapshot was not taken (check --at)")?;

            eprintln!("Run B (restore + continue) — loading fresh model …");
            let mut b = CandleBackend::load(&model, device)?;
            b.set_state(&snap)?;
            let cont = continue_from(&mut b, full[at - 1], tokens - at, &sampler)?;

            let expected = &full[at..];
            let ok = expected == cont.as_slice();
            println!("\nfull          : {full:?}");
            println!("expected tail : {expected:?}");
            println!("restored tail : {cont:?}");
            println!("\ntext (full)    : {}{}", prompt, a.detokenize(&full)?);
            println!("text (restored): …{}", b.detokenize(&cont)?);
            if ok {
                println!("\n✅ PASS — bit-exact resume: restored continuation matches uninterrupted run.");
            } else {
                println!("\n❌ FAIL — restored continuation diverged.");
                std::process::exit(1);
            }
        }

        Cmd::Snapshot { model, prompt, tokens, id, seed, dir } => {
            let sampler = SamplerConfig { temperature: 0.0, top_p: None, seed };
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let pt = b.tokenize(&prompt)?;
            let gen = generate(&mut b, &pt, tokens, &sampler)?;
            let state = b.get_state()?;

            let mut store = SnapshotStore::open(&dir)?;
            let node = store.write_state(&id, None, &state, Some(prompt.clone()))?;
            let mut bus = new_bus(&style);
            bus.emit(Event::SnapshotCreated {
                id: node.id.clone(),
                parent_id: node.parent_id.clone(),
                position: node.position,
            });
            eprintln!("({} tokens, kv {} bytes) → {dir}", gen.len(), state.kv_blob.len());
            println!("text so far: {}{}", prompt, b.detokenize(&gen)?);
        }

        Cmd::Probe { model, doc, doc_file, question, answer_tokens, id, dir, out, compress, layers } => {
            anyhow::ensure!(answer_tokens >= 1, "--answer-tokens must be >= 1");
            let pipeline = parse_pipeline(&compress)?;
            let layer_band = parse_layers(&layers)?;
            let doc = match &doc_file {
                Some(path) => std::fs::read_to_string(path)
                    .with_context(|| format!("read doc file {path}"))?,
                None => doc,
            };
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let doc_tok = b.tokenize(&doc)?;
            let q_tok = b.tokenize(&question)?;
            eprintln!(
                "doc {} tokens, question {} tokens, scoring {answer_tokens} answer tokens (compress={compress})",
                doc_tok.len(),
                q_tok.len()
            );

            // A — uninterrupted: read doc+question in one run, greedily answer.
            let (answer, dists_a) = baseline_answer(&mut b, &doc_tok, &q_tok, answer_tokens)?;
            // B — snapshot the post-doc state to disk (optionally compressed),
            // reload, ask the question, teacher-forced on A's answer so the
            // per-position distributions line up.
            let (dists_b, stats) = restored_answer_dists(
                &mut b, &doc_tok, &q_tok, &answer, &id, &dir, &pipeline, layer_band,
            )?;

            // Per-position KL(A || B) + top-1 agreement + exact answer match.
            let mut kls = Vec::with_capacity(answer.len());
            let mut top1 = 0usize;
            for (pa, pb) in dists_a.iter().zip(&dists_b) {
                kls.push(inspector::kl_divergence(pa, pb)?);
                if inspector::argmax(pa) == inspector::argmax(pb) {
                    top1 += 1;
                }
            }
            let n = kls.len();
            let mean = kls.iter().sum::<f32>() / n as f32;
            let max = kls.iter().cloned().fold(0.0f32, f32::max);
            let b_answer: Vec<u32> =
                dists_b.iter().map(|p| inspector::argmax(p) as u32).collect();
            let exact = b_answer == answer;

            let mut csv = String::from("position,kl_nats,top1_match\n");
            for (i, kl) in kls.iter().enumerate() {
                let m = (inspector::argmax(&dists_a[i]) == inspector::argmax(&dists_b[i])) as u8;
                csv.push_str(&format!("{i},{kl},{m}\n"));
            }
            std::fs::write(&out, csv)?;

            let ratio = stats.effective_bytes as f64 / stats.full_bytes as f64;
            let factor = stats.full_bytes as f64 / stats.effective_bytes.max(1) as f64;
            let bpt_full = stats.full_bytes as f64 / doc_tok.len().max(1) as f64;
            let bpt_eff = stats.effective_bytes as f64 / doc_tok.len().max(1) as f64;
            let band = layer_band.map_or_else(|| "all".to_string(), |(a, c)| format!("{a}:{c}"));

            println!("\n=== Probe: fidelity vs. compression (compress={compress}, layers={band}) ===");
            println!("answer (baseline) : {}", b.detokenize(&answer)?);
            println!("answer (restored) : {}", b.detokenize(&b_answer)?);
            println!("\nstored bytes : {} → {} ({:.2}% of full · {factor:.0}× smaller)", stats.full_bytes, stats.effective_bytes, ratio * 100.0);
            println!("bytes/token  : {bpt_full:.0} → {bpt_eff:.0}  (kept {}/{} tokens)", stats.kept_tokens, doc_tok.len());
            println!("mean KL(A‖B) : {mean:.3e} nats");
            println!("max  KL(A‖B) : {max:.3e} nats");
            println!("top-1 match  : {top1}/{n}");
            println!("exact answer : {}", if exact { "yes" } else { "no" });
            println!("per-position KL → {out}");

            let is_anchor = pipeline.iter().all(|c| matches!(c, Compression::None));
            if is_anchor {
                if exact && max < 1e-3 {
                    println!(
                        "\n✅ ANCHOR — restored-from-disk state reproduces the uninterrupted\n   run (KL≈0). Upper bound: 100% fidelity at {bpt_full:.0} bytes/token."
                    );
                } else {
                    println!(
                        "\n⚠️  Restored run drifted (max KL {max:.3e}, exact={exact}). For the\n   FULL-KV anchor this should not happen — investigate before trusting\n   any compression number."
                    );
                }
            } else {
                println!(
                    "\n📈 CURVE POINT '{compress}' — {:.1}% of full bytes ({bpt_eff:.0} B/tok),\n   mean KL {mean:.3e}, top-1 {top1}/{n}, exact answer={exact}.\n   (KL>0 = fidelity lost to compression; compare against the anchor.)",
                    ratio * 100.0
                );
            }
        }

        Cmd::ProbeSet { model, set, answer_tokens, compress, layers, dir, out, log } => {
            anyhow::ensure!(answer_tokens >= 1, "--answer-tokens must be >= 1");
            let pipeline = parse_pipeline(&compress)?;
            let layer_band = parse_layers(&layers)?;
            let raw = std::fs::read_to_string(&set)
                .with_context(|| format!("read probe set {set}"))?;
            let mut cases: Vec<ProbeCase> = Vec::new();
            for (ln, line) in raw.lines().enumerate() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                cases.push(
                    serde_json::from_str(t)
                        .with_context(|| format!("{set}:{} — invalid JSON case", ln + 1))?,
                );
            }
            anyhow::ensure!(!cases.is_empty(), "no cases found in {set}");

            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            eprintln!("{} cases, compress={compress}", cases.len());

            let mut results: Vec<CaseResult> = Vec::with_capacity(cases.len());
            // (fact_pos, kind) label per case, index-aligned with `results`.
            let mut labels: Vec<(Option<String>, Option<String>)> = Vec::new();
            for (i, c) in cases.iter().enumerate() {
                let doc_text = match &c.doc_file {
                    Some(p) => std::fs::read_to_string(p)
                        .with_context(|| format!("case {}: read doc_file {p}", i + 1))?,
                    None => c.doc.clone(),
                };
                anyhow::ensure!(!doc_text.trim().is_empty(), "case {} has an empty doc", i + 1);
                let doc_tok = b.tokenize(&doc_text)?;
                let q_tok = b.tokenize(&c.question)?;
                let id = format!("probeset-{i}");
                let r = run_probe_case(
                    &mut b, &doc_tok, &q_tok, answer_tokens, &pipeline, layer_band, &id, &dir,
                    c.expect.as_deref(),
                )?;
                let fact = r.fact_hit.map_or("—", |h| if h { "hit" } else { "miss" });
                eprintln!(
                    "  case {:>3}: mean KL {:.3e}  exact={}  fact={fact}",
                    i + 1, r.mean_kl, r.exact
                );
                results.push(r);
                labels.push((c.fact_pos.clone(), c.kind.clone()));
            }

            let mut csv =
                String::from("case,fact_pos,kind,n,mean_kl,max_kl,top1,exact,fact_hit,pct_of_full\n");
            for (i, r) in results.iter().enumerate() {
                let (fp, kd) = &labels[i];
                let fh = r.fact_hit.map_or(String::new(), |h| h.to_string());
                csv.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{fh},{}\n",
                    i + 1, fp.as_deref().unwrap_or(""), kd.as_deref().unwrap_or(""),
                    r.n, r.mean_kl, r.max_kl, r.top1, r.exact, r.pct_of_full
                ));
            }
            std::fs::write(&out, csv)?;
            let pct_of_full =
                results.iter().map(|r| r.pct_of_full).sum::<f32>() / results.len().max(1) as f32;

            let all: Vec<&CaseResult> = results.iter().collect();
            println!("\n=== probe-set: {} cases · compress={compress} ===", results.len());
            println!(
                "{:<16} {:>4}  {:>10} {:>10} {:>10}  {:>7}  {:>7}  fact_hit",
                "slice", "n", "mean_kl", "median_kl", "p90_kl", "top1", "exact"
            );
            let overall = aggregate(&all);
            print_agg("overall", &overall);

            let mut positions: Vec<String> = labels.iter().filter_map(|(fp, _)| fp.clone()).collect();
            positions.sort();
            positions.dedup();
            for p in &positions {
                let subset: Vec<&CaseResult> = results
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| labels[*i].0.as_deref() == Some(p))
                    .map(|(_, r)| r)
                    .collect();
                print_agg(&format!("pos:{p}"), &aggregate(&subset));
            }
            let mut kinds: Vec<String> = labels.iter().filter_map(|(_, k)| k.clone()).collect();
            kinds.sort();
            kinds.dedup();
            for k in &kinds {
                let subset: Vec<&CaseResult> = results
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| labels[*i].1.as_deref() == Some(k))
                    .map(|(_, r)| r)
                    .collect();
                print_agg(&format!("kind:{k}"), &aggregate(&subset));
            }
            log_analytics(
                &log,
                serde_json::json!({
                    "cmd": "probe-set",
                    "model": model,
                    "device": device.to_string(),
                    "set": set,
                    "compress": compress,
                    "pct_of_full": pct_of_full,
                    "cases": overall.n,
                    "mean_kl": overall.mean_kl,
                    "median_kl": overall.median_kl,
                    "p90_kl": overall.p90_kl,
                    "top1_rate": overall.top1_rate,
                    "exact_rate": overall.exact_rate,
                    "fact_hits": overall.fact_hits,
                    "fact_total": overall.fact_total,
                }),
            )?;
            println!("\nper-case → {out}   ·   analytics appended → {log}");
        }

        Cmd::Geom { model, doc, doc_file, question, points, dir: _, out, log } => {
            let doc = match &doc_file {
                Some(path) => std::fs::read_to_string(path)
                    .with_context(|| format!("read doc file {path}"))?,
                None => doc,
            };
            let point_specs: Vec<String> = points
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            anyhow::ensure!(!point_specs.is_empty(), "need at least one --points entry");

            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let doc_tok = b.tokenize(&doc)?;
            let q_tok = b.tokenize(&question)?;
            anyhow::ensure!(!q_tok.is_empty(), "geom needs a non-empty --question");
            eprintln!("doc {} tokens, {} points", doc_tok.len(), point_specs.len());

            // Anchor = full-KV restored continuation state.
            let (anchor_act, anchor_probs) =
                probe_point(&mut b, &doc_tok, &q_tok, &[Compression::None], None)?;
            let nlayers = anchor_act.per_layer.len();

            let mut kls: Vec<f32> = Vec::new();
            let mut mean_divs: Vec<f32> = Vec::new();
            let mut per_layer_div: Vec<Vec<f32>> = vec![Vec::new(); nlayers];
            let mut kept_specs: Vec<String> = Vec::new();
            for spec in &point_specs {
                let pipeline = parse_pipeline(spec)?;
                if pipeline.iter().any(|c| matches!(c, Compression::Text { .. } | Compression::TextSmart { .. })) {
                    eprintln!("  skip '{spec}': text baseline has no comparable latent state");
                    continue;
                }
                let (act, probs) = probe_point(&mut b, &doc_tok, &q_tok, &pipeline, None)?;
                let kl = inspector::kl_divergence(&anchor_probs, &probs)?;
                let cos = inspector::cosine_diff(&anchor_act, &act)?;
                let divs: Vec<f32> = cos.iter().map(|c| 1.0 - c).collect();
                let mean_div = divs.iter().sum::<f32>() / divs.len().max(1) as f32;
                for (l, d) in divs.iter().enumerate() {
                    per_layer_div[l].push(*d);
                }
                kls.push(kl);
                mean_divs.push(mean_div);
                kept_specs.push(spec.clone());
                eprintln!("  {spec:<18} KL {kl:.3e}  mean latent-div {mean_div:.4}");
            }
            anyhow::ensure!(kls.len() >= 2, "need >= 2 non-text points to correlate");

            let mut csv = String::from("point,output_kl,mean_latent_div\n");
            for i in 0..kls.len() {
                csv.push_str(&format!("{},{},{}\n", kept_specs[i], kls[i], mean_divs[i]));
            }
            std::fs::write(&out, csv)?;

            let r_overall = pearson(&mean_divs, &kls);
            let mut best = (0usize, f32::NEG_INFINITY);
            for (l, series) in per_layer_div.iter().enumerate() {
                let r = pearson(series, &kls);
                if r.is_finite() && r > best.1 {
                    best = (l, r);
                }
            }
            println!("\n=== geom: latent divergence vs output KL ({} points) ===", kls.len());
            println!("Pearson(mean latent-div, output KL) = {r_overall:.3}");
            if best.1.is_finite() {
                println!("best single-layer predictor : layer {} (r = {:.3})", best.0, best.1);
            }
            log_analytics(
                &log,
                serde_json::json!({
                    "cmd": "geom",
                    "model": model,
                    "device": device.to_string(),
                    "doc_tokens": doc_tok.len(),
                    "points": kept_specs,
                    "pearson_mean_div_vs_kl": r_overall,
                    "best_layer": best.0,
                    "best_layer_r": best.1,
                }),
            )?;
            println!("per-point → {out}   ·   analytics appended → {log}");
            println!(
                "\nReading: r→1 means cheap per-layer latent divergence predicts where\ncompression breaks fidelity (the expensive output KL) — a proxy readable\nwithout teacher-forcing a full answer."
            );
        }

        Cmd::Bench { model, doc, doc_file, gen, reps, out, log } => {
            anyhow::ensure!(gen >= 1 && reps >= 1, "--gen and --reps must be >= 1");
            let doc = match &doc_file {
                Some(path) => std::fs::read_to_string(path)
                    .with_context(|| format!("read doc file {path}"))?,
                None => doc,
            };
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let doc_tok = b.tokenize(&doc)?;
            let greedy = SamplerConfig::greedy();

            let avg = |total: Duration| total.as_secs_f64() * 1000.0 / reps as f64;

            // Warm-up (first forward primes allocations/caches; not timed).
            b.prefill(&doc_tok, &greedy)?;

            // T_prefill — forward the whole document (the amortizable cost).
            let mut t = Duration::ZERO;
            for _ in 0..reps {
                let s = Instant::now();
                b.prefill(&doc_tok, &greedy)?;
                t += s.elapsed();
            }
            let t_prefill = avg(t);

            // Freeze once, then measure restore (set_state) cost.
            b.prefill(&doc_tok, &greedy)?;
            let state = b.get_state()?;
            let mut t = Duration::ZERO;
            for _ in 0..reps {
                let s = Instant::now();
                b.set_state(&state)?;
                t += s.elapsed();
            }
            let t_restore = avg(t);

            // T_gen — generate `gen` tokens after the context is established
            // (identical work in both strategies).
            let mut t = Duration::ZERO;
            for _ in 0..reps {
                b.set_state(&state)?;
                let feed = *b.token_ids().last().context("no tokens after restore")?;
                let s = Instant::now();
                continue_from(&mut b, feed, gen, &greedy)?;
                t += s.elapsed();
            }
            let t_gen = avg(t);

            println!("\n=== Compute axis: branch vs. text re-prefill ===");
            println!("doc {} tokens, {gen} gen tokens/branch, {reps} reps", doc_tok.len());
            println!("\nunit costs (ms):");
            println!("  prefill(doc) : {t_prefill:8.1}   (paid once when branching, every time for text)");
            println!("  restore KV   : {t_restore:8.1}   (the branch shortcut)");
            println!("  generate {gen:<3} : {t_gen:8.1}   (shared by both)", );

            // Exact totals: each iteration is uniform-cost.
            //   branch(N) = prefill + N·(restore + gen)
            //   text(N)   =           N·(prefill + gen)
            println!("\n   N | branch(ms) | text(ms) | speedup");
            println!("  ---+------------+----------+--------");
            let ns = [1usize, 2, 4, 8, 16, 32, 64];
            let mut table_csv = String::from("n,branch_ms,text_ms,speedup\n");
            let mut table_json: Vec<serde_json::Value> = Vec::new();
            for n in ns {
                let branch = t_prefill + n as f64 * (t_restore + t_gen);
                let text = n as f64 * (t_prefill + t_gen);
                let speedup = text / branch;
                println!("  {n:>3}| {branch:>10.1} | {text:>8.1} | {speedup:>5.2}×");
                table_csv.push_str(&format!("{n},{branch:.3},{text:.3},{speedup:.4}\n"));
                table_json.push(serde_json::json!({ "n": n, "branch_ms": branch, "text_ms": text, "speedup": speedup }));
            }
            let asymptote = (t_prefill + t_gen) / (t_restore + t_gen);
            println!(
                "\nN→∞ speedup → {asymptote:.2}×  (= (prefill+gen)/(restore+gen)).\n\
                 Branching amortizes the doc prefill; text pays it every time. The win\n\
                 grows with the prefill:gen ratio — long context, short continuations win most."
            );

            let mut csv = format!(
                "metric,ms\nprefill_doc,{t_prefill:.3}\nrestore_kv,{t_restore:.3}\ngenerate,{t_gen:.3}\n\n"
            );
            csv.push_str(&table_csv);
            std::fs::write(&out, csv)?;
            log_analytics(
                &log,
                serde_json::json!({
                    "cmd": "bench",
                    "model": model,
                    "device": device.to_string(),
                    "doc_tokens": doc_tok.len(),
                    "gen": gen,
                    "reps": reps,
                    "prefill_ms": t_prefill,
                    "restore_ms": t_restore,
                    "generate_ms": t_gen,
                    "asymptote_speedup": asymptote,
                    "table": table_json,
                }),
            )?;
            println!("results → {out}   ·   analytics appended → {log}");
        }

        Cmd::Steer { model, layer, probe, pos_token, neg_token, gen } => {
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let to_vec = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let pos = to_vec(&[
                "I love this so much, it's absolutely wonderful and delightful!",
                "What a fantastic, joyful, brilliant experience.",
                "This is amazing, superb, and truly excellent.",
                "Everything here is great, happy, and beautiful.",
                "An outstanding, marvelous, and lovely day.",
            ]);
            let neg = to_vec(&[
                "I hate this so much, it's absolutely awful and dreadful.",
                "What a terrible, miserable, gloomy experience.",
                "This is horrible, dreadful, and truly appalling.",
                "Everything here is bad, sad, and ugly.",
                "A disgusting, dismal, and lousy day.",
            ]);
            eprintln!("Building steering vector at layer {layer} from {}+{} examples …", pos.len(), neg.len());
            let v = b.steering_vector(&pos, &neg, layer)?;

            let probe_tok = b.tokenize(&probe)?;
            let pos_id = *b.tokenize(&pos_token)?.first().context("empty pos token")? as usize;
            let neg_id = *b.tokenize(&neg_token)?.first().context("empty neg token")? as usize;
            let greedy = SamplerConfig::greedy();
            // (P(pos), P(neg), top-1 prob, entropy in nats)
            let readout = |probs: &[f32]| -> (f32, f32, f32, f32) {
                let top1 = probs.iter().cloned().fold(0.0f32, f32::max);
                let ent: f32 = probs.iter().filter(|&&p| p > 0.0).map(|&p| -p * p.ln()).sum();
                (probs[pos_id], probs[neg_id], top1, ent)
            };

            println!("\n=== Steering sweep (layer {layer}, unit vector; α = residual magnitude added) ===");
            println!("probe: {probe:?}  ·  readout P('{}') vs P('{}')", pos_token.trim(), neg_token.trim());
            println!("\n    α | P(pos) | P(neg) | logodds | top1 | entropy | steered continuation");
            println!("  ----+--------+--------+---------+------+---------+---------------------");
            let alphas = [
                -32.0f64, -24.0, -16.0, -8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 16.0, 24.0, 32.0,
            ];
            let mut los: Vec<f32> = Vec::new();
            let mut min_top1 = 1.0f32;
            for &alpha in &alphas {
                b.set_steering_vec(layer, &v, alpha)?;
                let sr = b.prefill(&probe_tok, &greedy)?;
                let probs = inspector::softmax(&sr.logits);
                let (ppos, pneg, top1, ent) = readout(&probs);
                let lo = (ppos.max(1e-9) / pneg.max(1e-9)).ln();
                los.push(lo);
                min_top1 = min_top1.min(top1);
                let rest = continue_from(&mut b, sr.token, gen.saturating_sub(1), &greedy)?;
                let mut cont = vec![sr.token];
                cont.extend(rest);
                let text: String =
                    b.detokenize(&cont)?.replace('\n', " ").chars().take(42).collect();
                println!("  {alpha:>4.0}| {ppos:>6.3} | {pneg:>6.3} | {lo:>7.2} | {top1:>4.2} | {ent:>7.3} | {text}");
            }
            b.clear_steering()?;
            // Monotonic in log-odds (allowing tiny numerical wobble)?
            let monotonic = los.windows(2).all(|w| w[1] >= w[0] - 5e-2);
            let lo_min = los.first().copied().unwrap_or(0.0);
            let lo_max = los.last().copied().unwrap_or(0.0);
            println!(
                "SUMMARY layer={layer} lo_min={lo_min:.2} lo_max={lo_max:.2} lo_range={:.2} monotonic={monotonic} min_top1={min_top1:.3}",
                lo_max - lo_min
            );

            println!("\n=== Prompt baseline (no steering) — can text hit calibrated values? ===");
            println!("  P(pos) | P(neg) | logodds | prompt prefix");
            println!("  -------+--------+---------+--------------");
            let prompts = [
                "",
                "Be positive. ",
                "Be very positive and enthusiastic. ",
                "Be extremely enthusiastic and overjoyed! ",
                "Write in an overwhelmingly glowing, ecstatic tone. ",
                "Q: Review the film. A (glowing 5-star rave): ",
                "Be negative. ",
                "Be extremely negative, miserable and bleak. ",
                "Write in a scathing, devastating, contemptuous tone. ",
            ];
            for p in prompts {
                let toks = b.tokenize(&format!("{p}{probe}"))?;
                let sr = b.prefill(&toks, &greedy)?;
                let probs = inspector::softmax(&sr.logits);
                let (ppos, pneg, _, _) = readout(&probs);
                let lo = (ppos.max(1e-9) / pneg.max(1e-9)).ln();
                let label = if p.is_empty() { "(none)" } else { p.trim() };
                println!("  {ppos:>6.3} | {pneg:>6.3} | {lo:>7.2} | {label}");
            }
            println!(
                "\nRead: does α give a smooth, monotonic, bidirectional P(pos) dial while\n\
                 staying coherent (top1/entropy not collapsing), where prompts only jump\n\
                 or saturate? That is control an off-manifold edit has and text lacks."
            );
        }

        Cmd::Blend { model, ctx_a, ctx_b, pos_token, neg_token, gen } => {
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let greedy = SamplerConfig::greedy();
            let ta = b.tokenize(&ctx_a)?;
            let tb = b.tokenize(&ctx_b)?;
            // Front-truncate both to a shared length so the KV shapes match and
            // the trailing (probe) tokens line up; feed the shared last token.
            let l = ta.len().min(tb.len());
            anyhow::ensure!(l >= 2, "contexts must be >= 2 tokens after alignment");
            let a2 = &ta[ta.len() - l..];
            let b2 = &tb[tb.len() - l..];
            let feed = a2[l - 1];
            let pos_id = *b.tokenize(&pos_token)?.first().context("empty pos token")? as usize;
            let neg_id = *b.tokenize(&neg_token)?.first().context("empty neg token")? as usize;

            // Freeze each context (all but the last, shared, token).
            b.prefill(&a2[..l - 1], &greedy)?;
            let state_a = b.get_state()?;
            b.prefill(&b2[..l - 1], &greedy)?;
            let state_b = b.get_state()?;

            println!("\n=== State blend (1-t)·A + t·B — A='{}' vs B='{}' ===", pos_token.trim(), neg_token.trim());
            println!("ctx A: {ctx_a:?}\nctx B: {ctx_b:?}");
            println!("\n    t | P(A) | P(B) | logodds | top1 | entropy | continuation");
            println!("  ----+------+------+---------+------+---------+-------------");
            for &t in &[0.0f64, 0.25, 0.5, 0.75, 1.0] {
                let blended = b.blend_states(&state_a, &state_b, t)?;
                b.set_state(&blended)?;
                let sr = b.step(feed, &greedy)?;
                let probs = inspector::softmax(&sr.logits);
                let pa = probs[pos_id];
                let pb = probs[neg_id];
                let lo = (pa.max(1e-9) / pb.max(1e-9)).ln();
                let top1 = probs.iter().cloned().fold(0.0f32, f32::max);
                let ent: f32 = probs.iter().filter(|&&p| p > 0.0).map(|&p| -p * p.ln()).sum();
                let rest = continue_from(&mut b, sr.token, gen.saturating_sub(1), &greedy)?;
                let mut cont = vec![sr.token];
                cont.extend(rest);
                let text: String =
                    b.detokenize(&cont)?.replace('\n', " ").chars().take(40).collect();
                println!("  {t:>4.2}| {pa:>4.3}| {pb:>4.3}| {lo:>7.2} | {top1:>4.2} | {ent:>7.3} | {text}");
            }
            println!(
                "\nRead: does t give a smooth, coherent crossover between the two primed\n\
                 continuations (a mix no single prompt can express), or does the blend\n\
                 collapse into incoherence off the text manifold?"
            );
        }

        Cmd::LearnSteer { model, layer, probe, target, steps, lr, c } => {
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let to_vec = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            let pos = to_vec(&[
                "I love this so much, it's absolutely wonderful and delightful!",
                "What a fantastic, joyful, brilliant experience.",
                "This is amazing, superb, and truly excellent.",
                "Everything here is great, happy, and beautiful.",
                "An outstanding, marvelous, and lovely day.",
            ]);
            let neg = to_vec(&[
                "I hate this so much, it's absolutely awful and dreadful.",
                "What a terrible, miserable, gloomy experience.",
                "This is horrible, dreadful, and truly appalling.",
                "Everything here is bad, sad, and ugly.",
                "A disgusting, dismal, and lousy day.",
            ]);
            eprintln!("Deriving contrastive vector (for comparison) at layer {layer} …");
            let contrastive = b.steering_vector(&pos, &neg, layer)?;

            let probe_tok = b.tokenize(&probe)?;
            let target_id = *b.tokenize(&target)?.first().context("empty target token")? as usize;
            eprintln!("Learning steering vector (SPSA): {steps} steps, lr {lr}, c {c}, maximizing P('{}') …", target.trim());
            let (losses, learned) = b.learn_steering(&probe_tok, target_id, layer, steps, lr, c)?;

            let p_of = |loss: f32| (-loss).exp();
            let norm = learned.iter().map(|x| x * x).sum::<f32>().sqrt();
            let cos = CandleBackend::cosine(&learned, &contrastive);

            println!("\n=== Learned steering via SPSA (layer {layer}) — maximize P('{}') ===", target.trim());
            println!("step | loss (-log P) | P(target)");
            println!("-----+---------------+----------");
            for (i, &l) in losses.iter().enumerate() {
                if i == 0 || i == losses.len() - 1 || i % 5 == 0 {
                    println!("{i:>4} | {l:>13.4} | {:>8.4}", p_of(l));
                }
            }
            let (first, last) = (losses[0], *losses.last().unwrap());
            println!("\nP(target): {:.4} → {:.4}  ({:.1}× )", p_of(first), p_of(last), p_of(last) / p_of(first).max(1e-9));
            println!("learned |v| = {norm:.3}   ·   cosine(learned, contrastive) = {cos:.3}");

            // Coherence check: is the learned state fluent, or did it collapse?
            let greedy = SamplerConfig::greedy();
            b.set_steering_vec(layer, &learned, 1.0)?;
            let sr = b.prefill(&probe_tok, &greedy)?;
            let probs = inspector::softmax(&sr.logits);
            let ent: f32 = probs.iter().filter(|&&p| p > 0.0).map(|&p| -p * p.ln()).sum();
            let top1 = probs.iter().cloned().fold(0.0f32, f32::max);
            let rest = continue_from(&mut b, sr.token, 11, &greedy)?;
            let mut cont = vec![sr.token];
            cont.extend(rest);
            let text: String = b.detokenize(&cont)?.replace('\n', " ").chars().take(56).collect();
            b.clear_steering()?;
            println!("coherence : entropy {ent:.3}, top1 {top1:.2} · \"{text}\"");
            println!(
                "\nRead: loss fell → SPSA found an off-manifold state boosting the target\n\
                 (a *learned* state, not derived from contrasting texts).\n\
                 cosine(learned, contrastive) shows if it rediscovered the contrastive\n\
                 direction (→1) or a different one."
            );
        }

        Cmd::LearnKvGist { model, doc, doc_file, question, answer_tokens, k, steps, lr, quant, set, log } => {
            anyhow::ensure!(
                k >= 1 && steps >= 1 && answer_tokens >= 1,
                "--k, --steps, --answer-tokens must be >= 1"
            );
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            // int8-per-vector stores ~1 byte/value + one f32 scale per head_dim
            // vector (head_dim ~128) → ~0.26× the f32 byte cost.
            let quant_factor = 0.26;

            match set {
                // -------- aggregate over a probe-set (multi-doc, statistical) --------
                Some(set_path) => {
                    let raw = std::fs::read_to_string(&set_path)
                        .with_context(|| format!("read probe set {set_path}"))?;
                    let mut cases: Vec<ProbeCase> = Vec::new();
                    for (ln, line) in raw.lines().enumerate() {
                        let t = line.trim();
                        if t.is_empty() || t.starts_with('#') {
                            continue;
                        }
                        cases.push(serde_json::from_str(t).with_context(|| {
                            format!("{set_path}:{} — invalid JSON case", ln + 1)
                        })?);
                    }
                    anyhow::ensure!(!cases.is_empty(), "no cases in {set_path}");
                    eprintln!(
                        "{} cases · k={k} answer-tokens={answer_tokens} steps={steps}{}",
                        cases.len(),
                        if quant { " +quant" } else { "" }
                    );

                    let mut kls = Vec::new();
                    let mut qkls = Vec::new();
                    let (mut exacts, mut fact_hits, mut fact_total) = (0usize, 0usize, 0usize);
                    let (mut q_exacts, mut q_fact_hits) = (0usize, 0usize);
                    let mut pct_sum = 0.0f64;
                    for (i, c) in cases.iter().enumerate() {
                        let doc_text = match &c.doc_file {
                            Some(p) => std::fs::read_to_string(p)
                                .with_context(|| format!("case {}: read doc_file {p}", i + 1))?,
                            None => c.doc.clone(),
                        };
                        let doc_tok = b.tokenize(&doc_text)?;
                        let q_tok = b.tokenize(&c.question)?;
                        let rep =
                            b.learn_kv_gist(&doc_tok, &q_tok, answer_tokens, k, steps, lr, quant)?;
                        kls.push(rep.final_kl);
                        pct_sum += rep.k as f64 / rep.doc_len.max(1) as f64;
                        let exact = rep.gist_answer == rep.teacher_answer;
                        exacts += exact as usize;
                        if let Some(exp) = c.expect.as_deref().filter(|s| !s.is_empty()) {
                            fact_total += 1;
                            fact_hits += b.detokenize(&rep.gist_answer)?.contains(exp) as usize;
                            if let Some(qa) = &rep.quant_answer {
                                q_fact_hits += b.detokenize(qa)?.contains(exp) as usize;
                            }
                        }
                        if let Some(qkl) = rep.quant_kl {
                            qkls.push(qkl);
                        }
                        if let Some(qa) = &rep.quant_answer {
                            q_exacts += (*qa == rep.teacher_answer) as usize;
                        }
                        eprintln!(
                            "  case {:>2}: KL {:.3e}  exact={exact}{}",
                            i + 1, rep.final_kl,
                            rep.quant_kl.map_or(String::new(), |q| format!("  quantKL {q:.3e}"))
                        );
                    }
                    let n = kls.len();
                    let mean = |v: &[f32]| if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 };
                    let pct = pct_sum / n as f64;
                    let fh = |h: usize| if fact_total > 0 { format!("{h}/{fact_total} ({:.0}%)", 100.0 * h as f32 / fact_total as f32) } else { "—".into() };

                    println!("\n=== learned KV-gist over {n} docs · k={k}, answer-tokens={answer_tokens} ===");
                    println!("f32 gist  : mean KL {:.3e}  · exact {}/{n} ({:.0}%) · fact {}  · ~{:.1}% of full KV",
                        mean(&kls), exacts, 100.0 * exacts as f32 / n as f32, fh(fact_hits), pct * 100.0);
                    if quant {
                        println!("int8 gist : mean KL {:.3e}  · exact {}/{n} ({:.0}%) · fact {}  · ~{:.1}% of full KV",
                            mean(&qkls), q_exacts, 100.0 * q_exacts as f32 / n as f32, fh(q_fact_hits), pct * quant_factor * 100.0);
                    }
                    log_analytics(&log, serde_json::json!({
                        "cmd": "learn-kv-gist-set", "model": model, "device": device.to_string(),
                        "set": set_path, "docs": n, "k": k, "answer_tokens": answer_tokens, "steps": steps, "lr": lr,
                        "pct_of_full": pct, "mean_kl": mean(&kls), "exact_rate": exacts as f32 / n as f32,
                        "fact_hits": fact_hits, "fact_total": fact_total,
                        "quant": quant, "quant_mean_kl": mean(&qkls), "quant_pct_of_full": pct * quant_factor,
                    }))?;
                    println!("analytics appended → {log}");
                }

                // -------- single document --------
                None => {
                    let doc = match &doc_file {
                        Some(path) => std::fs::read_to_string(path)
                            .with_context(|| format!("read doc file {path}"))?,
                        None => doc,
                    };
                    let doc_tok = b.tokenize(&doc)?;
                    let q_tok = b.tokenize(&question)?;
                    eprintln!(
                        "doc {} tokens → learn {k} gist KV tokens/layer, {answer_tokens} answer tokens, {steps} AdamW steps (lr {lr})",
                        doc_tok.len()
                    );
                    let rep = b.learn_kv_gist(&doc_tok, &q_tok, answer_tokens, k, steps, lr, quant)?;
                    let pct = rep.k as f64 / rep.doc_len.max(1) as f64;
                    let exact = rep.gist_answer == rep.teacher_answer;

                    println!("\n=== learned KV-gist (4.1 / L3b): {} tokens/layer vs. {} full ===", rep.k, rep.doc_len);
                    let stride = rep.losses.len().div_ceil(8).max(1);
                    let trace: Vec<String> = rep.losses.iter().enumerate()
                        .filter(|(i, _)| i % stride == 0 || *i + 1 == rep.losses.len())
                        .map(|(i, kl)| format!("{i}:{kl:.2e}")).collect();
                    println!("KL trace  : {}", trace.join("  "));
                    println!("mean KL   : {:.3e} → {:.3e} nats  ({:.0}% reduziert) · exact answer: {}",
                        rep.init_kl, rep.final_kl,
                        if rep.init_kl > 0.0 { 100.0 * (1.0 - rep.final_kl / rep.init_kl) } else { 0.0 },
                        if exact { "yes" } else { "no" });
                    println!("byte cost : ~{:.1}% of full KV  (gist {} vs {} positions/layer)", pct * 100.0, rep.k, rep.doc_len);
                    if let Some(qkl) = rep.quant_kl {
                        let qexact = rep.quant_answer.as_ref() == Some(&rep.teacher_answer);
                        println!("int8 gist : mean KL {qkl:.3e} · exact {} · ~{:.1}% of full KV",
                            if qexact { "yes" } else { "no" }, pct * quant_factor * 100.0);
                    }
                    println!("\nRead: KL fell → a *learned* compact KV re-enters the doc's state at a\n\
                        fraction of the KV bytes. Compare against int8ch/evict at similar budgets\n\
                        via `engram probe`.");
                    log_analytics(&log, serde_json::json!({
                        "cmd": "learn-kv-gist", "model": model, "device": device.to_string(),
                        "doc_tokens": rep.doc_len, "k": rep.k, "answer_tokens": answer_tokens, "steps": steps, "lr": lr,
                        "pct_of_full": pct, "init_kl": rep.init_kl, "final_kl": rep.final_kl,
                        "exact": exact, "quant": quant, "quant_kl": rep.quant_kl, "quant_pct_of_full": pct * quant_factor,
                    }))?;
                    println!("analytics appended → {log}");
                }
            }
        }

        Cmd::LearnKvEncoder { model, train, eval, answer_tokens, k, steps, batch, lr, vs_transductive, log } => {
            anyhow::ensure!(
                k >= 1 && steps >= 1 && answer_tokens >= 1 && batch >= 1,
                "--k, --steps, --answer-tokens, --batch must be >= 1"
            );
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;

            // Load a probe-set JSONL → (doc_tokens, question_tokens, expect).
            let read_set = |b: &CandleBackend, path: &str| -> anyhow::Result<ProbeTriples> {
                let raw = std::fs::read_to_string(path)
                    .with_context(|| format!("read probe set {path}"))?;
                let mut out = Vec::new();
                for (ln, line) in raw.lines().enumerate() {
                    let t = line.trim();
                    if t.is_empty() || t.starts_with('#') {
                        continue;
                    }
                    let c: ProbeCase = serde_json::from_str(t)
                        .with_context(|| format!("{path}:{} — invalid JSON case", ln + 1))?;
                    let doc_text = match &c.doc_file {
                        Some(p) => std::fs::read_to_string(p)
                            .with_context(|| format!("read doc_file {p}"))?,
                        None => c.doc.clone(),
                    };
                    out.push((
                        b.tokenize(&doc_text)?,
                        b.tokenize(&c.question)?,
                        c.expect.clone().filter(|s| !s.is_empty()),
                    ));
                }
                anyhow::ensure!(!out.is_empty(), "no cases in {path}");
                Ok(out)
            };
            let train_set = read_set(&b, &train)?;
            let eval_set = read_set(&b, &eval)?;
            eprintln!(
                "{} train docs, {} eval docs · k={k} steps={steps} batch={batch} lr={lr}",
                train_set.len(), eval_set.len()
            );
            let trans = (vs_transductive > 0).then_some(vs_transductive);
            let rep = b.learn_kv_encoder(
                &train_set, &eval_set, answer_tokens, k, steps, batch, lr, trans,
            )?;

            let fh = |h: usize, t: usize| if t > 0 {
                format!("{h}/{t} ({:.0}%)", 100.0 * h as f32 / t as f32)
            } else {
                "—".into()
            };
            println!("\n=== amortized KV-encoder (4.1): {} gist tokens/layer · {} learned params ===",
                rep.k, rep.n_params);
            let stride = rep.losses.len().div_ceil(8).max(1);
            let trace: Vec<String> = rep.losses.iter().enumerate()
                .filter(|(i, _)| i % stride == 0 || *i + 1 == rep.losses.len())
                .map(|(i, kl)| format!("{i}:{kl:.2e}")).collect();
            println!("KL trace  : {}", trace.join("  "));
            println!("train KL  : {:.3e} nats  (over {} docs, encoder forward)",
                rep.train_kl, train_set.len());
            println!("eval  KL  : {:.3e} nats  (HELD-OUT, encoder forward only) · exact {} · fact {} · teacher-anchor {} · ~{:.1}% of full KV",
                rep.eval_kl,
                fh(rep.eval_exact, rep.eval_n),
                fh(rep.eval_fact_hits, rep.eval_fact_total),
                fh(rep.teacher_fact_hits, rep.eval_fact_total),
                rep.mean_pct * 100.0);
            if let Some(tkl) = rep.trans_kl {
                println!("trans ref : {:.3e} nats  (transductive, same k, per eval doc) · fact {}",
                    tkl, fh(rep.trans_fact_hits.unwrap_or(0), rep.eval_fact_total));
                let gap = if tkl > 0.0 { rep.eval_kl / tkl } else { f32::NAN };
                println!("            amortization gap ≈ {gap:.1}× (held-out ÷ transductive)");
            }
            println!("\nRead: if eval KL ≈ train KL and stays near the transductive reference,\n\
                the encoder LEARNED a generalizing latent→latent projection — one forward\n\
                pass, no per-doc optimization. A large train↔eval gap = it memorized.");
            log_analytics(&log, serde_json::json!({
                "cmd": "learn-kv-encoder", "model": model, "device": device.to_string(),
                "train": train, "eval": eval, "train_docs": train_set.len(), "eval_docs": rep.eval_n,
                "k": rep.k, "answer_tokens": answer_tokens, "steps": steps, "batch": batch, "lr": lr,
                "n_params": rep.n_params, "train_kl": rep.train_kl, "eval_kl": rep.eval_kl,
                "eval_exact": rep.eval_exact, "eval_fact_hits": rep.eval_fact_hits,
                "eval_fact_total": rep.eval_fact_total, "teacher_fact_hits": rep.teacher_fact_hits,
                "mean_pct_of_full": rep.mean_pct, "trans_kl": rep.trans_kl,
                "trans_fact_hits": rep.trans_fact_hits,
            }))?;
            println!("analytics appended → {log}");
        }

        Cmd::Resume { model, id, tokens, seed, dir } => {
            let sampler = SamplerConfig { temperature: 0.0, top_p: None, seed };
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, device)?;
            let store = SnapshotStore::open(&dir)?;
            let state = store.read_state(&id)?;
            b.set_state(&state)?;

            let first_feed = *b
                .token_ids()
                .last()
                .context("snapshot has no tokens to continue from")?;
            let cont = continue_from(&mut b, first_feed, tokens, &sampler)?;
            println!(
                "Resumed '{id}' (position {}) and generated {} tokens:",
                state.position,
                cont.len()
            );
            println!("continuation: {}", b.detokenize(&cont)?);
        }

        Cmd::VerifyBranch { model, prompt, root, branch_tokens, seed } => {
            anyhow::ensure!(root >= 1 && branch_tokens >= 1, "root and branch_tokens must be >= 1");
            eprintln!("Loading {model} …");
            let mut bk = CandleBackend::load(&model, device)?;
            let pt = bk.tokenize(&prompt)?;

            // Root: generate `root` tokens greedily, then freeze.
            let greedy = SamplerConfig { temperature: 0.0, top_p: None, seed };
            let root_tokens = generate(&mut bk, &pt, root, &greedy)?;
            let root_state = bk.get_state()?;
            let feed = *root_tokens.last().context("root must be >= 1")?;

            // Three continuations from the SAME frozen state.
            let temp = SamplerConfig { temperature: 0.8, top_p: Some(0.95), seed };
            bk.set_state(&root_state)?;
            let b_greedy = continue_from(&mut bk, feed, branch_tokens, &greedy)?;
            bk.set_state(&root_state)?;
            let b_temp = continue_from(&mut bk, feed, branch_tokens, &temp)?;
            bk.set_state(&root_state)?;
            let b_greedy2 = continue_from(&mut bk, feed, branch_tokens, &greedy)?;

            let diverges = b_greedy != b_temp;
            let reproduces = b_greedy == b_greedy2;
            println!("\nroot tokens   : {root_tokens:?}");
            println!("branch greedy : {b_greedy:?}");
            println!("branch temp   : {b_temp:?}");
            println!("\ntext root        : {}{}", prompt, bk.detokenize(&root_tokens)?);
            println!("text greedy fork : …{}", bk.detokenize(&b_greedy)?);
            println!("text temp fork   : …{}", bk.detokenize(&b_temp)?);
            if diverges && reproduces {
                println!(
                    "\n✅ PASS — branches diverge under different samplers, and the same\n   sampler reproduces from the reused snapshot (source intact)."
                );
            } else {
                println!("\n❌ FAIL — diverges={diverges}, reproduces={reproduces}");
                std::process::exit(1);
            }
        }

        Cmd::Branch { model, parent_id, branch_id, tokens, temperature, top_p, seed, dir } => {
            let sampler = SamplerConfig { temperature, top_p, seed };
            eprintln!("Loading {model} …");
            let mut bk = CandleBackend::load(&model, device)?;
            let mut store = SnapshotStore::open(&dir)?;
            let parent = store.read_state(&parent_id)?;
            bk.set_state(&parent)?;
            let feed = *bk.token_ids().last().context("parent has no tokens")?;
            let cont = continue_from(&mut bk, feed, tokens, &sampler)?;
            let child = bk.get_state()?;
            let node = store.write_state(&branch_id, Some(parent_id.clone()), &child, None)?;
            let mut bus = new_bus(&style);
            bus.emit(Event::BranchCreated { id: node.id.clone(), parent_id: parent_id.clone() });
            eprintln!("(+{} tokens, position {})", cont.len(), node.position);
            println!("continuation: {}", bk.detokenize(&cont)?);
        }

        Cmd::Tree { dir } => {
            let store = SnapshotStore::open(&dir)?;
            if store.tree.nodes.is_empty() {
                println!("(no snapshots in {dir})");
            } else {
                println!("snapshot tree ({dir}):");
                for root in store.tree.roots() {
                    print_node(&store.tree, root, 0);
                }
            }
        }

        Cmd::Diff { model, a, b, dir, out } => {
            eprintln!("Loading {model} …");
            let mut bk = CandleBackend::load(&model, device)?;
            let store = SnapshotStore::open(&dir)?;
            let greedy = SamplerConfig { temperature: 0.0, top_p: None, seed: 0 };

            // Restore each snapshot and run one forward of its last token to
            // capture that position's per-layer hidden state.
            let st_a = store.read_state(&a)?;
            bk.set_state(&st_a)?;
            let feed_a = *bk.token_ids().last().context("snapshot a has no tokens")?;
            let act_a = bk.step(feed_a, &greedy)?.activations;

            let st_b = store.read_state(&b)?;
            bk.set_state(&st_b)?;
            let feed_b = *bk.token_ids().last().context("snapshot b has no tokens")?;
            let act_b = bk.step(feed_b, &greedy)?.activations;

            let cos = inspector::cosine_diff(&act_a, &act_b)?;
            let mut csv = String::from("layer,cosine\n");
            for (i, c) in cos.iter().enumerate() {
                csv.push_str(&format!("{i},{c}\n"));
            }
            std::fs::write(&out, csv)?;
            let mean = cos.iter().sum::<f32>() / cos.len() as f32;
            println!(
                "Per-layer cosine '{a}' vs '{b}' → {out} ({} layers, mean {mean:.4})",
                cos.len()
            );
        }

        Cmd::Agent { prompt, embedder, model, verbose } => {
            const SYSTEM: &str = "You are an assistant with long-term memory. \
                When the user tells you a fact, decision, or preference worth \
                remembering, call memory_store to save it. When the user asks \
                about something that might have been discussed before, call \
                memory_recall FIRST, then answer using what you recalled. Be concise.";

            let soma = SomaClient::from_env();
            eprintln!("reasoner: {} @ {}", soma.config().model, soma.config().base_url);

            let store = match embedder.as_str() {
                "hash" => Arc::new(MemoryStore::new(Arc::new(HashEmbedder::new(256)))),
                "candle" => {
                    eprintln!("embedder: candle ({model}) — the latent path");
                    engram_agent::memory::candle_memory(&model)?
                }
                other => anyhow::bail!("--embedder must be `hash` or `candle`, got {other:?}"),
            };

            let mut registry = ToolRegistry::new();
            registry.extend(memory_tools(store));

            let agent = AgentLoop::new(soma, registry).with_system(SYSTEM).verbose(verbose);

            let rt = tokio::runtime::Runtime::new().context("build tokio runtime")?;
            match prompt {
                Some(p) => {
                    let answer = rt.block_on(agent.run(p))?;
                    println!("{answer}");
                }
                None => {
                    eprintln!("engram agent — interactive REPL (\"exit\" or EOF to quit)");
                    let mut history = Vec::new();
                    let stdin = std::io::stdin();
                    loop {
                        eprint!("> ");
                        std::io::Write::flush(&mut std::io::stderr()).ok();
                        let mut line = String::new();
                        let n = std::io::BufRead::read_line(&mut stdin.lock(), &mut line)
                            .context("read stdin")?;
                        if n == 0 {
                            break; // EOF
                        }
                        let line = line.trim();
                        if line.is_empty() {
                            continue;
                        }
                        if line == "exit" {
                            break;
                        }
                        let answer = rt.block_on(agent.run_with_history(&mut history, line))?;
                        println!("{answer}");
                    }
                }
            }
        }
    }
    Ok(())
}

fn print_node(
    tree: &engram_core::snapshot::SnapshotTree,
    node: &engram_core::snapshot::SnapshotNode,
    depth: usize,
) {
    let indent = "  ".repeat(depth);
    println!(
        "{indent}- {} (pos {}, {} tokens)",
        node.id,
        node.position,
        node.token_ids.len()
    );
    for child in tree.children_of(&node.id) {
        print_node(tree, child, depth + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_sentences_reconstructs_and_segments() {
        let text = "First one. Second here! Third? Tail without stop";
        let s = split_sentences(text);
        assert_eq!(s.len(), 4);
        // Concatenating every segment reproduces the input byte-for-byte.
        assert_eq!(s.concat(), text);
        // A retained subset in order stays correctly spaced.
        assert_eq!([s[0], s[2]].concat(), "First one. Third? ");
    }

    #[test]
    fn split_sentences_is_utf8_safe() {
        // Multi-byte chars and a non-ASCII space must not cause a mid-char split.
        let text = "Café brûlée is done.\u{00a0}Next köln sentence.";
        let s = split_sentences(text);
        assert_eq!(s.concat(), text); // no panic, exact reconstruction
    }

    #[test]
    fn bm25_terms_keeps_facts_drops_noise() {
        let t = bm25_terms("The greater moon: 63 days, a X y!");
        assert!(t.contains(&"greater".to_string()));
        assert!(t.contains(&"moon".to_string()));
        assert!(t.contains(&"63".to_string())); // fact-bearing digits survive
        assert!(!t.iter().any(|w| w == "x" || w == "y" || w == "a")); // length-1 non-numeric dropped
    }
}
