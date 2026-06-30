//! engram CLI — the first Flight Deck frontend.
//!
//! - `run`           — generate + export per-layer activation norms (Slice 0)
//! - `verify-resume` — bit-exact snapshot/restore acceptance test (Slice 1)
//! - `snapshot`      — generate K tokens, freeze state to disk (Slice 1)
//! - `resume`        — restore a snapshot and continue generating (Slice 1)

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use engram_backend_candle::CandleBackend;
use engram_core::backend::Device;
use engram_core::state::SnapshotStore;
use engram_core::{inspector, Backend, Controller, Event, Observer, SamplerConfig};

#[derive(Parser)]
#[command(name = "engram", about = "Latent-state snapshot runtime (Flight Deck CLI)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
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
        #[arg(long, default_value_t = 42)]
        seed: u64,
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
}

/// A Flight Deck that simply prints the engram event stream.
struct CliObserver;

impl Observer for CliObserver {
    fn on_event(&mut self, event: &Event) {
        match event {
            Event::ModelLoaded { model_id, device, num_layers } => {
                println!("[loaded] {model_id} on {device} — {num_layers} captured layers");
            }
            Event::TokenGenerated { position, token, text } => {
                println!("[tok @{position}] id={token} {text:?}");
            }
            _ => {}
        }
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

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Run { model, prompt, tokens, temperature, top_p, seed, out } => {
            eprintln!("Loading {model} (first run downloads ~3 GB) …");
            let backend = CandleBackend::load(&model, Device::Cpu)?;
            let mut ctrl = Controller::new(backend);
            ctrl.bus.subscribe(Box::new(CliObserver));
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

        Cmd::VerifyResume { model, prompt, tokens, at, seed } => {
            anyhow::ensure!(at >= 1 && at < tokens, "need 1 <= --at < --tokens");
            let sampler = SamplerConfig { temperature: 0.0, top_p: None, seed };

            eprintln!("Run A (uninterrupted) — loading {model} …");
            let mut a = CandleBackend::load(&model, Device::Cpu)?;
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
            let mut b = CandleBackend::load(&model, Device::Cpu)?;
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
            let mut b = CandleBackend::load(&model, Device::Cpu)?;
            let pt = b.tokenize(&prompt)?;
            let gen = generate(&mut b, &pt, tokens, &sampler)?;
            let state = b.get_state()?;

            let mut store = SnapshotStore::open(&dir)?;
            let node = store.write_state(&id, None, &state, Some(prompt.clone()))?;
            println!(
                "Snapshot '{}' saved to {dir} — {} tokens, position {}, kv {} bytes",
                node.id,
                gen.len(),
                node.position,
                state.kv_blob.len()
            );
            println!("text so far: {}{}", prompt, b.detokenize(&gen)?);
        }

        Cmd::Resume { model, id, tokens, seed, dir } => {
            let sampler = SamplerConfig { temperature: 0.0, top_p: None, seed };
            eprintln!("Loading {model} …");
            let mut b = CandleBackend::load(&model, Device::Cpu)?;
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
    }
    Ok(())
}
