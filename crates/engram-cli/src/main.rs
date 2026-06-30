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
    /// Inference device: `cpu`, `cuda` (= cuda:0), or `cuda:N`.
    /// CUDA requires building with `--features cuda`.
    #[arg(long, global = true, default_value = "cpu")]
    device: String,
    #[command(subcommand)]
    cmd: Cmd,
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
    let cli = Cli::parse();
    let device = parse_device(&cli.device)?;
    match cli.cmd {
        Cmd::Run { model, prompt, tokens, temperature, top_p, seed, out } => {
            eprintln!("Loading {model} (first run downloads ~3 GB) …");
            let backend = CandleBackend::load(&model, device)?;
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
            println!(
                "Branch '{}' (child of '{}') — +{} tokens, position {}",
                node.id,
                parent_id,
                cont.len(),
                node.position
            );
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
