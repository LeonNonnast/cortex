//! engram CLI — the first Flight Deck frontend.
//!
//! Slice 0: `run` loads a model, generates deterministically, and exports the
//! per-layer L2 norm of the final token's hidden states.

use anyhow::Result;
use clap::{Parser, Subcommand};
use engram_backend_candle::CandleBackend;
use engram_core::backend::Device;
use engram_core::{inspector, Controller, Event, Observer, SamplerConfig};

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
            // ActivationCaptured is high-volume; the run summary exports it instead.
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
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
    }
    Ok(())
}
