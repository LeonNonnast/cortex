# engram

A research runtime that **captures, stores, restores and deeply inspects the latent
runtime state of a local LLM** — so a model can "communicate with its future self" across
time via stored latent state instead of re-feeding text.

> Lives in the `cortex` repo (an engram is the physical memory trace in the cortex).
> Crates are named `engram-*`. See [`SPEC.md`](./SPEC.md) and [`BUILD-PLAN.md`](./BUILD-PLAN.md).

## Why

"Latent communication" here means **communication over time**: the snapshot *is* the
medium. The headline goals are **branching** from a frozen state and **deep per-layer
activation inspection** — which is why the backend owns the model forward pass (vendored
Qwen2 on [candle](https://github.com/huggingface/candle)) rather than using a black box.

## Architecture (three layers — Wireshark/DevTools model)

```
Flight Deck (CLI / Web / MCP)        ← austauschbare Beobachter
        │  engram-Protokoll (Tap): serde events
engram-core                          ← orchestration, state, snapshot tree, inspector
        │  Backend trait (activations cross as plain f32 vectors)
engram-backend-candle                ← vendored + instrumented Qwen2 forward
        │
       LLM
```

- **`crates/engram-core`** — backend-agnostic spine (no inference engine dependency).
- **`crates/engram-backend-candle`** — first adapter; captures per-layer hidden states.
- **`crates/engram-cli`** — first Flight Deck (`engram` binary).

## Status

- **Slice 0 ✅** — load model, deterministic generation, per-layer L2-norm export.
- Slice 1 (snapshot/restore), Slice 2 (branching), Slice 3 (tap protocol + CLI) — next.

## Quickstart

```bash
# Rust toolchain required (CPU backend; CUDA optional, see SPEC §8)
cargo build -p engram-cli

# Generate 8 tokens greedily and export per-layer activation norms:
./target/debug/engram run \
  --prompt "The capital of France is" \
  --tokens 8 --seed 42 --out out/norms.csv

# Output: "...Paris. The capital of France is also"
# out/norms.csv → L2 norm of the hidden state at each of the 29 captured layers.
```

First run downloads ~3 GB (`Qwen/Qwen2.5-1.5B-Instruct`) into the HF cache. Weights load
in F32 (CPU-safe); inference is dominated by weight load. Build optimizes dependencies even
in dev (`[profile.dev.package."*"] opt-level = 3`) so CPU inference is usable.

## Design choices

- **candle, not llama.cpp bindings** — per-layer activations need control over the forward
  pass; we vendor `qwen2.rs` and capture each decoder layer's output.
- **No candle-transformers dependency** — sampling (greedy + seeded temperature/top-p) is
  implemented in-crate.
- **Snapshots = a branch tree** — `{id, parent_id, token_ids, position, kv, rng_seed}`;
  sampler config is part of the *continuation request*, not the snapshot (enables what-if branching).
