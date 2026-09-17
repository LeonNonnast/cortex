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
Flight Deck (CLI / TUI / Web / MCP)  ← austauschbare Beobachter
        │  engram-Protokoll (Tap): serde events
engram-core                          ← orchestration, state, snapshot tree, inspector
        │  Backend trait (activations cross as plain f32 vectors)
engram-backend-candle                ← vendored + instrumented Qwen2 forward
        │
       LLM
```

Orthogonal dazu die Agent-/Memory-Achse (nutzt den candle-Backend für latentes
Gedächtnis, ein externes Serving-Engine zum Schlussfolgern):

```
engram-agent  (AgentLoop + memory tools)   ← reason → tool call → dispatch → feed back
      ├─ engram-soma (Reasoner) ─────────→ external OpenAI-compatible engine (Ollama/vLLM)
      └─ latent-memory scratchpad ───────→ engram-backend-candle (KV store / recall)
```

- **`crates/engram-core`** — backend-agnostic spine (no inference engine dependency).
- **`crates/engram-backend-candle`** — first adapter; captures per-layer hidden states.
- **`crates/engram-cli`** — first Flight Deck (`engram` binary).
- **`crates/engram-tui`** — second Flight Deck: an interactive ratatui steering
  dial (`engram-tui` binary), built entirely on the public backend API.
- **`crates/engram-deck`** — the shared Flight Deck engine: the Tap surface
  (snapshot/branch/resume/tree/diff/probe/run) as transport-agnostic `Tools` over
  one reused backend. The MCP and Web decks are just transports around it.
- **`crates/engram-mcp`** — third Flight Deck: an MCP server (`engram-mcp` binary,
  JSON-RPC 2.0 over stdio) exposing the `engram-deck` tools. No model code — loads
  the model once, reusing it across calls (compute amortization).
- **`crates/engram-web`** — fourth Flight Deck: a hand-rolled HTTP server
  (`engram-web` binary) serving a self-contained browser UI (snapshot tree, run +
  L2-norm bars, resume/branch, diff heatmap, probe) over the same `engram-deck`
  engine. Differs from the MCP deck only in transport.

### Agent / memory axis (orthogonal to the Flight Decks)

- **`crates/engram-soma`** — the "soma" reasoner: an OpenAI-compatible chat client
  (Ollama today, vLLM on bigger hardware) behind a transport-agnostic `Reasoner`
  trait. Deliberately **not** an engram `Backend` — a serving engine can't expose an
  opaque KV snapshot, so true latent snapshot/branch/gist stays in
  `engram-backend-candle`.
- **`crates/engram-agent`** — the orchestrator: an `AgentLoop` drives the soma
  reasoner with a typed `ToolRegistry` (reason → tool call → dispatch → feed back).
  The memory tools back onto candle as a **latent-memory scratchpad** (`store`
  prefills content and keeps the KV trace; `recall` does embedding top-k). Injection
  is layered — an `EmbeddingRouter` (cosine threshold), `LlmRouter` (Adaptive-RAG
  classification) and `UncertaintyRouter` (SeaKR/INSIDE-style, candle's own
  next-token entropy / EigenScore) composed via `LayeredRouter` — with combined
  cosine×uncertainty selection scoring.

## Status

- **Slice 0 ✅** — load model, deterministic generation, per-layer L2-norm export.
- **Slice 1 ✅** — snapshot/restore; bit-exact resume (greedy **and** temperature>0).
- **Slice 2 ✅** — branching: divergent continuations from one reused snapshot.
- **Slice 3 ✅** — tap protocol: CLI is a pure event consumer (`--events pretty|json|off`);
  `diff` shows per-layer cosine between two snapshots' latent state.
- **CUDA ✅** — optional GPU backend (`--features cuda`, `--device cuda`).
- **TUI ✅** — second Flight Deck: interactive steering dial (`engram-tui`), the
  L1 sweep made live (←/→ = α; watch P(pos)/P(neg) and coherence move).
- **MCP ✅** — third Flight Deck (Roadmap 5.1): `engram-mcp` exposes the Tap surface
  as MCP tools over stdio; reads the same on-disk snapshots the CLI writes.
- **Web ✅** — fourth Flight Deck: `engram-web` serves a browser UI over the shared
  `engram-deck` engine (HTTP transport); all four decks interoperate via one
  on-disk snapshot format. Layer split proved four times over.
- **Amortized KV-encoder ✅** (Roadmap 4.1) — one small cross-attention encoder
  projects a doc's full KV into `k` gist tokens in a single forward pass; trains on
  one probe set and generalizes to held-out docs (`engram learn-kv-encoder`).
- **Soma + Agent ✅** — `engram-soma` (OpenAI-compatible reasoner) driven by
  `engram-agent`'s tool loop with a candle-backed latent-memory scratchpad and
  layered memory injection (embedding / LLM / uncertainty routers). Exposed as
  `engram agent`.
- MVP complete. Backlog: MCP HTTP/SSE transport, heatmap viz.

## Quickstart

```bash
# Rust toolchain required (CPU backend; CUDA optional, see SPEC §8)
cargo build -p engram-cli

# Generate 8 tokens greedily and export per-layer activation norms:
./target/debug/engram run \
  --prompt "The capital of France is" \
  --tokens 8 --seed 42 --out out/norms.csv

# Bit-exact snapshot/restore (Slice 1):
./target/debug/engram verify-resume --tokens 10 --at 5 --temperature 0.8 --top-p 0.95

# Branching — one snapshot, divergent continuations (Slice 2):
./target/debug/engram verify-branch --root 5 --branch-tokens 12

# Persist/continue on disk: snapshot → branch → tree
./target/debug/engram snapshot --id root --tokens 5
./target/debug/engram branch --parent-id root --branch-id alt --temperature 0.9 --tokens 8
./target/debug/engram tree

# Research CLI: aggregate fidelity over a probe set; correlate latent vs output
./target/debug/engram probe-set --set data/probes/starter.jsonl --compress int8ch
./target/debug/engram geom   # per-layer divergence vs output KL, Pearson r
./target/debug/engram probe --compress "h2o:20:2+int8ch"   # composed transforms

# Learned KV-gist (Roadmap 4.1): trim k gist KV tokens/layer to the full-KV
# distribution (probe-KL as training loss). At ~7% of the KV, matches int8ch.
./target/debug/engram learn-kv-gist --k 8 --steps 80

# Amortized KV-encoder (Roadmap 4.1): train ONE cross-attention encoder that
# projects a doc's full KV into k gist tokens, then apply it to held-out docs.
# Reports train vs. held-out KL — does latent→latent projection generalize?
./target/debug/engram learn-kv-encoder --k 8 --steps 300
```

Soma agent loop (`engram-soma` reasoner + `engram-agent` latent memory tools).
Single-shot with `--prompt`, or an interactive REPL when omitted. Needs an
OpenAI-compatible endpoint (Ollama by default); `--embedder candle` uses the
latent embedder instead of the instant non-semantic `hash` default:

```bash
./target/debug/engram agent --prompt "Remember my name is Leon, then greet me."
./target/debug/engram agent --embedder candle --verbose   # interactive REPL, logs tool calls
```

Interactive steering dial (second Flight Deck):

```bash
cargo build -p engram-tui
./target/debug/engram-tui              # ←/→ move α; watch P(pos)/P(neg) live
./target/debug/engram-tui --once --alpha -16   # headless single readout
```

MCP server (third Flight Deck — Roadmap 5.1): speaks JSON-RPC 2.0 over stdio and
exposes the Tap surface as tools. Point any MCP client at the binary:

```bash
cargo build -p engram-mcp
# --model / --device / --dir configurable (or ENGRAM_MODEL / ENGRAM_DEVICE / ENGRAM_SNAPSHOT_DIR)
./target/debug/engram-mcp --device cpu

# Drive it by hand — initialize, list tools, resume a CLI-written snapshot:
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"resume","arguments":{"id":"root","tokens":8}}}' \
  | ./target/debug/engram-mcp
```

Web server (fourth Flight Deck): a browser UI over the same engine (HTTP).

```bash
cargo build -p engram-web
./target/debug/engram-web --port 8777   # then open http://127.0.0.1:8777
# JSON API (same tools): GET /tools, POST /call {"name":..,"arguments":{..}}
curl -s -X POST http://127.0.0.1:8777/call -d '{"name":"tree","arguments":{}}'
```

GPU (requires the CUDA toolkit; see SPEC §8):

```bash
cargo build -p engram-cli --features cuda
LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64 ./target/debug/engram run --device cuda --tokens 8
```

First run downloads ~3 GB (`Qwen/Qwen2.5-1.5B-Instruct`) into the HF cache. CPU loads in F32,
GPU in BF16. Build optimizes dependencies even in dev (`[profile.dev.package."*"] opt-level = 3`)
so CPU inference is usable.

## Design choices

- **candle, not llama.cpp bindings** — per-layer activations need control over the forward
  pass; we vendor `qwen2.rs` and capture each decoder layer's output.
- **No candle-transformers dependency** — sampling (greedy + seeded temperature/top-p) is
  implemented in-crate.
- **Snapshots = a branch tree** — `{id, parent_id, token_ids, position, kv, rng_seed}`;
  sampler config is part of the *continuation request*, not the snapshot (enables what-if branching).
