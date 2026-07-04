# Implementierungsplan: `soma` (vLLM-Reasoner) + Agent-Loop mit Latent-Memory

> Status: Entwurf · Stand 2026-07-04
> Kontext: cortex (Rust-Workspace) · engram = Snapshot-/Latent-Engine (candle) · Ziel = großer lokaler Reasoner (vLLM/CUDA) für Agenten/Tool-Use, nativ integriert, vision-treu.

---

## 0. These in einem Absatz

cortex bekommt **zwei Hemisphären**: `soma` = der Reasoner auf einer OpenAI-kompatiblen lokalen Engine (Generierung, Tool-Calling, Structured Output) — produktiv nutzbar *jetzt*; `engram`/candle = die vollständig introspektierbare Latent-Engine (opaker KV-Snapshot, Branch, Blend, Steer, KV-Gist) — die *einzige* Stelle, an der die Vision „latenten Zustand statt Text übertragen" real ist. Ein Orchestrator (`engram-agent`) verbindet beide; `memory.rs` hält durables **latentes** Gedächtnis auf candle und reicht es soma als **Text** (bzw. Prefix-Reaktivierung) an. Diese Rollenteilung ist nicht Pragmatismus, sondern durch die Serving-Architektur **erzwungen** (siehe §1).

> **Zielhardware (gemessen 2026-07-04):** RTX 2000 Ada **Laptop, 8 GB VRAM** (compute 8.9), i9-13950HX (32 Threads), 31 GB RAM. **Ollama 0.16.2 läuft** (`:11434`), **vLLM nicht installiert**, TEI-Embeddings auf `:8080`.
> **Folge:** Auf 8 GB ist ein 32B-Modell + vLLM unrealistisch. Serving-Engine hier = **Ollama** (GGUF/llama.cpp, OpenAI-kompatibel, CPU-Offload). Da `soma` hinter einem `Reasoner`-Trait über OpenAI-kompatibles HTTP spricht, ist die Engine **austauschbar** — vLLM bleibt der dokumentierte Upgrade-Pfad für eine größere GPU/Remote, ohne Code-Änderung.

---

## 1. Verifizierte Befunde, die das Design bestimmen

Drei gezielte Recherchen gegen Primärquellen (vLLM-Docs, PRs, Issues), Stand Anfang 2026:

### 1.1 vLLM kann keinen opaken Latent-Snapshot
- **Keine** öffentliche `export_kv/import_kv`-API. Feature-Request „load/save KV cache from disk" (Issue **#10611**) als **„not planned"** geschlossen.
- Alle KV-Mechanismen (KV-Connector V1 `KVConnectorBase_V1`, LMCache, Prefix-Caching/APC, CPU-Offload) sind **content-adressiert über Token-Sequenz-Hash** — kein anonymer Handle. Restore ⇒ dieselben Tokens erneut präsentieren.
- Fork/Branch (`n>1`) existiert nur *innerhalb* eines laufenden Requests (Copy-on-Write), nicht speicherbar.
- KV-Connector-API ist **experimentell** und ändert sich je Release.
- **Folge:** engrams Kern (opaker KV-Blob, Branch/Blend/Steer/Gist unabhängig von Tokens) ist auf vLLM **strukturell unmöglich**. Auf vLLM ist „Latent-Memory" = **token-gebundene Prefix-Reaktivierung** (Performance, keine echte Übertragung).

### 1.2 vLLM-Latent-*Lesen* ist begrenzt, Reasoning-Features sind reif
| Fähigkeit | Verdikt |
|---|---|
| Tool-Calling (`--enable-auto-tool-choice` + `--tool-call-parser`) | **verlässlich** (Parser: `hermes` für Qwen3 allg., `qwen3_xml` für Coder, `glm45/47`, `llama3_json`) |
| Structured Output (`structured_outputs`/`response_format` json_schema, xgrammar default) | **verlässlich** (Achtung: `guided_json`→`structured_outputs` umbenannt ~v0.12) |
| Custom Logits-Processors (v1 Batch-API `LogitsProcessor`) | **verlässlich** (für Steering/Constrained-Sampling) |
| Pooled Embeddings (`runner="pooling"`, `/v1/embeddings`) | **verlässlich** (nutzbar für Memory-Index) |
| Per-Layer-Aktivationen für **Prefill** (`extract_hidden_states`) | machbar, clunky (safetensors, spec-decoding-Plumbing) |
| Per-Layer für **generierte** Tokens, In-Flight-Steering | **nicht unterstützt** / Forschung (RFC #36998 ungemerged) |

### 1.3 Integrationsmechanismus: HTTP schlägt PyO3
- **PyO3-in-process:** höchstes Risiko — nur Single-GPU (`InprocClient`), `fork`-nach-CUDA-init bricht, `spawn` unter eingebettetem Interpreter bricht, kein Präzedenzfall. TP>1 inkompatibel.
- **CUDA-IPC-Sidecar:** echtes Zero-Copy-GPU-Sharing, aber unsafe FFI, Linux-only, manuelles Handle-/Sync-Lifetime. Nur nötig, *wenn* man Latent-Tensoren wirklich rausholt.
- **HTTP + `async-openai`:** niedrigstes Risiko, getestet, TP>1/Multi-GPU bleibt gratis. `ResponseFormat::JsonSchema` + `extra_body` decken vLLM-Structured-Output ab.
- **Entscheidender Satz aus der Recherche:** der Draht ist nicht das Risiko — die Latent-Extraktion ist es, und die gibt vLLM über *keinen* Transport her. ⇒ Kein Grund für PyO3; der ursprüngliche Zero-Copy-Vorteil entfällt, weil es nichts zu lesen gibt.

**Design-Konsequenz:** `soma` spricht vLLM über **HTTP (localhost) + `async-openai`**, hinter einem Rust-Trait gekapselt. Latent-Extraktion aus vLLM ist ein **separater Forschungs-Track** (CUDA-IPC-Sidecar + custom Worker), kein v1.

---

## 2. Architektur

```
┌──────────────────────── cortex ────────────────────────┐
│                                                         │
│   engram-agent  (Orchestrator, Rust)                    │
│     ├─ AgentLoop        reason → tool-call → dispatch → feedback │
│     ├─ ToolRegistry     schemars-typisierte Tools       │
│     └─ memory.rs        durables Latent-Memory-Bridge   │
│           │                       │                     │
│     trait Reasoner            trait Backend             │
│           │                       │ (get_state/set_state = echter KV) │
│   ┌───────▼────────┐      ┌───────▼──────────────┐      │
│   │ SomaClient     │      │ CandleBackend        │      │
│   │ (engram-soma)  │      │ (engram-backend-candle)│    │
│   │  async-openai  │      │  Qwen2.5, instrumentiert │  │
│   └───────┬────────┘      │  snapshot/branch/blend/  │  │
│           │ HTTP localhost │  steer/KV-gist           │  │
│           ▼                └──────────────────────────┘  │
│   ┌────────────────┐            ▲                        │
│   │ vLLM (Python)  │            │ echte Latent-Übertragung│
│   │ Qwen3-32B-AWQ  │            │ (opak, same-model)      │
│   │ tools+xgrammar │       DIE VISION lebt hier          │
│   └────────────────┘                                     │
└──────────────────────────────────────────────────────────┘
   soma = Reasoner (opaker Latent NICHT verfügbar → Text/Prefix)
   candle = Latent-Engine (opaker Latent verfügbar)
```

**Zwei getrennte Traits, bewusst:**
- `engram_core::Backend` (existiert) — verlangt `get_state`/`set_state` = **opaker KV**. Nur `CandleBackend` kann das. **`soma` implementiert diese Trait NICHT** (vLLM kann keinen KV-State liefern — siehe §1.1). Ein Stub würde lügen.
- **Neuer `Reasoner`-Trait** (in `engram-agent` oder `engram-core`) — `generate(messages, tools, structured) -> completion`. `SomaClient` implementiert ihn; später kann auch ein candle-basierter Reasoner ihn implementieren.

> **Namens-Hinweis:** Der Codename bleibt **`soma`** (Neuronen-Zellkörper: integriert Eingänge, trifft die Feuer-Entscheidung ⇒ der Reasoner). **Aber** es ist *kein* `engram-backend-soma` — es ist kein snapshot-fähiges Backend. Crate-Name daher **`engram-soma`** (Reasoner-Client), nicht `engram-backend-soma`.

---

## 3. Entscheidungen (jeder offene Punkt, aufgelöst)

| # | Offener Punkt | Entscheidung | Begründung |
|---|---|---|---|
| 0 | Serving-Engine (diese HW) | **Ollama** (`:11434`, GGUF); vLLM = Upgrade-Pfad | 8 GB Laptop-VRAM; Ollama läuft schon, CPU-Offload, OpenAI-kompatibel → Engine austauschbar |
| 1 | Integrationsmechanismus | **HTTP + `async-openai`**, hinter `Reasoner`-Trait | §1.3 — PyO3 höchstes Risiko, Zero-Copy-Vorteil entfällt mangels lesbarer Latents; HTTP macht Engine swap-bar |
| 2 | vLLM als „nicht-Blackbox" | Teilweise: lesbar via Embeddings/Prefill-Hidden-States/Logits-Processors; **opaker Latent NICHT** | §1.1/1.2 — strukturell erzwungen |
| 3 | Echte Latent-Übertragung | Bleibt auf **candle** (`CandleBackend`, schon gebaut) | Einzige Stelle mit opakem KV-Snapshot/Branch/Gist |
| 4 | Codename vLLM-Reasoner | **`soma`** / Crate `engram-soma` | Zellkörper = integrierender Reasoner; kein Backend |
| 5 | Reasoner-Modell (8 GB) | **`qwen2.5:7b-instruct` oder `qwen3:8b`** pullen; Fallback `llama3.2` (3B) bei VRAM-Druck | Starkes Function-Calling, ~5-6 GB Q4 passt. Vorhandene 30/32B nur mit CPU-Offload → langsam. *Upgrade: Qwen3-32B-AWQ auf größerer GPU* |
| 6 | Quantisierung | **Q4_K_M (GGUF)** via Ollama; FP8/AWQ erst auf größerer GPU | ~1–2 % Qualitätsverlust; GGUF ist Ollamas Format, CPU-Offload-fähig |
| 7 | Structured Output | vLLM `structured_outputs`/`response_format` (xgrammar) via `async-openai` `JsonSchema` + `extra_body` | Server-seitig, produktionsreif |
| 8 | Tool-Definitionen | **Rust-nativ via `schemars`** | Nutzerentscheidung; voll nativ, keine YAML/vela-Kopplung |
| 9 | engram-Rolle für Agent | **Gedächtnis-Scratchpad** | Nutzerentscheidung |
| 10 | Memory-Boundary zu soma | **Text** (Gist→Text) bzw. Prefix-Reaktivierung; echter Latent-Roundtrip nur candle↔candle | §1.1 — cross-model & opak unmöglich |
| 11 | Retrieval-Index | Embeddings via **laufenden TEI-Dienst** (`:8080`); Cosine Top-k | TEI läuft bereits — kein neuer Embedding-Server nötig; candle-Aktivation als Alternative |
| 12 | GIL/Async | entfällt (kein Embedding); `async-openai` ist async-nativ | HTTP-Weg |
| 13 | Multi-GPU | HTTP erhält TP>1 gratis | §1.3 |
| 14 | vLLM-Version | **pinnen** (structured_outputs-Rename, Connector-Churn) | Reproduzierbarkeit |

---

## 4. Komponenten

### 4.1 `engram-soma` (neue Crate — Reasoner-Client)
```
engram-soma/
├── Cargo.toml   # async-openai, tokio, serde/serde_json, schemars, anyhow, engram-core (Typen)
└── src/
    ├── lib.rs        # pub trait Reasoner { async fn generate(&self, req) -> Completion }
    ├── client.rs     # SomaClient: OpenAIConfig::with_api_base(VLLM_BASE_URL), model=VLLM_MODEL
    │                 #   chat completions + tools + response_format=JsonSchema (+ extra_body für vLLM)
    ├── schema.rs     # ToolSpec/JSON-Schema-Erzeugung via schemars (JsonSchema derive → serde_json::Value)
    └── config.rs     # SomaConfig { base_url, model, api_key?, tool_parser, max_tokens, temperature }
```
- **Tool-Calling:** `tools`-Feld aus schemars-generierten Schemas; `tool_choice: auto`.
- **Structured Output:** `ResponseFormat::JsonSchema { strict: true, schema }` für erzwungenes JSON.
- **Kein** `get_state`/`set_state` — bewusst nicht Teil von `Reasoner`.

### 4.2 `engram-agent` (neue Crate — Orchestrator)
```
engram-agent/
├── Cargo.toml   # tokio, serde_json, schemars, engram-soma, engram-core, engram-deck
└── src/
    ├── agent.rs    # AgentLoop: messages → Reasoner.generate → tool_calls?
    │               #   → dispatch → role:"tool"-Feedback → repeat; max_iters-Guard;
    │               #   Fehler in-band zurück (wie engram-mcp mcp.rs:57)
    ├── tools.rs    # trait Tool { fn spec()->ToolSpec; async fn call(args:Value)->Result<Value> }
    │               # Registry: memory-Tools + domain-Tools (shell/http/…)
    ├── memory.rs   # siehe 4.3
    └── main.rs     # oder als Subcommand `engram agent` in engram-cli
```

### 4.3 `memory.rs` — Latent-Memory-Bridge (ehrliche Zwei-Ebenen-Semantik)
Drei schemars-typisierte Tools, dem soma-Agenten angeboten:

```rust
#[derive(Deserialize, JsonSchema)]
struct Store { content: String, #[serde(default)] tags: Vec<String> }
// → { memory_id, tokens_in, gist_tokens?, compression_ratio? }

#[derive(Deserialize, JsonSchema)]
struct Recall { query: String, #[serde(default="k4")] top_k: usize,
                #[serde(default)] synthesize: bool }
// → { hits: [{ memory_id, text, score }], answer: Option<String> }

#[derive(Deserialize, JsonSchema)]
struct Forget { memory_id: String }
```

**Ebenen (wichtig — hier lebt die Vision, sauber getrennt):**
- **Durable latent** (candle, echte Vision): `store` prefillt content in `CandleBackend`, `get_state` (opaker KV-Snapshot), optional `learn_kv_gist` komprimiert → Snapshot-Node + Index-Eintrag. Das ist echte Latent-Speicherung *für candles eigenes Modell*.
- **Bridge zu soma** (Text, erzwungen): `recall` findet relevante Memories → Gist **dekodieren**/`rollout` → **Text** → an soma. Kein opaker Latent-Transfer zu vLLM möglich (§1.1). Bei `synthesize=true` generiert candle von Branch-State eine Antwort.
- **Index:** `memory_id → {text, embedding, snapshot_node, gist?}`. Embedding v1 via vLLM `/v1/embeddings`; Cosine Top-k.

### 4.4 candle-Backend (unverändert)
Bleibt die Latent-Engine. Genutzte Bausteine: `get_state`/`set_state` (`adapter.rs:1288`), `learn_kv_gist` (`:457`), `encode_gist`/`rollout` (`:767/:793`), `blend_states` (`:1019`), `degrade_state` (`:1067`). Keine Änderung nötig für v1.

### 4.5 Deployment (diese Hardware: Ollama)
```
ollama pull qwen2.5:7b-instruct        # Reasoner mit Tool-Use; Fallback: llama3.2 (3B)
# Ollama läuft bereits als Dienst auf :11434, OpenAI-kompatibel unter /v1
```
`engram-soma` liest `SOMA_BASE_URL=http://localhost:11434/v1`, `SOMA_MODEL=qwen2.5:7b-instruct`.
Ollama unterstützt Tool-Calling und Structured Output (`format` = JSON-Schema) — M2 gilt unverändert.
candle **auf CPU** fahren (F32-Pfad) → 8 GB VRAM bleiben für Ollama frei. Memory-Index nutzt TEI (`:8080`).

**Upgrade-Pfad (größere GPU/Remote):** `SOMA_BASE_URL` auf einen vLLM-Endpoint (Qwen3-32B-AWQ, `--enable-auto-tool-choice --tool-call-parser hermes --structured-outputs-config '{"backend":"xgrammar"}'`) umbiegen — kein Code-Change dank `Reasoner`-Trait.

---

## 5. Meilensteine (Build-Reihenfolge + Akzeptanzkriterien)

| M | Inhalt | Fertig, wenn … |
|---|---|---|
| **M0** ✅ | `ollama pull qwen2.5:7b-instruct` (Ollama läuft schon) | erledigt — Modell da, `/v1/chat/completions` antwortet |
| **M1** ✅ | `engram-soma`: `SomaClient` + `Reasoner`-Trait | erledigt — `examples/smoke.rs` liefert "Paris" |
| **M2** 🟡 | Tool-Calling ✅ (verifiziert: `get_weather({"city":"Berlin"})`) · Structured Output (`response_format`) geschrieben, ungetestet | Tool-Call verifiziert; json_schema-Test offen (mit erstem Memory-Tool) |
| **M3** ✅ | `engram-agent`: `AgentLoop` + `ToolRegistry` (schemars) + Dispatch + Feedback + `max_iters` | erledigt — `examples/agent_memory.rs`: mehrstufiger Tool-Dialog läuft |
| **M4** ✅ | `memory.rs`: store=candle-Snapshot+Embedding, recall=Cosine-Top-k-Text; `HashEmbedder`-Fallback | erledigt — Session-übergreifendes Recall verifiziert (hash); candle-Embedder da |
| **M5** ✅ | `engram agent`-Subcommand in `engram-cli` (`--prompt`/REPL, `--embedder hash\|candle`) | erledigt — CLI-Smoke: "Paris" + `memory_store`-Tool-Loop verifiziert |
| **M6** ✅ | Zwei-Ebenen-Lazy-Store (`new_persistent`, kv_blob auf Disk, top-k lazy) + Latent-Roundtrip (`resume_from_state`/`memory_recall_latent`) | erledigt — live mit candle verifiziert; **Gist (Step C) bewusst weggelassen**: `learn_kv_gist` ist frage-konditioniertes Training, kein `set_state`-tauglicher Blob (§7) |
| **M7** ✅ | Memory-Injection-Steuerung: `MemoryRouter`-Trait + `EmbeddingRouter`/`LlmRouter`/`UncertaintyRouter`(SeaKR)/`LayeredRouter`, `AgentLoop::with_router`-Priming, candle-Uncertainty-Signal + SeaKR-Selektion (`select_by_uncertainty`) | erledigt — 11 Unit-Tests grün, clippy clean, **live verifiziert** (candle 1.5B CPU + Ollama 7B: end-to-end korrekt, exit 0). Selektion mechanisch verifiziert, aber Stresstest zeigt: Single-Pass-Entropie-Signal auf 1.5B **zu schwach** für zuverlässiges Re-Ranking (1× richtig / 1× schädlich). Details + nächste Schritte: `docs/memory-injection-implementation.md` §7/§9 |

---

## 6. Risiken & Mitigation

| Risiko | Mitigation |
|---|---|
| Kleine/mittlere Modelle emittieren fehlerhafte Tool-Calls | Passenden Parser wählen (`hermes`); `response_format` strict; Retry-on-parse-error im Loop |
| vLLM-API-Churn (structured_outputs-Rename, Connector) | Version pinnen; alles hinter `Reasoner`-Trait kapseln |
| candle sync ↔ agent async | candle-Calls über `tokio::task::spawn_blocking` |
| Erwartung „vLLM überträgt Latent" | Im Plan klar: candle-only; soma-Boundary = Text (§1.1) |
| Gist@candle teuer / Nutzen unklar | Erst M4 (ohne Gist) beweisen; M6 misst Gist empirisch |

---

## 7. Zurückgestellt / Forschungs-Track (bewusst NICHT v1)

- **Latent-Extraktion aus vLLM:** CUDA-IPC-Sidecar + custom Worker/Forward-Hooks. Recherche-Rat: **Extraktion zuerst gegen reines Python-vLLM prototypen**, bevor irgendeine Rust-Integration festgelegt wird — das ist das eigentliche Risiko, nicht der Draht.
- **Prefix-Reaktivierung auf vLLM** (LMCache): token-gebundenes „warmes" Reaktivieren gespeicherter Zustände → Performance-Feature, keine opake Übertragung.
- **Steering auf soma:** via v1-`LogitsProcessor` (Constrained/Steered Sampling) — möglich, aber später.
- **Cross-Model-Latent-Bridge** (candle↔vLLM Repr.-Alignment): offenes Forschungsproblem, kein Produktpfad.

---

## 8. Kernaussage

Nutzbar *jetzt* (M1–M5 = großer vLLM-Agent mit Tool-Use, Structured Output, Text-Memory). Vision-treu, weil die echte Latent-Übertragung dort bleibt, wo sie physikalisch möglich ist — auf candle/engram — statt auf vLLM vorgetäuscht zu werden. `soma` ist der feuernde Zellkörper; `engram` ist die Spur, die das Feuern hinterlässt.
