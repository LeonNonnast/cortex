# engram — Build-Plan (Rust + candle)

> **Begleitdokument zu** `SPEC.md` · **Stand:** 2026-06-30
> Vertikale Slices: jeder Slice ist lauffähig & verifizierbar, bevor der nächste beginnt.

---

## Leitprinzipien

- **Vertikal schneiden:** Jeder Slice liefert ein beobachtbares Ergebnis end-to-end.
- **Layer-Grenzen ab Slice 0 erzwingen:** Cargo-Workspace — `engram-core` darf NICHT von
  `engram-cli` abhängen; Frontends kennen `core` nur über das Protokoll (Tap).
- **Determinismus zuerst beweisen** — ohne ihn ist kein Snapshot-Test vertrauenswürdig.
- **candle ist jung:** mit Eigenbau (vendored Forward) und rauen Kanten rechnen — eingeplant.

---

## Slice -1 — Setup (Voraussetzungen, einmalig)

- [ ] Rust installieren: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`.
- [ ] `cargo new`-Workspace anlegen (s.u.).
- [ ] **CPU-Backend zuerst** — kein CUDA-Toolkit nötig. (CUDA via nvcc später nachziehen,
      dann `candle-core` mit Feature `cuda` bauen.)
- [ ] Qwen2.5-1.5B-Instruct (safetensors) via `hf-hub` ziehen + Tokenizer.

---

## Projektstruktur (Cargo-Workspace)

```text
cortex/                              # project root (own git repo); crates are named engram-*
  SPEC.md
  BUILD-PLAN.md
  Cargo.toml                         # [workspace] members
  crates/
    engram-core/                     # KEINE Inferenz-Abhängigkeit
      src/
        lib.rs
        controller.rs                # Runtime Controller (Orchestrator)
        context.rs                   # Context Builder
        state.rs                     # State Manager: freeze/restore/export
        snapshot.rs                  # Snapshot Engine: Branch-Baum + Serde
        telemetry.rs                 # Telemetry Bus (emittiert Events)
        inspector.rs                 # Per-Layer-Normen, Cosine-Diff
        protocol.rs                  # serde Event-/Inspektions-Schema (Tap)
        backend.rs                   # Backend-TRAIT (Abstraktion)
    engram-backend-candle/           # implementiert das Trait
      src/
        lib.rs
        model_qwen2.rs               # VENDORED & instrumentierter Qwen2-Forward
        adapter.rs                   # Backend-Trait für candle
    engram-cli/                      # Flight Deck (clap)
      src/main.rs
  data/snapshots/                    # gitignored
  out/                               # exportierte Plots/Daten, gitignored
```

### Das `Backend`-Trait (Kern der Layer-Trennung)

```rust
pub trait Backend {
    fn load(&mut self, model_id: &str, device: Device, seed: u64) -> Result<()>;
    fn tokenize(&self, text: &str) -> Result<Vec<u32>>;
    fn prefill(&mut self, tokens: &[u32]) -> Result<StepResult>;   // voller Prompt-Forward
    fn step(&mut self, token: u32) -> Result<StepResult>;          // ein Token weiter
    fn get_state(&self) -> Result<RuntimeState>;                   // KV + Position + RNG-Seed
    fn set_state(&mut self, state: &RuntimeState) -> Result<()>;
    fn layer_activations(&self) -> &[Tensor];                      // Hidden-State je Layer
}
```

`engram-core` kennt nur dieses Trait. Der candle-Adapter liefert die Implementierung.

---

## ⚠️ Determinismus-Realität (betrifft Slice 0 & 1)

„Bit-genaue Fortsetzung" definieren wir auf **Token-Ebene**, nicht Bit-Ebene der Logits:

- **Greedy (argmax)** ist gegenüber winzigen Float-Abweichungen robust → Token-Sequenz stabil.
- **Sampling:** candle `LogitsProcessor` wird mit Seed initialisiert; für Reproduzierbarkeit
  Seed im Snapshot sichern (ggf. Sampler vendoren, um RNG-State exakt zu serialisieren).
- **CUDA** kann nicht-deterministische Reduktionen haben → Token-Gleichheit (argmax) als
  Erfolgsmaß; CPU-Backend ist ohnehin deterministisch und im MVP der Startpunkt.

---

## Slice 0 — Skelett & Beweis (candle-Backend + tiefe Inspektion)

**Ziel:** Modell laden, deterministisch generieren, Per-Layer-Aktivierungen greifen & exportieren.

**Aufgaben:**
- [ ] Workspace + 3 Crates anlegen; `engram-core` definiert `Backend`-Trait + `StepResult`/`RuntimeState`.
- [ ] `engram-backend-candle`: Qwen2 aus `candle-transformers` **vendoren** (`model_qwen2.rs`),
      Decoder-Loop so erweitern, dass jede Layer-Ausgabe in einen `Vec<Tensor>` gesammelt wird.
- [ ] `adapter.rs`: `prefill`/`step` auf CPU, fixer Seed, greedy.
- [ ] `controller.rs`: minimaler Generate-Loop, N Tokens.
- [ ] `inspector.rs`: L2-Norm der Hidden-States je Layer.
- [ ] `engram-cli`: `engram run --prompt "…" --tokens N --out out/norms.csv`.

**Akzeptanz:**
- Zwei identische Läufe → **identische Token-Sequenz** (Determinismus, CPU).
- `out/norms.csv` (oder `plotters`-PNG) zeigt L2-Norm pro Layer für den finalen Token.

---

## Slice 1 — Snapshot / Restore (Fundament)

**Ziel:** Zustand einfrieren, exportieren, laden, fortsetzen — bit-genau (Token-Ebene).

**Aufgaben:**
- [ ] candle-Adapter: `get_state`/`set_state` — KV-Tensoren je Layer auslesen/zurückschreiben.
- [ ] `state.rs` + `snapshot.rs`: `RuntimeState` serialisieren — KV-Tensoren via
      `safetensors`, Meta (`token_ids`, `position`, `rng_seed`, Schema-Version) via `serde_json`.
- [ ] CLI: `engram snapshot <name>` / `engram resume <name> --tokens N`.

**Akzeptanz (`tests/`):**
- 10 Tokens generieren, bei Token 5 Snapshot; neu laden; fortsetzen →
  Tokens 6–10 **identisch** zum ununterbrochenen Lauf.
- Snapshot versioniert + Import/Export funktioniert.

---

## Slice 2 — Branching (Headline-Ziel #1)

**Ziel:** Aus einem Snapshot mehrere divergierende Fortsetzungen; Branch-Baum persistiert.

**Aufgaben:**
- [ ] `snapshot.rs`: Branch-Baum — Knoten `{id, parent_id, token_ids, position, kv_ref,
      rng_seed, meta}`; Store mit Eltern→Kind-Lineage (KV-Tensoren auf Platte, Knoten referenziert).
- [ ] `branch(node_id, sampler_config)` → Kind-Knoten mit eigenem Fortsetzungs-Request.
- [ ] CLI: `engram branch <node> --temp 0.8` / `engram tree`.

**Akzeptanz (`tests/`):**
- Aus 1 Snapshot ≥2 Branches (greedy vs. temp=0.8) → **divergierende** Outputs.
- Ausgangs-Snapshot bleibt unzerstört; Lineage korrekt.

---

## Slice 3 — Tap-Protokoll & CLI-Flight-Deck (Layer-Trennung sichtbar)

**Ziel:** Stabiles engram-Protokoll; CLI steuert Runtime nur über Events/API.

**Aufgaben:**
- [ ] `protocol.rs`: serde-Events — `ModelLoaded`, `TokenGenerated`, `SnapshotCreated`,
      `BranchCreated`, `ActivationCaptured`. JSON-serialisierbar (`serde_json`).
- [ ] `telemetry.rs`: Telemetry Bus (Channel/Observer-Liste), emittiert Events an Abonnenten.
- [ ] CLI als reiner Protokoll-Konsument: abonniert Bus, rendert Timeline/Status.
- [ ] Viz #2: `engram diff <nodeA> <nodeB>` → Cosine-Diff pro Layer, Export nach `out/`.

**Akzeptanz:**
- Jede Runtime-Aktion erzeugt ein typisiertes Event auf dem Bus.
- CLI nutzt nur das Protokoll, keinen direkten `core`-Internals-Zugriff → Layer-Trennung belegt.
- `engram diff` zeigt Latent-Divergenz zweier Branches pro Layer.

---

## Nach dem MVP (Backlog)

- CUDA-Toolkit installieren → candle mit `cuda`-Feature; GPU-Tempo.
- Viz #3: Heatmap (Layer × Dimension).
- 2. Backend-Adapter: **llama.cpp** (`llama-cpp-2`) für effizientes Snapshotting großer Modelle.
- Weitere Flight Decks: Web-UI, MCP-Server (sprechen dasselbe Protokoll).
- Snapshot-Kompression; größere Modelle; ggf. RNG-State-genaue Sampling-Reproduktion.
- Anbindung an Vela/ELIO (Snapshot als Session-Memory) — frühestens wenn Kern trägt.

---

## Reihenfolge & Definition of Done

Slices strikt sequenziell (0 → 1 → 2 → 3). Ein Slice gilt als „done", wenn seine
Akzeptanztests grün sind **und** `cargo test && cargo clippy` läuft.
