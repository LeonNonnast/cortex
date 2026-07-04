# Implementierung: Memory-Injection-Steuerung (Router-Layer)

> Umsetzung von **wann** und **welchen** Memory-State der Agent injiziert — die
> Steuerungsschicht über `MemoryStore` und `AgentLoop`. Setzt die Empfehlung aus
> `docs/research-brief-memory-injection.md` (Teil II) in Code um. Stand 2026-07-04.
>
> Crate: `engram-agent`. Neue Datei `src/router.rs`; erweitert `src/memory.rs`,
> `src/agent.rs`, `src/lib.rs` und `engram-soma/src/lib.rs`.

---

## 0. These in einem Absatz

Die offene Frage aus dem Research-Brief (`§3`: *wann* und *welchen* State laden,
und *wer* entscheidet) wird durch **einen Trait mit drei Implementierungen**
gelöst, die sich **schichten** statt auszuschließen. Alle vier Kandidaten-
Strategien des Briefs (A on-demand, B Auto-Routing, C Pre-Loop-Router, D Static
Scope) sind über dasselbe Interface adressierbar; implementiert und getestet sind
die drei mit verifizierter Evidenz: **C** (Pre-Loop-Router, zwei Varianten),
**SeaKR-Uncertainty-Trigger** und **A** (on-demand, war bereits vorhanden). Der
SeaKR-Trigger nutzt candles eigenes Next-Token-Entropie-Signal — der einzige
Same-Model-Vorteil, den der opake Ollama-Reasoner nicht bieten kann.

---

## 1. Architektur

Ein Trait, an dem alle Strategien hängen (`router.rs`):

```rust
pub struct RouteDecision {
    pub should_inject: bool,        // primt der Loop diesen Turn?
    pub context: Option<String>,    // die bereits recallte, formatierte Memory
    pub reason: String,             // Begründung (verbose-Log / Telemetrie)
    pub uncertainty: Option<f32>,   // self-aware uncertainty in [0,1], falls berechnet
}

#[async_trait]
pub trait MemoryRouter: Send + Sync {
    async fn route(&self, user_input: &str) -> Result<RouteDecision>;
}
```

Ein Router, der `should_inject = true` zurückgibt, **liefert die recallte Memory
gleich mit** (`context`) — der `AgentLoop` prependet sie nur noch als
System-Message. Damit bleibt der Loop von `MemoryStore` entkoppelt.

```
                        ┌─────────────────────────────────────────────┐
   user_input ─────────▶│  MemoryRouter (Pre-Loop, einmal pro Konvo)  │
                        │                                             │
                        │  LayeredRouter: erster Treffer gewinnt      │
                        │   1. UncertaintyRouter  (SeaKR, candle)     │
                        │   2. LlmRouter          (Adaptive-RAG)      │
                        │   3. EmbeddingRouter    (Cosine-Threshold)  │
                        └───────────────┬─────────────────────────────┘
                                        │ RouteDecision.context (Text)
                                        ▼
   System ─▶ [Memory-Kontext] ─▶ User ─▶ ┌──────────────────────────────┐
                                         │  AgentLoop (reason ↔ tools)  │
                                         │  Strategie A: memory_recall,  │
                                         │  memory_recall_latent on-demand│
                                         └──────────────────────────────┘
```

Priming injiziert **Text** (die recallte Memory), nicht Latent-State: der
Reasoner ist ein opaker HTTP-Endpoint (`§1.1` des Impl-Plans) und kann kein KV
entgegennehmen. Der echte Latent-Roundtrip bleibt im on-demand-Tool
`memory_recall_latent` (candle-intern). Das ist die physikalische Grenze, kein
Kompromiss.

---

## 2. Die Strategien im Detail

### 2.1 `EmbeddingRouter` — Strategie C, ohne LLM

Bettet die Eingabe ein, nimmt den besten Cosine-Match aus dem residenten Index;
injiziert, wenn der Top-Score `≥ threshold`. Deterministisch, ein Embedding, kein
Reasoner-Roundtrip — die UAR-Idee „billiger Klassifikator über geteiltem
Encoding".

```rust
EmbeddingRouter::new(store.clone(), 0.45)   // threshold = Cosine in [-1,1]
```

### 2.2 `UncertaintyRouter` — SeaKR-Stil

Injiziert, wenn das **instrumentierte candle-Modell unsicher** ist, wie es aus der
Eingabe fortfahren soll — SeaKRs Kernidee, dass Retrieval genau dann hilft, wenn
die eigene Next-Token-Verteilung hochentropisch ist. Der Trigger (nicht die
Ähnlichkeit) ist das Gate: bei hoher Unsicherheit wird unbedingt recallt.

```rust
UncertaintyRouter::new(store.clone(), 0.55)  // threshold = normalisierte Entropie in [0,1]
```

Ohne candle-Modell (z. B. `HashEmbedder`) liefert das Signal `None` → der Router
skippt sauber mit Begründung.

**SeaKR-Selektion (welcher State?):** Feuert der Trigger, wählt der Router per
**kombiniertem Score** statt reiner Unsicherheit: aus einem breiteren
Cosine-Prefilter (`(top_k·2).max(4)`) wird jeder Kandidat bewertet, indem sein
Latent-State restauriert (`set_state`), die Query teacher-geforct und die Rest-
Entropie der finalen Logits gemessen wird (`MemoryStore::rank_by_uncertainty` /
`select_by_uncertainty`). Der Ranking-Schlüssel ist

```
combined = cosine − λ · residual_uncertainty        (λ = DEFAULT_SELECT_LAMBDA = 0.15)
```

und wird absteigend sortiert. Weil `cosine ∈ [−1,1]`, `residual ∈ [0,1]` und der
Penalty damit auf `[0, λ]` beschränkt ist, kann die Unsicherheit **nur nahe
Cosine-Gleichstände umsortieren und niemals einen klaren Cosine-Vorsprung
kippen**. Kandidaten ohne Latent-State/Signal (Hash-Store) tragen Penalty 0 →
`combined = cosine` → stabiler Fallback auf Cosine-Reihenfolge. `λ` ist per
`MemoryStore::with_select_lambda` einstellbar (`0.0` = reines Cosine).

> **Warum kombiniert statt Ersatz:** Der Stresstest (§7) zeigte, dass das Single-
> Pass-Entropie-Signal auf 1.5B/CPU zu schwach für ein *reines* Re-Ranking ist (es
> verdrängte einmal die richtige Antwort). Das kombinierte Scoring nutzt die
> Unsicherheit nur als Tie-Breaker und kann Cosine damit nie verschlechtern.

### 2.3 `LlmRouter` — Strategie C, Adaptive-RAG-Stil

Ein einziger, tool-freier, JSON-Schema-erzwungener Call an den Reasoner
klassifiziert den Turn und extrahiert eine Recall-Query:

```rust
struct RouteQuery { should_load: bool, query: String }   // via with_json_schema erzwungen
```

Nutzt `ChatRequest::with_json_schema` (Ollama/vLLM guided decoding). Bei
`should_load = false` wird nicht injiziert.

### 2.4 `LayeredRouter` — die §51-Schichtung

Führt Sub-Router in Reihenfolge aus und nimmt den **ersten**, der injiziert
(ambient/uncertainty → priming → Fallback-Ähnlichkeit):

```rust
let router: Arc<dyn MemoryRouter> = Arc::new(LayeredRouter::new(vec![
    Arc::new(UncertaintyRouter::new(store.clone(), 0.55)),  // SeaKR zuerst
    Arc::new(LlmRouter::new(soma.clone(), store.clone())),  // dann LLM-Klassifikation
    Arc::new(EmbeddingRouter::new(store.clone(), 0.45)),    // sonst starker Cosine-Match
]));
```

### 2.5 Strategie A — on-demand (MemGPT-Stil)

Bereits durch `memory_tools()` vorhanden und unverändert: das Modell ruft
`memory_recall` / `memory_recall_latent` / `memory_store` **selbst** im Loop.
Läuft parallel zum Router — Priming (C/SeaKR) und Selbststeuerung (A) sind
gleichzeitig aktiv.

---

## 3. Das Uncertainty-Signal

**Wo:** auf candle, nicht auf dem Reasoner (der ist opak). **Zwei wählbare Modi**
(`UncertaintyMode`, Default `PredictiveEntropy`), gesetzt via
`CandleEmbedder::with_uncertainty_mode(...)`:

**Modus A — `PredictiveEntropy` (Default, billig, 1 Forward-Pass):**
1. `MemoryStore::uncertainty(text)` → `Embedder::uncertainty(text)`.
2. `CandleEmbedder`: `prefill(tokens)` liefert `StepResult.logits` (rohe,
   sampler-unabhängige Verteilung für die Position nach dem Prompt).
3. `normalized_entropy(logits)`: max-shift-stabiles Softmax, `H = -Σ p·ln p`,
   normiert durch `ln(vocab)` → `[0,1]`. Peaked → ~0, uniform → ~1 (f64).

**Modus B — `Eigenscore { samples }` (SeaKR/INSIDE, treuer, teurer):**
1. `prefill` greedy, `get_state` = Basiszustand nach dem Prompt.
2. `samples`× vom Basiszustand aus je `EIGENSCORE_CONTINUATION` (=4) Tokens
   sampeln (temperature 0.8, per-Sample-Seed) — mehrere Tokens, weil ein
   *einzelner* Step vom fixen State sampler-unabhängig ist (der Forward-Pass ist
   deterministisch; nur der gezogene Token variiert), Divergenz entsteht erst,
   wenn ein gesampelter Token den nächsten Step speist. Pro Sample den
   Hidden-State der **mittleren Schicht** (`per_layer.len()/2`) sammeln.
3. `eigenscore_unit(rows, α)` (`memory.rs`, reine f64-Lin-Alg, testbar): Zeilen
   L2-normalisieren, über Samples zentrieren, Gram `G = Z·Zᵀ`, `logdet(G + α·I)`
   via Cholesky, EigenScore `= logdet/k`. Mapping `[ln α, 0] → [0,1]` (α=1e-3):
   identische Samples → theoretisches Minimum `ln α` → 0; maximal divergente → ~1.
   Monotonie in Diversität ist getestet.

Für Embedder ohne Modell (`HashEmbedder`) ist die Default-Trait-Methode `None`.

> **Ehrlich:** Der `[0,1]`-Wert von Modus B liegt auf **anderer Skala** als Modus A
> — Router-Thresholds sind pro Modus zu re-tunen. Modus B kostet
> `samples × 4` Forward-Pässe; Default bleibt A (1 Pass), weil B auf CPU-1.5B pro
> Turn teuer ist. B adressiert den §7-Befund (A zu schwach), muss aber selbst noch
> live gegen Distraktoren evaluiert werden.

---

## 4. Priming-Integration in `AgentLoop`

- **Neuer Builder:** `AgentLoop::with_router(Arc<dyn MemoryRouter>)`.
- **Wann:** einmal pro Konversation, auf dem ersten Turn (`is_fresh` = leere
  History). Nicht pro Turn — Priming = „aus der ersten Eingabe" (`§42` des Briefs).
- **Was:** bei `should_inject` mit `context` wird eine System-Message
  `"Relevant information recalled from long-term memory:\n…"` **vor** die
  User-Message gepusht → der Loop startet „warm".
- **Robustheit:** Routing ist best-effort. Ein Router-Fehler failt den Turn nie
  (wird bei `verbose` geloggt, dann ohne Priming weiter).
- **Sharing:** `impl Reasoner for Arc<T>` (in `engram-soma`) erlaubt, **einen**
  `Arc<SomaClient>` an Loop **und** `LlmRouter` zu geben, ohne den Client zu klonen.

---

## 5. API-Referenz (öffentlich, `engram_agent`)

| Symbol | Datei | Zweck |
|---|---|---|
| `MemoryRouter` (trait) | `router.rs` | `async fn route(&self, &str) -> Result<RouteDecision>` |
| `RouteDecision` | `router.rs` | `{ should_inject, context, reason, uncertainty }`; `::skip(reason)` |
| `EmbeddingRouter` | `router.rs` | `new(store, threshold)`, `.with_top_k(k)` |
| `UncertaintyRouter` | `router.rs` | `new(store, threshold)`, `.with_top_k(k)` |
| `LlmRouter<R>` | `router.rs` | `new(Arc<R>, store)`, `.with_top_k(k)` |
| `LayeredRouter` | `router.rs` | `new(Vec<Arc<dyn MemoryRouter>>)` |
| `AgentLoop::with_router` | `agent.rs` | Router als Pre-Loop-Priming anhängen |
| `MemoryStore::search` | `memory.rs` | `-> Result<Vec<Hit>>`; typisierter Cosine-Top-k-Kern |
| `MemoryStore::select_by_uncertainty` | `memory.rs` | `(query, prefilter, top_k)`; SeaKR-Re-Ranking, Fallback auf Cosine |
| `MemoryStore::format_hits` | `memory.rs` | Hits (≥ `min_score`) → Text-Block / `None` |
| `MemoryStore::uncertainty` | `memory.rs` | `-> Result<Option<f32>>`; delegiert an Embedder |
| `Hit` | `memory.rs` | `{ memory_id, text, tags, score }` |
| `Embedder::uncertainty` | `memory.rs` | Trait-Methode, Default `Ok(None)`; candle liefert Entropie |
| `Embedder::uncertainty_given_state` | `memory.rs` | `(state, query)`; Rest-Unsicherheit nach State-Injektion (SeaKR-Selektion) |
| `Reasoner for Arc<T>` | `engram-soma/lib.rs` | teilt einen Reasoner zwischen Loop und Router |

`recall()` (Tool-Oberfläche, unveränderte JSON-Form) nutzt jetzt intern `search()`.

---

## 6. Nutzung

Vollständiges Beispiel: `crates/engram-agent/examples/layered_memory.rs` —
verdrahtet alle drei Schichten auf einem Store.

```bash
# Hash-Embedder (instant; Uncertainty-Trigger inert, Router fällt zurück)
cargo run -p engram-agent --example layered_memory

# candle-Embedder (echtes Uncertainty-Signal + Latent-Pfad; lädt Modell beim 1. Lauf)
MEMORY_EMBEDDER=candle cargo run -p engram-agent --example layered_memory
```

Voraussetzung: Ollama auf `:11434` (via `SOMA_BASE_URL` / `SOMA_MODEL` änderbar).

**Threshold-Leitplanken (Startwerte, empirisch nachjustieren):**
- `EmbeddingRouter`: Cosine `0.35–0.5` für normalisierte Embeddings.
- `UncertaintyRouter`: normalisierte Entropie `0.5–0.6`; höher = seltener injizieren.

---

## 7. Tests & Verifikation

10 Unit-Tests, `cargo test -p engram-agent --lib` (grün, modellfrei):

- `normalized_entropy_bounds` / `_degenerate_inputs` — peaked→0, uniform→1, `[]`/`[x]`→0.
- `hash_embedder_has_no_uncertainty_signal` — `None` ohne Modell.
- `search_ranks_by_cosine_and_format_filters` — Ranking + Threshold-Filter.
- `embedding_router_injects_on_strong_match` / `_skips_on_miss`.
- `uncertainty_router_skips_without_a_latent_model`.
- `llm_router_injects_when_reasoner_says_load` / `_skips_when_reasoner_says_no` (Mock-Reasoner).
- `layered_router_takes_first_injecting_layer`.

Zusätzlich: `cargo check --workspace` clean, `cargo clippy` ohne Warnungen.

**Live-Verifikation (candle `Qwen2.5-1.5B` auf CPU + Ollama `qwen2.5:7b-instruct`)** —
`MEMORY_EMBEDDER=candle cargo run --release -p engram-agent --example layered_memory`:

- **Uncertainty-Signal:** candle lieferte für „Why did we decide against vLLM?"
  eine reale Unsicherheit von **0.416**. Unter dem Trigger-Threshold 0.55 → der
  `UncertaintyRouter` feuerte korrekt **nicht** (klare Frage = niedrige
  Unsicherheit = kein erzwungenes Retrieval, genau SeaKRs Sinn) und reichte an den
  `LlmRouter` weiter, der „memory needed" klassifizierte.
- **SeaKR-Selektion:** `select_by_uncertainty` lief über 3 konkurrierende Memories
  (2 Entscheidungen + 1 Trivia) und erzeugte eine Reihenfolge (Entscheidung vorn,
  Trivia hinten). Sie deckte sich hier mit der Cosine-Reihenfolge — die Maschinerie
  (`set_state` + Teacher-Forcing + Entropie) lief nachweislich, musste bei dieser
  einfachen Query aber nicht umsortieren.
- **End-to-end:** Exit 0; der Agent recallte und antwortete korrekt
  (VRAM-Begründung + candle-auf-CPU). Alle Schichten (Priming via `LlmRouter`,
  on-demand `memory_recall`) wurden durchlaufen.

> Ehrlich-Einordnung: In diesem Lauf blieb der SeaKR-*Trigger* still (Query zu
> leicht) und die SeaKR-*Selektion* stimmte mit Cosine überein — beide Pfade sind
> ausgeführt und korrekt, ihr Mehrwert zeigt sich erst bei unsicheren/mehrdeutigen
> Anfragen.

**Stresstest (`examples/seakr_stress.rs`)** — unsichere Queries + lexikalische
Distraktoren (Antwort anders formuliert als die Frage → niedrigere Cosine; Distraktor
echot Query-Tokens → höhere Cosine). Ergebnis auf candle 1.5B / CPU:

| Query | Trigger-Uncert. | Cosine-Top | SeaKR-Top | Antwort-Rang Cosine→SeaKR |
|---|---|---|---|---|
| „…database for the ledger service?" | 0.374 | ANSWER-ledger | ANSWER-ledger | 1→1 (Residual 0.404 < Distraktor 0.438 ✓) |
| „…for the background job queue?" | 0.459 | ANSWER-queue | DISTRACT-ledger | **1→4** (Residual der Antwort 0.465, *nicht* das Minimum ✗) |

**Kritischer, ehrlicher Befund:** Die Selektions-Maschinerie läuft korrekt, aber
das Single-Pass-Predictive-Entropy-Signal ist auf einem 1.5B-CPU-Modell **zu
schwach**: Residuals liegen im engen Band 0.40–0.49 (Spannweite ~0.03), 1× korrekt
diskriminiert, 1× die richtige Antwort aktiv verdrängt. Der Trigger feuerte in
keiner Query (0.374 / 0.459 < 0.55). **Reines Uncertainty-Re-Ranking schlägt hier
Cosine nicht** — es kann sogar schaden. Als Konsequenz sind beide Gegenmaßnahmen
umgesetzt (§9): **kombiniertes Scoring** (`cosine − λ·residual`, §2.2), das die
Unsicherheit auf einen Tie-Breaker beschränkt und Cosine nie verschlechtern kann,
und die **volle SeaKR-Uncertainty** (`UncertaintyMode::Eigenscore`, §3) als
treuerer, wählbarer Konsistenz-Score. Offen bleibt die Live-Evaluation an
Distraktoren und ein größeres candle-Modell.

---

## 8. Entscheidungen

| Punkt | Entscheidung | Warum |
|---|---|---|
| Priming-Payload | **Text**, kein Latent | Reasoner ist opak (`§1.1`); KV geht nur candle-intern |
| Uncertainty-Ort | **candle**, nicht Reasoner | einziger Same-Model-Zugriff auf Logits/Hidden-States |
| Uncertainty-Signal | 2 Modi: predictive entropy (Default) **+ EigenScore** | Default 1 Pass für CPU-1.5B; EigenScore (SeaKR/INSIDE) wählbar für treueren, teureren Konsistenz-Score |
| Selektions-Score | `cosine − λ·residual` (λ=0.15) | Unsicherheit nur als Tie-Breaker; kann Cosine nie verschlechtern (§7-Befund) |
| Priming-Frequenz | **einmal pro Konversation** | „Priming aus der ersten Eingabe"; kein Overhead pro Turn |
| Router-Fehler | best-effort, nie fatal | Priming ist Optimierung, kein Muss |
| Kopplung | Router liefert `context` selbst | `AgentLoop` bleibt von `MemoryStore` entkoppelt |
| Reasoner-Sharing | `impl Reasoner for Arc<T>` | ein Client für Loop + `LlmRouter`, kein Clone |

---

## 9. Zurückgestellt / nächste Schritte

- **SeaKR-Selektion** ✅ implementiert (`select_by_uncertainty` /
  `rank_by_uncertainty` / `uncertainty_given_state`, §2.2). Beide im §7-Stresstest
  angestoßenen Verbesserungen sind jetzt umgesetzt:
  1. **Kombiniertes Scoring** ✅ — `combined = cosine − λ·residual`
     (`DEFAULT_SELECT_LAMBDA = 0.15`, per `with_select_lambda` einstellbar). Penalty
     auf `[0,λ]` beschränkt → Unsicherheit bricht nur Cosine-Ties, verschlechtert
     Cosine nie. Verifiziert durch modellfreie Unit-Tests (Cosine-Dominanz,
     Tie-Breaking, λ=0). Offen: `λ` empirisch tunen, sobald das Signal stärker ist.
  2. **Volle SeaKR-Uncertainty** ✅ — `UncertaintyMode::Eigenscore` (§3):
     Konsistenz-EigenScore über k gesampelte Continuations (`centered_gram_logdet`
     via Cholesky), wählbar neben predictive entropy (Default). Offen: live gegen
     Distraktoren evaluieren und ggf. auch `uncertainty_given_state` (Selektion)
     auf EigenScore umstellen.
  3. Signal an einem **größeren candle-Modell** gegentesten (1.5B ist evtl. zu klein).
- **Strategie B (Description-based Auto-Routing)** und **D (Static Scope
  Binding):** über `MemoryRouter` trivial ergänzbar (ein `StaticRouter` /
  Description-Matcher), im Brief aber ohne verifizierte Evidenz — bewusst nicht
  gebaut. Der Trait hält die Tür offen.

---

## 10. Kernaussage

Der Agent entscheidet jetzt **wann** (Uncertainty-Trigger + Router) und **welchen**
(Cosine, LLM-Query, Layering) State er injiziert — als eine schichtbare
Steuerungsebene über dem bestehenden Latent-Store. Priming bleibt Text, weil der
Reasoner opak ist; das Unsicherheits-Signal lebt auf candle, weil dort der
Same-Model-Zugriff real ist. Damit ist die Steuerungsfrage des Briefs (`§3`)
implementiert — evidenzgestützt für A/C/SeaKR, offengehalten für B/D.
