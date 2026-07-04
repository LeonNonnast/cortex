# Research-Brief: Memory-State-Injection für lokale Agenten

> Zweck: Vorlage für eine Deep-Research. Fasst Projektkontext, Vision, Ziel und die
> offene Problemstellung zusammen — **wann** (Timing) und **welchen** (Selektion)
> Memory-/Latent-State ein Agent laden/injizieren soll. Stand 2026-07-04.

---

## 1. Projektkontext — cortex / engram

**cortex** ist ein Research-Runtime, das den latenten Laufzeitzustand (KV-Cache + Per-Layer-Aktivationen) eines lokalen Sprachmodells erfasst, speichert, wiederherstellt und inspiziert — ein Modell soll „mit seinem zukünftigen Selbst kommunizieren", indem ein gespeicherter Snapshot statt Text wieder eingespielt wird. Kernfähigkeiten: **Snapshot/Branch/Restore** eines KV-Zustands, **Blend/Steer** von Zuständen, **KV-Gist-Kompression** (Forschung).

**Aktuelle Architektur — zwei Hemisphären:**
- **`soma`** — großer Reasoner auf einer OpenAI-kompatiblen Engine (lokal: Ollama/Qwen2.5-7B; Upgrade-Pfad vLLM). Macht Tool-Calling, Structured Output, mehrstufige Agent-Loops. **Kann keinen opaken Latent-State entgegennehmen** (verifiziert: vLLM/Ollama exponieren keine KV-Injektion; alles ist token-adressiert).
- **`engram`/candle** — kleines, vollständig instrumentiertes Modell (Qwen2.5-1.5B), das den Forward-Pass selbst besitzt. **Einzige Stelle mit echtem Latent-Transfer** (Snapshot/Branch/Blend/Steer/Gist), weil das nur *same-model* geht.
- **`engram-agent`** — Orchestrator: `AgentLoop` treibt den Reasoner mit einer typisierten Tool-Registry; **Memory-Tools** binden an candle als latentes Gedächtnis-Scratchpad.

**Umgesetzter Stand (verifiziert):**
- Reasoner-Client + Agent-Loop + Tool-Dispatch laufen end-to-end gegen Ollama.
- **Zwei-Ebenen-Memory:** residenter Index (`id, text, tags, embedding`) + lazy KV-Payload (`RuntimeState` auf Disk, nur Top-k geladen).
- **Latent-Roundtrip funktioniert:** `memory_recall_latent` restauriert einen gespeicherten KV via `set_state` und generiert weiter (`step`) — das Modell setzt auf dem *gespeicherten latenten Zustand* auf, nicht auf wieder eingefüttertem Text.
- Retrieval heute: Embedding = letzter Hidden-State aus candle; Auswahl = Cosine-Top-k.
- **Offen/bewusst weggelassen:** KV-Gist-Kompression (nicht `set_state`-tauglich), cross-model Latent-Transfer (physikalisch unmöglich).

## 2. Vision & Zielsetzung

Nicht nur **Text**, sondern den **latenten Zustand** eines Modells übertragbar und wiederverwendbar machen. Konkret soll der Agent:
- Erinnerungen als **komprimierten Modellzustand** halten (nicht als Textprotokoll),
- im Loop **verschiedene Zustände laden/mischen/branchen** — vom „Text im Kontext" zum **Navigieren im latenten Zustandsraum**,
- so ein Langzeitgedächtnis bekommen, das schneller/dichter reaktiviert als Re-Prompting mit Text.

Ziel-Metrik: Latent-Recall soll **reines Text-Recall schlagen** (Wiederherstellungstreue pro Byte/Token, Task-Erfolg).

## 3. Problemstellung (der Kern dieser Research)

Der Latent-/Memory-Store und der Roundtrip existieren. Die **offene, entscheidende Frage** ist die **Steuerung**:

> **Wann** und **welchen** Memory-/Latent-State injiziert der Agent — und wer entscheidet das?

Zerlegt in drei Achsen:
1. **Selektion (welcher?):** Aus vielen gespeicherten Zuständen den/die relevanten wählen. Heute: Cosine-Top-k über Embeddings — eine Heuristik, die danebenliegen kann (klassischer RAG-Fehler). Wie wählt man robust, mit Schwellen/Re-Ranking/Hybrid?
2. **Timing (wann?):** Beim Start (Priming aus der ersten Eingabe), on-demand mitten im Loop, oder ambient (immer für einen Kontext)? Woran erkennt der Agent, dass er *jetzt* laden sollte?
3. **Granularität/Scope:** Pro Anfrage? Pro Projekt/Workflow (fester State je Kontext)? Beschreibungs-basiertes Routing wie bei „Skills" (Metadaten `whenToUse` → Auto-Auswahl)?

**Vier Kandidaten-Strategien (aus dem Brainstorm), die es zu bewerten gilt:**
- **A · On-demand** — Agent ruft im Loop ein `recall`/`load_state`-Tool. Flexibel; Last liegt beim Modell, das erkennen muss *wann*.
- **B · Auto-Routing (Skills-artig)** — Memory-States tragen `description`; die erste Eingabe matcht sie (Embedding- oder LLM-Routing), passende feuern selbst. Wie Skill-Selektion.
- **C · Vorprozess-Router** — eigene, billige Stufe *vor* dem Loop klassifiziert die Eingabe und lädt den State; Loop startet „warm". Deterministisch, testbar.
- **D · Statische Scope-Bindung** — State an Projekt/Workflow/Task-Typ gebunden; Kontext = Schlüssel, kein Routing-Rätsel. Verlässlich.

Diese schließen sich nicht aus, sondern **schichten** (ambient D → priming B/C → on-demand A) über *ein* Datenmodell (`scope` + `description` + `embedding` + lazy Payload).

## 4. Randbedingungen
- **Same-model Latent:** echter KV-Transfer nur auf dem instrumentierten candle-Modell; der große Reasoner sieht Selektionsergebnisse als Text/Tool-Ausgabe.
- **Lokal, agentisch:** kleines Reasoner-Modell (7-8B), begrenzte VRAM (8 GB), mehrstufige Tool-Loops.
- **Skalierung:** lineare Suche über Embeddings okay bis ~Tausende; darüber ANN (HNSW).

---

## 5. Research Questions (English — for the deep-research query)

**Core question:** For local LLM agents, what are the state-of-the-art strategies to decide **when to inject/load memory** and **which memory/state to select**, and how do the four candidate strategies (on-demand tool retrieval, description-based auto-routing, a pre-loop router stage, static per-context/scope binding) compare on reliability, latency, and task success?

Sub-questions to research:
1. **Agent memory architectures** — how do MemGPT/Letta, Generative Agents, A-MEM, cognitive-architecture memory systems, and recent (2025-2026) agent-memory frameworks decide *what* to retrieve and *when*? What memory tiers/scopes do they use (working/episodic/semantic, per-session/per-project)?
2. **Adaptive / active retrieval** — when should an agent retrieve at all? Evidence on Self-RAG, FLARE, Adaptive-RAG, and "retrieve-on-uncertainty" triggers vs. always-retrieve vs. never. Does model-decided retrieval (tool call) beat forced/scheduled retrieval?
3. **Routing/selection** — semantic query routing, description/metadata-based routing (like tool/skill selection), embedding top-k vs. LLM-as-router vs. hybrid (tags/scope filter + semantic). Reliability, failure modes, thresholds, re-ranking.
4. **Scoping & namespaces** — per-project / per-workflow / per-task-type memory binding; hierarchical or layered memory; how systems combine an "ambient" scoped memory with on-demand retrieval.
5. **State/KV reuse (same-model)** — prompt/prefix caching, KV reuse and "warm-start from stored state" as a *performance* mechanism; what's known about reusing latent/KV state vs. re-feeding text (fidelity, cost).
6. **Evaluation** — how to measure memory-injection quality: retrieval precision/recall, the harm of over-retrieval (irrelevant context injection), task success, latency. Benchmarks for agent memory (2025-2026).
7. **Recommendation** — an opinionated, layered default for a local agent: which strategy (or combination) to use as the base, and concrete triggers/thresholds.

---
---

# Part II — Deep-Research Findings (2026-07-04)

> **Method.** Deep-research fan-out: 6 search angles → 27 sources fetched → 127 falsifiable claims extracted → 25 adversarially verified (3-vote, needs 2/3 to kill) → 10 synthesized. **25/25 surviving claims confirmed 3-0; 0 refuted.** Confidence is uniformly *high* on the synthesized findings (each on a primary/peer-reviewed source), tempered by the caveats at the end — several are author self-reports, and two of your four strategies (B, D) surfaced **no verified head-to-head evidence**.

## TL;DR — mapped to your A/B/C/D

The literature resolves "when to inject / which to select" into a **control-locus spectrum**, and the SOTA is moving *away from* per-step generative probing *toward* cheap pre-generation or internal-signal routing.

| Your strategy | Best-supported analogue | Evidence | Latency | Reliability lever |
|---|---|---|---|---|
| **A · On-demand tool** | MemGPT/Letta, Self-RAG | **High** (primary, verified) | Highest (per-turn generation) | Model's function-call / reflection-token competence — a risk at your 7B reasoner scale |
| **B · Auto-routing (Skills-like)** | vLLM Semantic Router, LLM-router-over-descriptions, OATS | **Low** (fetched, *not* in verified set) | Low (embedding sim; some CPU-only) | Quality of `description` metadata & embeddings |
| **C · Pre-loop router** | Adaptive-RAG, UAR | **High** (primary, verified) | **Lowest** (one small pass / shared encoding) | Classifier train-vs-deploy distribution match |
| **D · Static scope binding** | memory-scope taxonomies (survey only) | **None** (no verified evidence) | Lowest (no runtime decision) | Correctness of the scope→state mapping |

**Cross-cutting for you specifically:** the *internal-state-signal* approach (**SeaKR**) is the cleanest fit for your same-model candle setup — it reads the generation model's *own hidden states* to decide both when and which, at near-zero extra cost. It directly validates your "you own the forward pass" advantage. Your layering intuition (ambient D → priming B/C → on-demand A) is consistent with the evidence; the field has no benchmark that ranks A/B/C/D against each other, so the layering is a reasonable engineering bet, not a proven ordering.

**Headline number:** Mem0's selective retrieval beats full-context injection with **91% lower p95 latency + >90% token savings** on LOCOMO — but at a **~6-point accuracy dip vs. full context**. So selective memory is an *efficiency-dominance* story, not a strict task-success win. This matters for your target metric (§2: "Latent-Recall soll reines Text-Recall schlagen") — expect to win on latency/density *first*, and treat accuracy parity as the harder bar.

---

## A · On-demand tool retrieval (model-self-directed)

Trigger is *internal to the model* — the LLM decides when to page memory.

- **MemGPT / Letta** — an OS-inspired hierarchical memory (fixed **main context** + **external context** tier) paged in/out by **function calls generated by the LLM processor**, "entirely self-directed." The trigger is internal (self-issued calls + token-limit warnings), not an external retriever. This is *exactly* your strategy A, and it's the foundation of Letta's stateful-agent platform. — [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) *(primary)*
- **Self-RAG** trains one LM to **retrieve on-demand** via learned **"reflection tokens"**, explicitly contrasted against "indiscriminately retrieving a fixed number of passages." Reflection tokens make the LM controllable at inference. — [arXiv:2310.11511, ICLR 2024](https://arxiv.org/abs/2310.11511) *(primary)*

**For you:** A is verified SOTA, but the *when* decision costs generation every turn and leans on function-call/reflection-token competence — a real concern for a 7-8B local reasoner (see [open questions](#part-ii--gaps)). Self-RAG's reflection-token idea is *trainable on your candle model*, since you own its forward pass.

## C · Pre-loop router stage (decide before the loop runs)

A cheap component classifies the input *before* the expensive generator runs. This is the latency-optimal, verified SOTA direction — and maps to your strategy C.

- **Adaptive-RAG** — "a smaller LM trained to predict the complexity level of incoming queries" routes each into **Simple (no retrieval) / Moderate (single-step) / Complex (multi-step)** before generation. Validated on 6 open-domain QA datasets; improves *both* efficiency and accuracy over fixed and prior adaptive baselines. **Known ceiling:** the classifier is a documented bottleneck vs. an oracle (later work like HANRAG reports beating it) — so C's accuracy is capped by classifier quality. — [arXiv:2403.14403, NAACL 2024](https://arxiv.org/abs/2403.14403) *(primary)*
- **UAR (Unified Active Retrieval)** — decides retrieval *timing* via **four orthogonal plug-and-play binary classifiers** (intent / knowledge / time-sensitivity / self-aware) over the LLM's **shared input encoding**, at "negligible extra inference cost" (input encoded once; lightweight heads on last-layer hidden states of a *fixed* LLM). Positioned *against* generation-based probing (FLARE confidence, Rowen divergence) that's hard to unify. Its framing: "retrieval is not always helpful and applying it to every instruction is sub-optimal... determining whether to retrieve is crucial" (**Active Retrieval**). — [arXiv:2406.12534, EMNLP 2024 Findings](https://arxiv.org/pdf/2406.12534) *(primary)*

**For you:** UAR's shared-encoding trick is ideal — a binary "should I inject latent memory now?" head on candle's hidden states is nearly free and deterministic/testable (your stated goal for C).

## Internal-state signals — the direct answer to your same-model KV/state axis

The most relevant thread for `cortex`: read the *generation model's own internal states* to drive the memory decision — no separate model, no extra generation.

- **SeaKR (Self-aware Knowledge Retrieval)** uses the LLM's **self-aware uncertainty** to govern *both* timing and selection with one signal:
  - **When:** "activates retrieval when the LLMs present high self-aware uncertainty for generation."
  - **Which:** re-ranks snippets to "preserve the snippet that reduces their uncertainty to the utmost," and picks a reasoning strategy.
  - **Signal:** from **EOS-token hidden representations sampled k=20×**, forming a Gram matrix whose regularized determinant (at middle layer *l = L/2*) scores consistency/uncertainty (following INSIDE).
  - — [arXiv:2406.19215, ACL 2025](https://arxiv.org/pdf/2406.19215) *(primary)*

**Why this is the crux for your project.** SeaKR is the published instance closest to your thesis: the retrieval *controller reads the generator's internal states*. You already extract candle's last hidden state for embeddings (§Umgesetzter Stand); SeaKR shows the same tap can decide *when* to inject and *which* state reduces uncertainty most — a uncertainty-triggered `memory_recall_latent`. This is the cheapest dynamic trigger and avoids a separately-trained classifier drifting. Caveat: uncertainty extraction may degrade at 1.5B scale — worth an early spike.

## Which-to-select — memory organization

Your current selection (cosine top-k, §41) is the classic RAG heuristic that "kann danebenliegen." Four architectures that harden it:

- **Generative Agents** — the **memory-stream** foundation: NL record retrieved by **recency × importance × relevance**, decomposed into observation/planning/**reflection** (reflection synthesizes lower-level memories into stored, retrievable higher-level abstractions). Ablations: each contributes critically. — [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) *(primary)*
- **A-MEM** — **Zettelkasten-style structured notes**: each memory gets contextual description + keywords + tags at store time; historical memories are **LLM-linked where meaningful**; a **memory-evolution mechanism** lets new memories update existing ones — stored state is continuously refined, not static. — [arXiv:2502.12110, NeurIPS 2025](https://arxiv.org/abs/2502.12110) *(primary)*
- **Mem0** — **extract → consolidate → retrieve** pipeline; strongest *evaluated* case for selective-over-full-context (see below). — [arXiv:2504.19413, ECAI 2025](https://arxiv.org/pdf/2504.19413) *(primary)*
- **H-MEM** — **hierarchical selection**: **Domain → Category → Memory Trace → Episode** layers; each vector stores a **positional index to its sub-memories**; **index-based routing does layer-by-layer top-k** instead of exhaustive similarity. Directly relevant to your §56 scaling concern — this is the sublinear alternative to linear/HNSW when memory grows. — [arXiv:2507.22925, EACL 2026](https://arxiv.org/pdf/2507.22925) *(primary)*

## Evaluation — the numbers that survived

**Mem0 on LOCOMO** (the one quantified head-to-head that passed verification):

| Metric | Mem0 (selective) | Baseline | Delta |
|---|---|---|---|
| LLM-as-Judge accuracy | 66.9% | 52.9% (OpenAI memory) | **+26% relative** |
| LLM-as-Judge accuracy | 66.9% | 72.9% (full context) | **−6 pts** |
| p95 latency | 1.44 s | 17.12 s (full context) | **−91%** |
| Token cost | — | full context | **>90% savings** |

**Read carefully:** vs. *OpenAI memory* it's a clear accuracy + efficiency win; vs. *full context* it's **efficiency dominance** at ~6 accuracy points. **Caveat:** vendor-authored self-benchmark on a single dataset. To measure your own system, target **LongMemEval-V2** (451 curated questions, histories up to 500 trajectories / 115M tokens; five memory abilities incl. static recall, dynamic-state tracking, workflow knowledge).

## Contrarian signal — memory can hurt

*Remembering More, Risking More* ([arXiv:2605.17830](https://arxiv.org/pdf/2605.17830)) reports memory-equipped agents show **safety-violation rates exceeding the no-memory baseline, growing with exposure length** (cross-context contamination). Reinforces your central thesis from the downside: injecting the *wrong* state has cost beyond latency. (Extracted, outside final verified set — treat as a flag.)

<a id="part-ii--gaps"></a>
## Gaps & Open Questions (honest limits)

Two of your four strategies are **under-covered by verified evidence** — state this plainly:

1. **B · Description-based auto-routing** — fetched sources exist (vLLM Semantic Router claims ~99% token reduction by selecting relevant tools *before* the LLM; OATS does CPU-only embedding tool-selection at single-digit-ms p50; LLM-router-over-descriptions patterns), but **none survived into the verified set** (budget-dropped/filtered). Directionally promising for latency; *not adversarially confirmed here.* Since B is your "Skills-like" bet, this is the axis most worth a dedicated follow-up search.
2. **D · Static per-scope binding** — **no evidence surfaced at all**, likely because it's an engineering default, not a publishable method. Its advantages (zero runtime decision cost, predictability — your stated "verlässlich") are real but untested vs. adaptive routers.
3. **Literal same-model KV-cache reuse across turns** — only *partially* covered. SeaKR reuses internal *states* for the decision; true KV-cache reuse for injected memory (**CacheBlend** [arXiv:2405.16444](https://arxiv.org/abs/2405.16444); **vLLM prefix caching**) was fetched but not verified. **This is the heart of `cortex` and deserves its own deep-research pass** — note CacheBlend's key finding that precomputed KV for retrieved chunks is "almost never a clean prefix," so naïve concatenation degrades quality (relevant to your Blend/Steer ambitions).

**Genuinely open (no source answers):**
- Under *one controlled benchmark*, how do pre-loop router (C: Adaptive-RAG/UAR), model-self-directed (A: MemGPT), and internal-uncertainty (SeaKR) rank against *each other* on latency vs. task success? **No head-to-head exists** — so your A/B/C/D comparison is genuinely novel ground.
- Do reflection-token training, internal-state uncertainty extraction, and reliable function-calling **transfer to small local/open-weight models** (your 7-8B reasoner + 1.5B candle)? All SOTA evidence is frontier-scale; degradation at your scale is unquantified.

---

## Recommendation for `engram` (opinionated, layered)

> **Umsetzungsstand (2026-07-04):** Punkte 1–4 dieser Empfehlung sind implementiert —
> siehe `docs/memory-injection-implementation.md` (M7 im Impl-Plan). Gebaut: `MemoryRouter`-Trait
> mit `EmbeddingRouter`/`LlmRouter`/`UncertaintyRouter`(SeaKR)/`LayeredRouter`, candle-Uncertainty-Signal
> **und die SeaKR-Selektion** (Punkt 3, `select_by_uncertainty` — Re-Ranking nach Unsicherheits-Reduktion).
> **Empirischer Befund (Stresstest):** das Single-Pass-Entropie-Signal ist auf 1.5B/CPU zu schwach — reines
> Uncertainty-Re-Ranking schlägt Cosine nicht (1× richtig, 1× schädlich). Offen: kombiniertes Scoring / volle
> SeaKR-Uncertainty (Gram-Determinant) + Gap-Research zu B/D (Punkt 7).

Consistent with your §51 layering (ambient D → priming B/C → on-demand A), the evidence supports this default:

1. **Base layer — D (static scope binding).** Bind an ambient latent state per project/workflow via `scope`. Zero runtime decision, maximally reliable; no literature says a router beats a correct static binding, and it's the cheapest thing to ship first.
2. **Priming — C (pre-loop router), UAR-style.** A tiny binary/complexity head on candle's *shared* hidden-state encoding decides at loop start whether to warm-start from a stored state. Verified SOTA, deterministic, testable — matches your stated goals for C. Prefer this over B initially because C has verified evidence and B does not.
3. **Dynamic — SeaKR-style internal-uncertainty trigger** for on-demand injection mid-loop. This is your unfair advantage: you own candle's forward pass, so uncertainty-on-hidden-states is nearly free and needs no separate classifier. Use it to fire `memory_recall_latent` *and* to re-rank which stored state most reduces uncertainty (upgrades your cosine top-k).
4. **Reserve A (MemGPT-style self-directed tool)** for cases needing genuine agentic control; budget for its per-turn latency and *validate function-call reliability at 7-8B before depending on it*.
5. **Harden selection** with H-MEM hierarchical routing (for §56 scaling) + A-MEM note enrichment (descriptions/tags/links) layered over your embedding index.
6. **Measure on LongMemEval-V2**; don't assume latent beats text on *accuracy* — the evidence says the win is *latency/density first* (your §32 per-byte/per-token fidelity metric is the right frame).
7. **Spin up a second deep-research pass on the two gaps that are core to `cortex`:** (a) description-based auto-routing head-to-heads, and (b) same-model KV-cache reuse fidelity (CacheBlend, prefix caching, KV-editing).

---

## Sources

**Primary (verified findings rest on these):**
[MemGPT/Letta 2310.08560](https://arxiv.org/abs/2310.08560) · [Self-RAG 2310.11511](https://arxiv.org/abs/2310.11511) · [Adaptive-RAG 2403.14403](https://arxiv.org/abs/2403.14403) · [UAR 2406.12534](https://arxiv.org/pdf/2406.12534) · [SeaKR 2406.19215](https://arxiv.org/pdf/2406.19215) · [Generative Agents 2304.03442](https://arxiv.org/abs/2304.03442) · [A-MEM 2502.12110](https://arxiv.org/abs/2502.12110) · [Mem0 2504.19413](https://arxiv.org/pdf/2504.19413) · [H-MEM 2507.22925](https://arxiv.org/pdf/2507.22925)

**Context / fetched-but-not-verified (leads, not confirmed):**
LongMemEval-V2 ([2605.12493](https://arxiv.org/html/2605.12493v1)) · *Remembering More, Risking More* ([2605.17830](https://arxiv.org/pdf/2605.17830)) · CacheBlend ([2405.16444](https://arxiv.org/abs/2405.16444)) · [vLLM prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [vLLM Semantic Router](https://vllm-semantic-router.com/blog/semantic-tool-selection/) · [Red Hat semantic router](https://developers.redhat.com/articles/2025/05/20/llm-semantic-router-intelligent-request-routing) · [Awesome-Agent-Memory survey](https://github.com/TeleAI-UAGI/Awesome-Agent-Memory)

## Caveats

- High confidence = primary source + unanimous 3-0 verification, **but several claims are author self-reports**; rival-method critiques (UAR's, Adaptive-RAG's) are authors' framing.
- **Mem0's 26% / 91% / >90%** = single-dataset (LOCOMO) vendor self-benchmark, paired with a ~6-pt accuracy drop vs. full context. Efficiency dominance, not superior task success.
- Adaptive-RAG's classifier is a documented bottleneck; C's accuracy is capped by classifier quality.
- Fast-moving area (sources 2023–2026); rankings may shift.
- **No benchmark compares your A/B/C/D on a common reliability/latency/task-success axis.** B and D lack verified evidence entirely — your project would be building novel ground there.

---
*Part II generated by the deep-research workflow: 6 angles, 27 sources fetched, 127 claims extracted, 25 adversarially verified (25 confirmed / 0 refuted), 10 synthesized findings, 110 agents.*
