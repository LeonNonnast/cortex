# engram — Spec (Entwurf)

> **Status:** Entwurf / in Schärfung · **Stand:** 2026-06-30
> **Projektname:** `engram` (Engramm = physische Gedächtnisspur im neuronalen Substrat) — vorläufig, umbenennbar.
> **Speicherort:** `/home/leon/workspaces/cortex/` (eigenes Git-Repo; Crates heißen `engram-*`).

---

## 1. Vision

Eine Runtime, die den **laufenden latenten Zustand eines lokalen LLM** erfasst, speichert,
wiederherstellt und inspizierbar macht.

### Reframe: „Latente Kommunikation" = Kommunikation über die Zeit

„Latente Kommunikation von Sprachmodellen" bedeutet in diesem Projekt **nicht** den direkten
Austausch von Aktivierungen *zwischen verschiedenen Modellen*, sondern:

> Das Modell kommuniziert mit seinem **zukünftigen Selbst** — über Sessions und Zeit hinweg —
> indem latente Zustände gespeichert und später fortgesetzt werden, statt Kontext jedes Mal
> als Text neu einzuspeisen.

Das ist „Latent-Zustand als Gedächtnis": der Snapshot *ist* das Kommunikationsmedium.

---

## 2. Scope-Entscheidungen (getroffen)

| Entscheidung | Wahl | Begründung |
|---|---|---|
| Latent-Kern | **Latent-Zustand als Gedächtnis** (über Zeit) | Buildbar, deckt sich mit Snapshot-Plan |
| Inter-Modell-Latent-Transfer | **Nicht-Ziel (vorerst)** | Forschungslastig, andere Latent-Spaces, braucht Bridge |
| Erfolgskriterien (Headline) | **Branching + tiefe Latent-Inspektion** | Beweisen Wiederverwendbarkeit & Observability |
| Latent-Inspektions-Tiefe | **Tief: Per-Layer-Aktivierungen** | Forschungswert; treibt Backend-Wahl |
| Bit-genaue Fortsetzung | **Fundamentaler Verifikationstest** (kein Headline-Ziel) | Voraussetzung für korrektes Branching |
| Flight Deck | **Observability-*Layer*, kein fixes UI** | Wireshark/DevTools-Modell: Kern + Tap + austauschbare Frontends |
| Erster Backend | **candle (Rust)** — vendored Qwen2-Forward | Voller Per-Layer-Zugriff, weil wir den Forward selbst besitzen |
| Ökosystem-Anbindung | **Eigenständig zuerst** | Keine frühe Kopplung an Vela/ELIO |
| Tech-Stack (Kern) | **Rust** (candle / candle-transformers) | Lernziel + feinste Tensor-Kontrolle; Preis: weniger reif, langsamere Iteration |
| llama.cpp-Bindings | **Verworfen als erster Pfad** | `llama-cpp-2` gibt Per-Layer-Aktivierungen nicht her (bräuchte C++-Patch) |

---

## 3. Erfolgskriterien (woran wir „es funktioniert" messen)

1. **Branching / Was-wäre-wenn (Headline)**
   Aus *einem* Snapshot lassen sich mehrere divergierende Fortsetzungen starten
   (verschiedene Prompts / Sampler-Einstellungen), ohne den Ausgangszustand zu zerstören.

2. **Tiefe Latent-Inspektion sichtbar (Headline)**
   Der eingefrorene Latent-Zustand ist visualisier- und vergleichbar bis hinunter zu
   **Per-Layer-Aktivierungen** (Hidden-States je Decoder-Layer), nicht nur Metadaten.
   Z.B. Aktivierungen pro Layer, Embeddings, KV-Cache-Diff zwischen zwei Snapshots.

3. **Bit-genaue Fortsetzung (Fundament / verstecktes Akzeptanzkriterium)**
   Einfrieren → neu laden → weitergenerieren liefert ein Ergebnis, das mit der
   ununterbrochenen Generierung übereinstimmt (deterministisches Sampling).
   *Ohne dieses Fundament ist Branching nicht vertrauenswürdig.*

---

## 4. Zielarchitektur — drei Layer (Wireshark/DevTools-Modell)

Leitprinzip: **Ein Kern, viele Beobachter.** Instrumentierung (der „Tap") ist sauber von
Präsentation (Flight Deck) getrennt — wie libpcap vom Wireshark-Viewer oder das CDP-Protokoll
von den Chrome DevTools. Frontends sind austauschbar, ohne den Kern zu berühren.

```text
┌─────────────────────────────────────────────────────────────┐
│  FLIGHT DECK (Präsentations-Layer, austauschbar)             │
│  CLI · Web-UI · MCP-Server · Notebook — sprechen nur Protokoll│
└───────────────────────────▲─────────────────────────────────┘
                            │  engram-Protokoll (Tap)
                            │  Event-Stream + Inspektions-/Control-API
┌───────────────────────────┴─────────────────────────────────┐
│  ENGRAM-CORE                                                  │
│   Runtime Controller   (Orchestrator: Lifecycle, Inferenz)    │
│   Context Builder      (Eingaben zusammenführen)              │
│   State Manager        (Freeze · Restore · Export · Replay)   │
│   Snapshot Engine      (Serialisierung · Versionierung)       │
│   Telemetry Bus        (emittiert Events ans Protokoll)       │
│   Inspector            (Per-Layer-Aktivierungen, Diffs)       │
└───────────────────────────▲─────────────────────────────────┘
                            │  Backend-Interface (Adapter-Pattern)
        ┌───────────────────┴───────────────────┐
        │                                       │
  candle-Adapter (erster Backend)       llama.cpp-Adapter (später)
  (vendored Qwen2-Forward; wir          (effizientes KV-Snapshotting
   greifen Hidden-States + KV direkt)    großer quantisierter Modelle)
        │                                       │
       LLM                                     LLM
```

### Die drei Layer

1. **engram-core** — Orchestrierung, State-/Snapshot-Verwaltung, Inspector. **Rust**
   (folgt aus candle-Backend).
2. **engram-Protokoll (Tap)** — die stabile Grenze: ein Event-Stream (Telemetrie) plus eine
   Inspektions-/Control-API. Jeder Flight Deck spricht nur dieses Protokoll. *Hier entsteht
   die Layer-Trennung, die wir „von vorn herein" wollten.*
3. **Flight Deck** — beliebige Beobachter/Steuer-Frontends: CLI, Web-UI, MCP-Server, Notebook.

### Backend-Interface (Adapter-Pattern)

Ein einheitliches `Backend`-**Trait** kapselt das Inferenz-Engine-Detail. Jeder Adapter liefert:
`prefill`, `step`, `get_state` / `set_state` (KV-Cache), `layer_activations`. Der **Tap sitzt
im Adapter** — beim candle-Adapter besitzen wir den Forward-Pass selbst und greifen die
Aktivierungen pro Decoder-Layer direkt im Loop ab (keine externen Hooks nötig).

### Technische Realität (wichtig)

- **candle (erster Adapter):** Wir **vendorn** das Qwen2-Modell aus `candle-transformers` und
  erweitern die Decoder-Layer-Schleife so, dass jede Layer-Ausgabe (Hidden-State) und der
  KV-Cache (k/v-Tensoren je Layer) abgreifbar sind. Voller Tensor-Zugriff → Per-Layer-Inspektion
  und Snapshot beides nativ. Snapshot = KV-Tensoren + Token-IDs + Position + Sampler-RNG-Seed.
- **llama.cpp (späterer Adapter):** `llama_state_get_data`/`set_data` etc. → effizientes
  Snapshotting großer quantisierter Modelle. **Aber:** keine Per-Layer-Aktivierungen ohne
  C++-Patch → daher *zweiter*, nicht erster Adapter.
- **Reife-Hinweis:** candle ist jünger als PyTorch — weniger Beispiele, mehr Eigenbau
  (v.a. der vendored Forward). Bewusst akzeptiert (Rust-Lernziel + Introspektions-Kontrolle).

---

## 5. MVP-Umfang

**In Scope:**
- Modell starten via candle (vendored Qwen2-Forward; CPU zuerst, CUDA wenn Toolkit da)
- Konfiguration setzen (Sampler, Seed, Kontext)
- Runtime beobachten (Telemetrie über den Tap)
- State einfrieren / exportieren / laden (KV-Cache als Tensoren)
- Generierung fortsetzen (deterministisch reproduzierbar)
- Branching aus einem Snapshot
- **Tiefe Latent-Inspektion: Per-Layer-Aktivierungen** + Embeddings + KV-Diff
- engram-Protokoll definieren + **CLI**-Flight-Deck (Viz als exportierte Dateien)

**Nicht-Ziele (MVP):**
- Training / Fine-Tuning
- Modellübergreifender (Inter-Modell-)Transfer
- Universelles Snapshot-Format
- Hidden-State-Kompression
- Performance-Optimierung / Durchsatz
- llama.cpp-Adapter (zweiter Adapter, Post-MVP)
- Mehrere Flight-Deck-Frontends gleichzeitig (Protokoll vorbereiten, ein Frontend bauen)

---

## 6. Akzeptanzkriterien

- [ ] State-Fortsetzung funktioniert (deterministisch reproduzierbar).
- [ ] Snapshot ist versioniert.
- [ ] Import/Export möglich.
- [ ] Branching: ≥2 divergierende Fortsetzungen aus einem Snapshot.
- [ ] Latent-Inspektion: Zustand sichtbar/vergleichbar in der UI.
- [ ] Runtime visualisiert Konfiguration und Zustand.

---

## 7. Messgrößen

Load-Zeit · Snapshot-Größe · Wiederaufnahme-Latenz · Speicherverbrauch · Reproduzierbarkeit.

---

## 8. Umgebung (verifiziert)

- WSL2, NVIDIA RTX 2000 Ada (8 GB VRAM), nur **Treiber** vorhanden (`nvidia-smi` ok).
- **Rust nicht installiert** → via `rustup` nachrüsten (Pflicht).
- **CUDA-Toolkit (nvcc) NICHT installiert** → candle-CUDA-Backend kann noch nicht kompilieren.
  MVP startet auf **CPU-Backend** (1.5B-Modell auf CPU brauchbar); CUDA-Toolkit später nachziehen.
- gcc/g++ vorhanden · cmake fehlt (für candle nicht zwingend; ggf. für CUDA-Kernels relevant).

---

## 9. Tech-Stack — Rust + candle

- **Kern + erster Backend: Rust.** Erfüllt Leons Lernziel UND das Headline-Ziel zugleich.
- **Crates:** `candle-core` (Tensoren, CPU/CUDA), `candle-transformers` (Qwen2 — wird vendored
  & instrumentiert), `tokenizers`, `hf-hub` (Modell-Download), `safetensors` + `serde`/`serde_json`
  (Snapshot-Serialisierung), `clap` (CLI), `plotters` oder CSV/JSON-Export (Viz).
- **Warum candle, nicht llama.cpp-Bindings:** Per-Layer-Aktivierungen brauchen Kontrolle über den
  Forward-Pass. candle gibt uns die (vendored Modell-Code = lesbarer Rust); `llama-cpp-2` nicht.
- **Trade-offs (bewusst akzeptiert):** candle weniger reif als PyTorch, langsamere Iteration
  (Compile-Zeiten), Per-Layer-Capture selbst bauen, schwächeres Plotting. Lernziel rechtfertigt es.
- **llama.cpp + Rust** bleibt Option für den *späteren* Effizienz-Adapter (Post-MVP).

---

## 10. Detailentscheidungen (getroffen 2026-06-30)

| Frage | Entscheidung | Notiz |
|---|---|---|
| Testmodell | **Qwen2.5-1.5B-Instruct (fp16)** | ~3 GB, viel VRAM-Spielraum, 28 Layer, schnellste Iteration |
| Snapshot-Modell | **Branch-Baum** (Eltern→Kind-Lineage) | Branching nativ, Divergenz nachvollziehbar |
| Snapshot-Inhalt | **KV-Cache + Token-IDs + Position + RNG-State** | Sampler-Config NICHT eingefroren → Teil des Fortsetzungs-Requests |
| engram-Protokoll | **Typisierte In-Process-Events (pydantic), JSON-serialisierbar** | Transport-agnostisch; WebSocket/MCP später unter dasselbe Schema |
| Erstes Frontend | **CLI** | Viz als exportierte Dateien (PNG/Daten), nicht interaktiv |
| Per-Layer-Viz | **Alle drei eingeplant; Start mit #1** | 1) L2-Norm pro Layer → 2) Cosine-Diff zweier Snapshots → 3) Heatmap (Layer×Dim) |

### Snapshot-Datenmodell (Branch-Baum)

- Ein **Snapshot** = Knoten: `{ id, parent_id, token_ids, position, kv_cache, rng_state, meta }`.
- Die **Session** = Baum aus Snapshots; Branching = neuer Kind-Knoten mit eigenem
  Fortsetzungs-Request (Sampler-Config). Wurzel = Initialzustand nach Prompt.

### Visualisierungs-Roadmap

1. **Aktivierungs-Norm pro Layer** (Start) — L2-Norm der Hidden-States je Decoder-Layer,
   exportierter Linienplot. Zeigt die „Form" des Zustands, leicht diffbar.
2. **Cosine-Diff zweier Snapshots** — Divergenz zweier Branches im Latent-Space pro Layer.
3. **Heatmap (Layer × Dimension)** — reichste Darstellung, später.
```

