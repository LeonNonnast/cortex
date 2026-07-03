# engram — Research-Roadmap

> **Begleitdokument zu** `SPEC.md` / `BUILD-PLAN.md` · **Stand:** 2026-06-30
> **Literatur-Einordnung:** [`docs/research/latent-state-memory.md`](docs/research/latent-state-memory.md) — Deep-Research-Bericht (23 gegnerisch verifizierte Befunde) zum Stand der Forschung; ordnet die Befunde unten gegen die Literatur ein.
> Der MVP (Slices 0–3) ist fertig. Dieses Dokument steuert die *Forschung* darauf.

---

## Forschungsziel

> **Was ist die kleinste Menge an Information, die gespeichert werden muss, damit ein
> Modell (gleiche Gewichte, neue Session) einen bereits erreichten Denkzustand wieder
> einnehmen kann?**

Training konserviert Wissen in den Gewichten (semantisch / langfristig). Wir untersuchen,
ob Inferenz Verständnis als wiederverwendbaren, persistierbaren Laufzeitzustand konserviert
(episodisch / Arbeitsgedächtnis). Wir behaupten *nicht*, dass heutige Modelle einen dauerhaft
speicherbaren „Verständniszustand" besitzen — das ist die Frage.

**„Verstehen" — operationale Definition:** Ein gespeicherter Zustand *R* trägt das Verständnis
gdw. ein aus *R* fortgesetztes Modell auf einer gehaltenen Probe-Fragenmenge ununterscheidbar
antwortet von einem Modell, das die Quelle real verarbeitet hat. Maß: **per-Position-KL** der
Output-Verteilung gegen den ununterbrochenen Lauf (+ Exact-Match / Top-1).

---

## Mess-Instrument (steht)

`engram probe` — liest Doc + Frage, friert den Zustand ein, lädt von Platte neu, stellt die
Frage; teacher-forced auf dieselbe Antwort, misst per-Position-KL. Doc und Frage werden getrennt
tokenisiert und identisch eingespeist → Anker bit-genau. Methodisch: **erfundener Fakt** mittig im
Doc, damit eine korrekte Antwort beweist, dass der *Zustand* das Verständnis trug, nicht das Pretraining.

Transformationen (`--compress`, zwischen Freeze und Restore):
`none` · `int8`/`int4` · `int8ch`/`int4ch` (per-Vector-Skala) · `evict:K[:S]` (recency + sink) ·
`h2o:K[:S]` (heavy-hitter) · `text[:K]` (Text-Baseline, Recency-Trunkierung) ·
`text-smart[:K]` (query-aware BM25-extraktive Text-Baseline) · `noise:P` (State-Perturbation).
`--layers A:B` beschränkt die Transformation auf ein Tiefenband.

---

## Bisherige Ergebnisse (Qwen2.5-1.5B, CPU F32, 197-Token-Doc, erfundener Mitte-Fakt)

| Strategie | % Bytes | Faktor | mean KL | Fakt? | Lesart |
|---|---|---|---|---|---|
| none (Anker) | 100 | 1× | 0 | ✓ | 100 % Fidelität @ 57.366 B/Token |
| **text (voll)** | **0,01** | **10.753×** | **0** | ✓ | Text schlägt KV-Speicher um ~4 Größenordnungen, verlustfrei |
| text:50 | 0,00 | 40.506× | 3,33 | ✗ | gekürzter Text verliert den Fakt |
| **int8ch** | 26 | 4× | **4,0e-3** | ✓ | per-Vector-int8, quasi verlustfrei |
| int8 | 25 | 4× | 1,4e-2 | ✓ | per-Tensor-int8 |
| **int4ch** | 13 | 8× | **4,2e-1** | ✓ | per-Vector rettet int4 (~12× besser als per-Tensor) |
| int4 | 12,5 | 8× | 5,3e0 | ✗ | per-Tensor-int4 kollabiert (Skalen-Artefakt) |
| int4 layers 0:14 | 56 | 2× | 5,5e0 | ✗ | **frühe Layer hochsensibel** |
| int4 layers 14:28 | 56 | 2× | 3,5e-1 | ✗ | späte Layer tolerant — ~16× Unterschied |
| evict:150 / :100 / :50 (recency) | 76 / 51 / 25 | — | 1,4 / 6,7 / 9,6 | ✗ | wirft Doc-Anfang weg |
| evict:150:4 / :100:4 / :50:4 (sink) | 76 / 51 / 25 | — | **0,05** / 2,7 / 3,6 | ✓/✗/✗ | sink gewinnt bei großem Budget |
| h2o:150:4 / :100:4 / :50:4 | 76 / 51 / 25 | — | 0,34 / **1,4** / **2,8** | ✗ | heavy-hitter gewinnt bei knappem Budget |
| noise:5 / noise:20 (Edit) | 100 | 1× | 1,2 / 7,7 | ✗ | Zustand nicht rauschrobust — ±5 % schon schädlich |

### Kernbefunde
1. **int8/int8ch dominieren die Pareto-Front** bei *KV*-Kompression: ~4× kleiner, quasi verlustfrei, Fakt rekonstruiert.
2. **Die int4-Klippe war ein per-Tensor-Skalen-Artefakt** — per-Vector-int4 (int4ch) rettet sie ~12× und holt den Fakt zurück.
3. **Strategie schlägt Menge** bei Eviction: Sink/H2O ≫ naive recency. Crossover: **sink** gewinnt bei großem Budget (Kontiguität), **H2O** (heavy-hitter) bei knappem. Noise-Editing zeigt: der Zustand ist nicht rauschrobust (±5 % → KL 1,2), Verständnis lebt in präzisen Werten — gezieltes Steering muss der Mannigfaltigkeit folgen.
4. **Der Engramm sitzt vorne:** int4 nur auf den frühen Layern zerstört Verständnis (KL 5,5), nur auf den späten kaum (KL 0,35) — bei identischem Byte-Budget.
5. **⚠️ Der Pivot — Text gewinnt bei reiner Doc-Speicherung:** das Doc als Text ist ~4 Größenordnungen kleiner als der volle KV und beim Neu-Prefillen verlustfrei. **engrams Wert liegt also NICHT in der Speichergröße**, sondern in (a) **Compute-Amortisation** und (b) **Zuständen, die aus keinem Text rekonstruierbar sind** (Sampling-RNG, editierte/gesteuerte Zustände, Verständnis das in keinem Text steht).
6. **Compute-Achse gemessen** (`engram bench`, 197-Token-Doc, CPU F32): **Restore = 0,8 ms vs. Prefill = 3439 ms** — der Branch-Shortcut spart den *kompletten* Prefill (~4300× billiger als Re-Prefill). End-to-End-Speedup ≈ **1 + Prefill/Generierung** (Generierung kostet beide Strategien gleich): tiefer Kontext + **kurze** Fortsetzungen (gen=2) → bis **5,3×** (N=16: 4,2×); lange Einzel-Fortsetzungen (gen=16) → nur ~1,4×. **engrams Compute-Nische = viele kurze divergente Branches aus einem tiefen Kontext** (What-if / Tree-of-Thought). Für eine einzelne lange Fortsetzung ist Text-Re-Prefill fast ebenbürtig — das rechtfertigt Phase 5 *genau dann*, wenn der Anwendungsfall Branching ist.
7. **GPU (BF16, RTX 2000 Ada) — kontraintuitiv:** absolut ~25–48× schneller (Prefill 71 ms, Gen ~20 ms/Token), aber der Branching-**Speedup schrumpft**: gen=2 → **2,5×** (statt CPU 5,3×), gen=16 → 1,2×. Grund: die GPU beschleunigt den *parallelen* Prefill (48×) stärker als die *sequenzielle* Generierung (26×), also wird der Prefill relativ billiger → weniger zu amortisieren. **Der Branching-Compute-Vorteil ist am größten, wo Prefill teuer relativ zur Generierung ist** — CPU, oder lange Kontexte (Prefill wächst mit der Sequenzlänge). (Vorhersage „GPU-Vorteil größer" war falsch.)
8. **⭐ Leg (b), erster Beleg — Steering gibt einen Regler, den Text nicht hat** (`engram steer`, Layer 14, Positivität): kontrastiver Vektor, α-Sweep. P(„great") steigt **monoton** 0,007→0,056, P(„terrible") fällt monoton 0,039→0,000, **Entropie bleibt ~4,2 (kein Kollaps)** — kohärente Kontrolle über den ganzen Bereich (α=−16 „a complete waste of time" → α=+16 „a great success… very enthusiastic"). Prompt-Baseline dagegen **nicht-monoton** („extremely" 0,075 < „very" 0,096), springt/sättigt. → Off-manifold-Edit liefert **kalibrierte, monotone, bidirektionale** Kontrolle, die der diskrete Prompt-Raum nicht hat. (Ehrlich: Prompts erreichen einen höheren Spitzenwert, aber ohne Kalibrierbarkeit/Monotonie; „unerreichbar durch *irgendeinen* Prompt" ist nicht bewiesen, nur „unerreichbar als kalibrierter Regler".)
9. **Steering gehärtet (L1b):** Layer-Sweep {4..24} — **monoton auf JEDEM Layer**; Effektstärke (log-odds-Range) gipfelt mittig/spät: Layer 20 spannt **15,8 nats** (P(pos)/P(neg) ~7 Mio.×), min-top1 ~0,13 (kohärent). Stärkere/variierte Prompt-Baseline bleibt **nicht-monoton** („very" 6,38 > „extremely" 4,31 > „overwhelmingly glowing" 3,50). Bei Layer 20 reicht Steering sogar **weiter** als der beste Prompt (10,4 vs 6,4) UND bleibt kalibriert — der frühere „Prompt-Spitzenwert höher"-Vorbehalt fällt.
10. **Zustands-Algebra (L2):** zwei KV-Zustände elementweise mischen `(1-t)·A + t·B` → **glatter, kohärenter Crossover** (cats↔dogs): t=0 P(cat)=0,64, t=0,5 balanciert 0,28/0,32 (Entropie steigt, bleibt flüssig „a dog named Max"), t=1 P(dog)=0,64. Eine einstellbare Mischung, die kein *einzelner* Prompt kalibriert ausdrückt. Zweiter unabhängiger Leg-(b)-Beleg. (Ehrlich: gilt für strukturähnliche Kontexte; divergente Blends evtl. Kollaps — untested.)
11. **Gelerntes Steering (L3): gelöst via SPSA.** candle-Autograd erreichte den injizierten Vektor nicht (backward fehlerfrei, aber `grads.get(var)` leer; 5 Hook-Varianten) → gradient-freie **SPSA** (nur Forward-Auswertungen, ±c·Δ) optimiert dieselbe `-log P(target)`-Loss direkt. Ergebnis (Layer 20, Ziel „great"): Loss 4,01→1,27, **P(target) 0,018→0,282 (15,5×), kohärent** (Entropie 3,65, „great. I was disappointed that it was only 12"). Der gelernte Vektor ist **nahezu orthogonal** zum kontrastiven (cosine 0,04) und weit effektiver am Ziel als kontrastiv (~0,07) oder jeder Prompt → Optimierung findet einen **ziel-spezifischen** off-manifold-Zustand, nicht die interpretierbare Sentiment-Richtung. (Ehrlich: Einzel-Token-Ziel → token-spezifisch, „great aber disappointed", nicht globale Positivität.)
12. **Probe-Set (1.2) — Fidelität wird statistisch.** `probe-set` läuft die `probe`-Kernlogik über ein JSONL-Set und aggregiert, geschnitten nach `fact_pos`/`kind`. Starter-Set (6 Fälle): Anker (`none`) mean KL 0, exact 100 %, fact-hit **6/6** (inkl. 4 erfundener Fakten → der Zustand trägt sie, nicht das Pretraining). `int4` (per-Tensor) kollabiert breit: mean KL 3,4, exact **0 %**, fact-hit **0/6** — und **mittige Fakten brechen am stärksten** (KL 5,5 vs. Anfang/Ende ~1,2). Jeder frühere n=1-Befund lässt sich damit auf ein Set heben.
13. **Compress-Komposition (2.3) — Achsen multiplizieren.** `--compress a+b` kettet Transforms (Parser sortiert kanonisch **evict→quant→noise**, damit Quant seinen Skalen-Overhead auf den *überlebenden* Tokens zählt). `h2o:20:2+int8ch` auf dem 54-Token-Doc: 20/54 Tokens × int8 → **9,5 % der Bytes** (10× kleiner), Byte-Accounting komponiert korrekt (Eviction × Quant). Orthogonale Achsen jetzt in einem Punkt messbar.
15. **Long-Context-Compute + Analytics.** Bench mit **441-Token-Doc, gen=1** (tiefer Kontext, kürzeste Fortsetzung) bestätigt Befund #6 im großen Regime: Prefill 5,7 s vs. Restore **2,4 ms** → Speedup N=8 **~5×**, N=64 **~10×**, Asymptote **11,6×** ((prefill+gen)/(restore+gen)). Der Branch-Wert wächst monoton mit dem Prefill:Gen-Verhältnis — Snapshot-Branching zahlt sich *praktisch* aus bei „ein teurer Kontext → viele kurze Verzweigungen" (Tree-of-Thought, Kandidaten-Scoring). Alle Mess-Kommandos (`bench`/`probe-set`/`geom`) hängen jetzt eine zeitgestempelte JSONL-Zeile an `out/analytics.jsonl` an (`--log`) → Läufe sind nachvollziehbar/vergleichbar.
14. **Divergenz-Geometrie (3.2) — Latent sagt Output-Bruch voraus.** `geom` misst pro Kompressions-Punkt die per-Layer-Cosine-Divergenz (Anker vs. komprimierter Fortsetzungs-Zustand) **und** den Output-KL, dann Pearson. Rein über Quant (int8/int4 ±ch): r = **0,994**, ein *später* Layer (26) ist quasi-perfekter Prädiktor (r ≈ 1,0). Über Quant **und** Eviction gemischt: mean-Divergenz nur r = **0,56** (Eviction verschiebt die Sequenz, nicht nur die Werte), aber der **letzte Layer** bleibt bester Einzel-Prädiktor (r ≈ 0,85). → Billige Latent-Divergenz ist ein brauchbarer Proxy für den teuren Output-KL — am stärksten bei wertebasierten Transforms.
16. **⚠️ Die Text-Baseline war zu schwach — smart Text schlägt engram noch härter (1.1b).** Befund #5 verglich engram gegen *Recency-Trunkierung* (`text:K`, letzte K Tokens). Das ist ein Strohmann: eine query-aware **BM25-Extraktion** (`text-smart:K`, behält die K-Token informativsten Sätze in Doc-Reihenfolge) ist bei **gleichem Budget** dramatisch besser. Probe-Set (Qwen2.5-1.5B, CPU, K=25): `text:25` → fact-hit **4/6 (67%)**, mean KL **0,707**, erfundene Fakten **2/4**; `text-smart:25` → fact-hit **6/6 (100%)**, mean KL **0,239** (~3×), erfundene Fakten **4/4**, top-1 81→94%. Am Start-Fakt-Doc (Case 1, „Brindle Accord … 47 credits") wählt Smart nur den fakt-tragenden Satz → behält **16/43 Tokens (58 B)** und antwortet korrekt „47 credits per league", während Trunkierung mit **25/43 Tokens (109 B)** den Fakt verliert („10 gold per ton"). → Smart nutzt *weniger* Bytes *und* trifft den Fakt. **Konsequenz für die These:** engrams KV-Kompression muss gegen *diese* Baseline antreten, nicht gegen Trunkierung — Befund #5s „Text gewinnt bei reiner Doc-Speicherung" wird dadurch nur stärker, und engrams eigentlicher Wert liegt umso klarer in Compute-Amortisation + nicht-text-rekonstruierbaren Zuständen (Legs a/b), nicht in der Speichergröße. (Ehrlich: BM25 ist rein lexikalisch — bei paraphrasierten Fragen ohne Wortüberlappung würde es den Fakt verfehlen; ein Embedding-/HF-Modell-Kompressor wäre dann noch stärker.)
17. **⭐ Leg (b), Speicher-Achse: wo Textkompression bricht, trägt KV den Fakt (1.1b-Grenze getestet).** Die Grenze aus Befund #16 wird zum Experiment: `data/probes/paraphrase.jsonl` — 5 erfundene Fakten, deren Frage **kein einziges Inhaltswort** mit dem Fakt-Satz teilt (Paraphrase; alle unter dem Voll-Kontext-Anker `none` auf **5/5 fact-hit** validiert, also ist ein Miss der Kompression zuzuschreiben, nicht einer unlösbaren Frage). Bei Kompression (Qwen2.5-1.5B, CPU): `text-smart:25` → **0/5** fact-hit, mean KL **0,88** (BM25 lokalisiert den Fakt-Satz nicht → wirft ihn weg). `int8ch` (KV, ~4× kleiner, **alle** Positionen erhalten) → **5/5** fact-hit, mean KL **6,3e-4** (quasi-verlustfrei). → **Struktureller Vorteil:** *jeder* Token-reduzierende Text-Kompressor muss zur Kompressionszeit committen, *was* wichtig ist — query-aware scheitert an unbekannten/paraphrasierten Fragen, query-agnostisch (generische Zusammenfassung) kann einen beliebigen erfundenen Fakt nicht antizipieren. Quantisierung ist **gleichmäßig** verlustbehaftet über alle Positionen → kein Fakt fällt *selektiv* weg. Das ist ein konkreter Beleg für Leg (b) auf der **Speicher**-Achse (nicht nur Compute): der KV-Zustand ist *query-agnostisch* und verschiebt die Relevanz-Entscheidung auf die Inferenz. (Ehrlich: Text bleibt in **Bytes** um ~2–4 Größenordnungen kleiner als int8ch — der Gewinn liegt in Query-Robustheit, nicht in der Größe. Und ein KV-*Eviction*-Transform (`evict`/`h2o`) hätte dieselbe Schwäche wie Textkompression, da auch er Positionen selektiv verwirft; der Vorteil gehört der *wertebasierten* Kompression, die alle Positionen behält.)
18. **⭐ Gelernte KV-Gist schlägt handdesignte Kompression um 1–2 Größenordnungen (4.1, transduktiv).** `engram learn-kv-gist` lernt **k Gist-KV-Tokens/Layer** (`Var`, Mean-Pool-Init) und trimmt sie per **AdamW** gegen die Voll-KV-Verteilung — die `probe`-KL als Trainings-Loss (das KV-Distill-Muster, arXiv:2503.10337). Gradient erreicht die Gist-KV (Autograd seit dem Softmax-Fix, Befund #11-Kontext). Ergebnis (Qwen2.5-1.5B, CPU, Eiffel-Doc 54 Tok, 1 Antwortposition, 80 Schritte; KL als % voll-F32-KV, gleiche Doc/Frage): evict:8 (~15 %)→**9,70**, h2o:8:2 (~15 %)→**3,30**, int4ch (13 %)→**2,00**, **gist:4 (7,4 %)→0,028**, **gist:8 (14,8 %)→0,014**, int8ch (26 %)→0,027, gist:16 (29,6 %)→0,025. **gist:4 erreicht int8ch-Fidelität bei ~3,5× kleinerem Budget; gist:8 schlägt int8ch bei ~halber Größe** → die gelernte Frontier liegt klar links von int8ch, wie 4.1 vorhergesagt. (Ehrlich: **transduktiv** — pro Doc+Frage optimiert (= L3b „optimierte Gist-Zustände"), noch KEIN amortisierter Encoder; Einzelposition; kleines Doc; Text bleibt in Bytes kleiner (#5) — der Gewinn ist die *latente, weiter komprimier-/steuerbare* Repräsentation, nicht die Größe.)

---

## Roadmap

Legende: ✅ erledigt · 🔬 als nächstes · 📋 spezifiziert, noch nicht gebaut

### Phase 1 — Messung vertrauenswürdig machen
- ✅ **1.1 Text-Baseline** (`text[:K]`) — der entscheidende Vergleich; Befund #5.
- ✅ **1.1b Smart-Text-Baseline** (`text-smart[:K]`) — Befund #16: query-aware BM25-Extraktion
  statt Recency-Trunkierung. Härtet den Text-Konkurrenten aus Befund #5, gegen den engram
  antreten muss (der Mechanismus, den ein Text-Kompressor wie Headrooms `relevance`-Modul nutzt;
  nativ implementiert, kein externes ML-Modell).
- ✅ **1.3 Task-Metrik** — Exact-Match / Top-1 neben KL.
- ✅ **1.2 Probe-Set statt Probe** (`engram probe-set --set *.jsonl`) — Befund #12: M Fälle, Fakten an Anfang/Mitte/Ende, erfunden + real; Aggregat (mean/median/p90 KL, exact-, fact-hit-Rate), geschnitten nach `fact_pos`/`kind`. Macht jeden Befund statistisch.

### Phase 2 — Front verschieben
- ✅ **2.1 Per-Vector-Quant** (`int8ch`/`int4ch`) — Befund #2.
- ✅ **2.2 H2O / Importance-Eviction** (`h2o:K[:S]`) — Attention-Mass akkumuliert im Forward.
- ✅ **2.3 Quant × Eviction kombiniert** (`--compress a+b`) — Befund #13: Transforms komponieren mit `+`; kanonische Reihenfolge evict→quant, Byte-Accounting multipliziert die Achsen (z. B. `h2o:20:2+int8ch` → 9,5 % Bytes).
- 🔬 **per-Group-Quant** (Gruppen < head_dim) + asymmetrisch — int4 weiter nach links drücken.

### Phase 3 — Lokalisieren: wo sitzt das Verständnis?
- ✅ **3.1 Per-Layer-Sensitivität** (`--layers A:B`) — Befund #4: frühe Layer kritisch.
- 🔬 **3.1b Feinkartierung** — pro Layer einzeln + Präzision über Tiefe staffeln (frühe Layer f16, späte int4).
- ✅ **3.2 Divergenz-Geometrie** (`engram geom --points …`) — Befund #14: per-Punkt per-Layer-Cosine (anchor vs. komprimiert) gegen Output-KL korreliert; Pearson + bester Einzel-Layer-Prädiktor.

### Phase 4 — Harte Front
- ✅ **4.2 State-Editing (erste Stufe)** (`noise:P`) — Robustheit gegen Perturbation.
- ✅ **4.2b Steering (L1)** (`engram steer`) — Befund #8: kalibrierter monotoner Regler, den Prompts nicht haben. **Nordstern des Projekts.**
- ✅ **L1b Steering gehärtet** — Befund #9: Layer-Sweep, log-odds, stärkere Baseline.
- ✅ **L2 Zustands-Algebra** (`engram blend`) — Befund #10: kohärenter Crossover zweier KV-Zustände.
- ✅ **L3 gelerntes Steering** (`engram learn-steer`) — Befund #11: **gelöst via SPSA** (gradient-frei). candle-Autograd durch den Injektions-Hook blieb blockiert (5 Varianten, `grads.get(var)` leer) → Fallback SPSA (nur Forward-Auswertungen, ±c·Δ) funktioniert direkt.
- ✅ **L3b Optimierte Gist-Zustände** (`engram learn-kv-gist`) — Befund #18: k Gist-KV-Tokens/Layer per **exakter** AdamW-Gradienten (kein SPSA nötig) gegen die `probe`-KL getrimmt; Frontier klar links von int8ch. *(Nächste Grenze: Multi-Position-KL, Gist-Quant, amortisierter Encoder statt transduktiv.)*
- 🔬 **4.3 Skalierung** — Docs mit mehreren hundert→tausend Tokens (Harness via `--doc-file` trägt das); größere Modelle; GPU (CUDA-Pfad existiert).
- 🟡 **4.1 Gelernte KV-Kompression** *(transduktiver Erst-Increment ✅ via L3b/Befund #18; amortisierter Encoder offen)*:
  Kleinen **Encoder** trainieren, der den KV-Cache in *k* gelernte „Gist"-Vektoren projiziert,
  + Decoder, der daraus eine KV-Approximation rekonstruiert. Loss = KL des fortgesetzten Laufs
  gegen den Voll-KV-Lauf (die `probe`-Metrik wird zur Trainings-Loss). Verlässt reine Inferenz
  (Trainingsloop, Optimizer, candle-Autograd oder PyTorch-Seitenpfad). Konzeptuell verwandt mit
  **Gist-Tokens** (Mu et al.) und dem **RecursiveLink** aus RecursiveMAS (arXiv:2604.25917) — der
  Existenzbeweis, dass Latent-zu-Latent-Transfer lernbar ist. Erwartung: der eigentliche „minimal"-
  Frontier deutlich unter int8ch — aber nur lohnend, *falls* es Text auf der Compute-Achse schlägt
  (Befund #5).
  **Literatur-Anker** (→ [`latent-state-memory.md`](docs/research/latent-state-memory.md), Blickwinkel 1):
  ICAE (arXiv:2307.06945, 4× via LoRA-Encoder), 500xCompressor (arXiv:2408.03094, 6×–480×, aber nur
  62–73 % QA-Fähigkeit bei hoher Rate; **belegt: KV-Werte > Embeddings** zur Informationserhaltung),
  **KV-Distill** (arXiv:2503.10337, bis 99 % Längenreduktion, **KL des komprimierten vs. vollen Laufs
  als Trainings-Loss = exakt unsere `probe`-Metrik**).

### Phase 5 — Vision (wenn der Kern trägt) — 📋 Spec
- ✅ **5.1 MCP-Flight-Deck** (`engram-mcp`) — drittes Frontend, das *nur* das Tap-Protokoll spricht:
  ein MCP-Server (JSON-RPC 2.0 über stdio), der `run`/`snapshot`/`branch`/`resume`/`tree`/`diff`/`probe`
  als Tools exponiert. Baut komplett auf `engram-core` + Backend (**kein Modell-Code**), lädt das Modell
  **einmal** und nutzt es über alle Calls wieder (Compute-Amortisation), und liest **dieselben On-Disk-
  Snapshots, die die CLI schreibt** — die Layer-Trennung doppelt bewiesen. Verifiziert: `resume` eines
  CLI-erzeugten Snapshots setzt latent korrekt fort. *(Offen: MCP-HTTP/SSE-Transport, Vela-Andockung 5.2.)*
- ✅ **5.1b Web-Flight-Deck** (`engram-web`) — viertes Frontend: handgerollter HTTP-Server (kein Framework)
  über **dieselbe** `engram-deck::Engine` wie das MCP-Deck (die geteilte, transport-agnostische Tool-Schicht;
  Decks unterscheiden sich *nur* im Transport). Liefert eine self-contained Browser-UI (Snapshot-Baum,
  Run + L2-Norm-Balken, Resume/Branch, Diff-Heatmap, Probe) plus JSON-API (`GET /tools`, `POST /call`).
  Verifiziert: `run` und `resume` eines CLI-Snapshots über HTTP liefern dieselben Ergebnisse wie CLI/MCP —
  **alle vier Decks teilen ein On-Disk-Format**. Damit ist das Architektur-Ziel „Flight Deck (CLI / Web / MCP)"
  vollständig erfüllt.
  **Literatur-Anker** (→ [`latent-state-memory.md`](docs/research/latent-state-memory.md), Blickwinkel 3):
  die Compute-Amortisation ist industriell etabliert — Prompt Cache (arXiv:2311.04934, 8× GPU / **60× CPU**,
  spiegelt Befund #7), CacheBlend (arXiv:2405.16444, 2,2–3,3× TTFT, non-prefix-Reuse), DroidSpeak
  (arXiv:2411.02820, KV-Reuse über shared-base-Modelle). Andockpunkt: vLLM/LMCache-Ökosystem.
  **Offenes Nordstern-Risiko:** Portabilität über *verschiedene Foundation-Modelle* ist ungelöst (nur shared-base).
- 📋 **5.2 Vela/ELIO-Anbindung** — Snapshot als Session-Memory. **Voraussetzung:** 5.1 (MCP) + Klärung
  von Befund #5 (warum latent statt Text? → Compute-Amortisation über viele Sessions, oder
  nicht-text-rekonstruierbare Zustände). Hängt an externen Systemen; erst wenn der Kern den Mehrwert
  gegen die Text-Baseline belegt hat.

---

## Definition of Done (pro Schritt)
Akzeptanz-Messung grün **und** `cargo clippy` (0 Warnungen) **und** `cargo build` sauber. Jeder
Kurvenpunkt wird mit derselben `probe`-Harness gegen dieselbe Anker-Baseline gemessen.
