# Latent-State-Memory — Stand der Forschung

> **Deep-Research-Bericht** · Stand: 2026-07-02 · Begleitdokument zu [`../../RESEARCH-ROADMAP.md`](../../RESEARCH-ROADMAP.md)
>
> **Fragestellung:** Stand der Forschung dazu, den latenten Laufzeit-Zustand eines LLM
> (KV-Cache / Aktivierungen) zu persistieren und wiederzuverwenden, sodass ein Modell einen
> bereits erreichten „Verständnis-"/Denkzustand über Sessions hinweg wieder einnimmt, ohne
> den Quelltext neu zu verarbeiten.
>
> **Methode:** Fan-out-Websuche über 5 Blickwinkel → 24 Quellen geholt → 107 Behauptungen
> extrahiert → 3-Stimmen-adversariale Verifikation (≥2/3 Widerlegungen töten) →
> **23 bestätigt, 2 widerlegt**. Nur bestätigte Behauptungen sind unten als Befund geführt;
> die Belegzitate stammen aus den verifizierten Primärquellen (peer-reviewed / arXiv 2022–2026).

---

## TL;DR

Latenten LLM-Zustand als Gedächtnis wiederzuverwenden ist ein **aktives, teils bereits
produktives Feld** — und zwar exakt auf der Achse, die engrams eigene Befunde vorhersagen:
**nicht als Platzsparer, sondern als Compute-Sparer und als Kontroll-Fähigkeit.**

- Gelernte Kompression schafft heute **4×–480×** (mit spürbarem Qualitätsverlust ab hoher Rate),
  KV-Distill bis **99 % Längenreduktion** „nahezu verlustfrei".
- Latent-zu-Latent-Transfer ist als **Existenzbeweis belegt** — aber nur zwischen
  *architekturgleichen / shared-base* Modellen.
- Produktive KV-Wiederverwendung (Prompt-/Prefix-Caching) ist im Einsatz und **bestätigt engrams
  Compute-Vorteil** (Befunde #5/#6/#15).
- Dass latenter Zustand steuerbares „Verständnis" trägt, das kein Text so liefert, ist
  grundsätzlich belegt (Representation Engineering) — aber **nicht zuverlässig kalibriert**.

---

## Blickwinkel 1 — Gelernte KV-/Kontext-Kompression · Konfidenz: **hoch**

Latenter Zustand lässt sich **gelernt** stark verdichten — als echtes Latent, nicht als Textzusammenfassung.

| Verfahren | Rate | Qualität | Quelle |
|---|---|---|---|
| **Gist-Tokens** (Mu et al.) | bis **26×** | −40 % FLOPs, 4,2 % Wall-Time, minimaler Verlust | arXiv:2304.08467 · NeurIPS 2023 |
| **ICAE** | 4× | „memory slots", +~1 % Params (LoRA-Encoder), kein Text-Summary | arXiv:2307.06945 · ICLR 2024 |
| **500xCompressor** | **6×–480×** (bis 1 Token) | behält **62,26–72,89 %** der QA-Fähigkeit bei hoher Rate | arXiv:2408.03094 · ACL 2025 |
| **KV-Distill** | bis **99 %** Längenreduktion | „nahezu verlustfrei" (domänen-finetuned); Student-Teacher-**KL** | arXiv:2503.10337 |

**Bezug zu engram:** 500xCompressor belegt ausdrücklich, dass **KV-Werte den Token-Embeddings
überlegen** sind, um Information bei hoher Kompression zu bewahren → validiert den KV-basierten
Ansatz. KV-Distill nutzt **exakt engrams `probe`-Metrik** (KL zwischen komprimiertem und vollem
Lauf) als Trainings-Loss → genau Roadmap-Punkt **4.1**. *(Zu AutoCompressor überlebte keine
geprüfte Behauptung — Lücke, keine Widerlegung.)*

## Blickwinkel 2 — Latent-zu-Latent-Transfer · Konfidenz: **hoch (Existenz) / mittel (Allgemeinheit)**

Der Existenzbeweis ist mehrfach erbracht:

- **RecursiveMAS / RecursiveLink** (arXiv:2604.25917) — der in der Roadmap zitierte Beleg:
  Agenten tauschen Hidden-States direkt im Latent-Raum ohne Zwischentext → **34,6–75,6 % weniger
  Tokens** vs. text-basierte Baseline (kontrolliert gegen identische Architektur „Recursive-TextMAS").
- **LatentMAS** (arXiv:2511.20639 · ICML 2026 Spotlight): „shared latent working memory"
  transferiert interne Repräsentationen via layerweiser KV-Caches → **70,8–83,7 % weniger
  Output-Tokens, 4–4,3× schneller**.
- **DroidSpeak** (arXiv:2411.02820 · NSDI 2026): KV-Cache eines Modells von einem **anderen Modell
  gleicher Architektur** genutzt, indem nur **~10 % „kritische Layer"** neu berechnet werden →
  1,7–3,1× Prefill-Speedup, bis 4× Durchsatz, 2,7× TTFT im Coding-Agent.
- **Activated LoRA (aLoRA)** (arXiv:2512.17910; Basis arXiv:2504.12397): Basis-KV-Cache direkt vom
  Adapter genutzt, ohne Neuberechnung beim Adapter-Wechsel → bis **58× Latenz, 100× TTFT** vs.
  Standard-LoRA.

**Die Grenze — direkt engrams Portabilitäts-Frage:** Transfer funktioniert nur zwischen
**architekturgleichen / shared-base** Modellen (Fine-tune-Geschwister). Über *verschiedene
Foundation-Modelle* hinweg: ungelöst (heterogen → „degenerate/unstable"). Siehe auch Widerlegung #2.

## Blickwinkel 3 — Latent vs. Text vs. Prefix-Caching · Konfidenz: **hoch**

Bestätigt engrams Befunde **#5/#6/#15** fast eins zu eins — und zeigt, dass es bereits
Produktionssysteme sind:

- **Prompt Cache** (arXiv:2311.04934 · MLSys 2024): gespeicherte KV-States häufiger Segmente
  wiederverwenden → **8× GPU, bis 60× CPU** TTFT-Speedup. **Der CPU≫GPU-Effekt spiegelt engrams
  Befund #7.**
- **CacheBlend** (arXiv:2405.16444 · EuroSys 2025): KV-Reuse *unabhängig vom Prefix* durch
  selektives Neuberechnen weniger Tokens → **2,2–3,3× TTFT, 2,8–5× Durchsatz, ohne Qualitätsverlust**.

Das ist die Serving-Schicht (vLLM / LMCache-Ökosystem), an die engrams **Phase-5.1-MCP-Deck**
andocken würde. Das Compute-Amortisations-Argument ist damit **industriell etabliert**.

## Blickwinkel 4 — Nicht-aus-Text-rekonstruierbares „Verständnis" · Konfidenz: **hoch (Existenz) / mittel (Zuverlässigkeit)**

**Representation Engineering** (Zou et al., arXiv:2310.01405): interner Aktivierungszustand lässt
sich **lesen *und* editieren**, um hochstufiges Verhalten zu steuern — der Existenzbeweis für
engrams „Regler, den Text nicht hat" (Befunde **#8–#11**). **Ehrliche Einordnung:** Die Kritik-Linie
(arXiv:2602.17881 „Understanding Unreliability of Steering Vectors") bestreitet nicht die *Existenz*,
sondern **Zuverlässigkeit / Hyperparameter-Empfindlichkeit** — passt zu engrams Befund #3 („Zustand
nicht rauschrobust, ±5 % schadet").

## Blickwinkel 5 — Produktive Nutzbarkeit & offene Probleme

- **Position/RoPE:** reales, *teilweise gelöstes* Problem — Prompt Cache weist via Schema
  diskontinuierliche Position-IDs zu (RoPE-Lookup), um nicht-präfix-Segmente korrekt
  wiederzuverwenden (arXiv:2311.04934).
- **Portabilität über Modellversionen:** das **größte offene Problem** — nur shared-base gelöst.
- **Datenschutz / Sicherheit gespeicherter Zustände:** in den geprüften Quellen **nicht belegt
  behandelt** → echte Forschungslücke.

---

## Transparenz: die 2 widerlegten Behauptungen

1. „Latente Kollaboration erreicht bis 14,6 % **höhere** Genauigkeit als Text-Baselines"
   (arXiv:2511.20639) — **1-2 widerlegt**: Latent ist bei Genauigkeit *paritätisch*, nicht belegt
   überlegen. Der Gewinn liegt bei Tokens/Tempo, nicht Qualität.
2. „Transfer ist fundamental auf gleiche Architektur beschränkt und kann KV-Caches nicht über
   verschiedene Foundation-Modelle transferieren" (arXiv:2411.02820) — **0-3 widerlegt**: DroidSpeak
   zeigt Transfer über verschieden-*gewichtete* Modelle (Fine-tune-Geschwister); die Grenze ist
   „shared base", nicht „identisches Modell".

## Offene Fragen

1. Cross-Foundation-Model-Transfer (verschiedene Familien) — via lernbarer Adapter?
2. Datenschutz / Sicherheit persistierter latenter Zustände — kaum erforscht.
3. Skaliert „KL-als-Loss"-Kompression (KV-Distill) auf **editierte/gesteuerte** Zustände, nicht nur Dokumente?
4. Sind gesteuerte Zustände zuverlässig genug für Produktion (vs. Unreliability-Kritik)?

## Kernquellen (peer-reviewed / arXiv 2023–2026)

| Kürzel | arXiv | Venue | Blickwinkel |
|---|---|---|---|
| Gist Tokens | 2304.08467 | NeurIPS 2023 | 1 |
| ICAE | 2307.06945 | ICLR 2024 | 1 |
| 500xCompressor | 2408.03094 | ACL 2025 | 1 |
| KV-Distill | 2503.10337 | — | 1 |
| RecursiveMAS / RecursiveLink | 2604.25917 | — | 2 |
| LatentMAS | 2511.20639 | ICML 2026 Spotlight | 2 |
| DroidSpeak | 2411.02820 | NSDI 2026 | 2, 5 |
| Activated LoRA | 2512.17910 / 2504.12397 | (NeurIPS 2025) | 2 |
| Prompt Cache | 2311.04934 | MLSys 2024 | 3, 5 |
| CacheBlend | 2405.16444 | EuroSys 2025 | 3 |
| Representation Engineering | 2310.01405 | — | 4 |
| Unreliability of Steering Vectors | 2602.17881 | — | 4 (Kritik) |

---

## Fazit für engram

Das Feld bestätigt engrams zwei ehrliche Wetten:
- **Compute-Amortisation** (Blickwinkel 3) — bereits industriell (Prompt Cache, CacheBlend, DroidSpeak, aLoRA).
- **Nicht-text-rekonstruierbare Steuerung** (Blickwinkel 4) — als Existenz belegt (RepE).

Und es benennt das Nordstern-Risiko klar: **Portabilität über Modellversionen ist ungelöst**
(nur shared-base). Nächste anschlussfähige Schritte laut Literatur: (a) gelernte KV-Kompression mit
KL-Loss (KV-Distill-Muster, Roadmap 4.1); (b) MCP-Serving-Deck an das vLLM/LMCache-Ökosystem
andocken (Roadmap 5.1).

> *Prozess-Hinweis:* Der automatische Synthese-Schritt der Deep-Research-Pipeline gab einen
> Platzhalter zurück; dieser Bericht wurde manuell aus den gegnerisch verifizierten Behauptungen
> des Pipeline-Transkripts erstellt (Run `wf_a2714b6e-1d8`).
