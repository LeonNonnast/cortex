//! Pre-loop memory routing — deciding *when* to inject memory and *which*
//! cue to recall with, **before** the reasoning loop starts (priming).
//!
//! Three strategies, one trait ([`MemoryRouter`]), so they compose and can be
//! swapped or layered (see [`LayeredRouter`]):
//!
//! - [`EmbeddingRouter`] — pure cosine-threshold over the resident index. No LLM
//!   call, fully deterministic/testable (UAR-style "cheap classifier over a
//!   shared encoding"). Injects when the best-matching memory clears a threshold.
//! - [`UncertaintyRouter`] — the SeaKR-style signal: probe the instrumented
//!   candle model's own *self-aware uncertainty* (predictive entropy of the
//!   next-token distribution) about continuing from the input; inject only when
//!   the model is uncertain. Uses the same-model advantage — the reasoner (an
//!   opaque HTTP engine) can't expose this, but candle can.
//! - [`LlmRouter`] — one cheap JSON-schema call to the reasoner classifying
//!   whether retrieval is needed and extracting a recall query (Adaptive-RAG
//!   style query-complexity routing).
//!
//! A router that decides to inject returns the already-recalled, formatted
//! memory as [`RouteDecision::context`]; the [`crate::AgentLoop`] prepends it as
//! a system message so the loop starts "warm". Because the answering reasoner
//! cannot ingest an opaque KV state, priming injects *text* (the recalled
//! memory), not latent state — latent round-trips stay inside candle via the
//! on-demand `memory_recall_latent` tool. See `docs/research-brief-memory-injection.md` Part II.

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use engram_soma::{ChatRequest, JsonSchemaSpec, Message, Reasoner};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::memory::MemoryStore;

/// How much recalled memory to prime with when a router decides to inject.
const PRIMING_TOP_K: usize = 3;

/// The decision a [`MemoryRouter`] makes before the loop runs.
#[derive(Debug, Clone)]
pub struct RouteDecision {
    /// Whether the loop should be primed with recalled memory this turn.
    pub should_inject: bool,
    /// The recalled, formatted memory to inject (present iff `should_inject` and
    /// something cleared the router's bar). `None` means "inject nothing" even
    /// when `should_inject` is true (e.g. the store was empty).
    pub context: Option<String>,
    /// Human-readable rationale, surfaced in verbose logs / telemetry.
    pub reason: String,
    /// The self-aware uncertainty in `[0,1]` if the router computed one.
    pub uncertainty: Option<f32>,
}

impl RouteDecision {
    /// A "do not inject" decision with a rationale.
    pub fn skip(reason: impl Into<String>) -> Self {
        Self {
            should_inject: false,
            context: None,
            reason: reason.into(),
            uncertainty: None,
        }
    }
}

/// Decides, before the reasoning loop, whether to prime it with memory.
#[async_trait]
pub trait MemoryRouter: Send + Sync {
    async fn route(&self, user_input: &str) -> Result<RouteDecision>;
}

// ─────────────────────── EmbeddingRouter (Strategy C, no-LLM) ───────────────────────

/// Injects when the best cosine match in the resident index clears `threshold`.
/// Deterministic and cheap — one embedding of the input, no reasoner round-trip.
pub struct EmbeddingRouter {
    store: Arc<MemoryStore>,
    threshold: f32,
    top_k: usize,
}

impl EmbeddingRouter {
    /// `threshold` is a cosine similarity in `[-1,1]`; ~0.35–0.5 is a sensible
    /// starting band for normalized sentence embeddings.
    pub fn new(store: Arc<MemoryStore>, threshold: f32) -> Self {
        Self {
            store,
            threshold,
            top_k: PRIMING_TOP_K,
        }
    }

    pub fn with_top_k(mut self, k: usize) -> Self {
        self.top_k = k.max(1);
        self
    }
}

#[async_trait]
impl MemoryRouter for EmbeddingRouter {
    async fn route(&self, user_input: &str) -> Result<RouteDecision> {
        let store = self.store.clone();
        let (threshold, top_k, query) = (self.threshold, self.top_k, user_input.to_string());
        tokio::task::spawn_blocking(move || {
            let hits = store.search(&query, top_k)?;
            let best = hits.first().map(|h| h.score).unwrap_or(f32::NEG_INFINITY);
            if best < threshold {
                return Ok(RouteDecision::skip(format!(
                    "top cosine {best:.3} < threshold {threshold:.3}"
                )));
            }
            let context = store.format_hits(&hits, threshold);
            Ok(RouteDecision {
                should_inject: true,
                context,
                reason: format!("top cosine {best:.3} ≥ threshold {threshold:.3}"),
                uncertainty: None,
            })
        })
        .await?
    }
}

// ─────────────────────── UncertaintyRouter (SeaKR-style) ───────────────────────

/// Injects when the instrumented candle model is *uncertain* about how to
/// continue from the input — SeaKR's insight that retrieval helps exactly when
/// the model's own next-token distribution is high-entropy. The uncertainty is
/// computed on candle (the same-model twin), since the answering reasoner is an
/// opaque HTTP engine that can't expose its internal state.
///
/// On a high-uncertainty turn it recalls the top-`k` memories (unconditionally,
/// since the *trigger* — not similarity — is the gate) and primes with them.
pub struct UncertaintyRouter {
    store: Arc<MemoryStore>,
    /// Normalized predictive entropy in `[0,1]`; inject when uncertainty ≥ this.
    threshold: f32,
    top_k: usize,
}

impl UncertaintyRouter {
    pub fn new(store: Arc<MemoryStore>, threshold: f32) -> Self {
        Self {
            store,
            threshold,
            top_k: PRIMING_TOP_K,
        }
    }

    pub fn with_top_k(mut self, k: usize) -> Self {
        self.top_k = k.max(1);
        self
    }
}

#[async_trait]
impl MemoryRouter for UncertaintyRouter {
    async fn route(&self, user_input: &str) -> Result<RouteDecision> {
        let store = self.store.clone();
        let (threshold, top_k, query) = (self.threshold, self.top_k, user_input.to_string());
        tokio::task::spawn_blocking(move || {
            let Some(u) = store.uncertainty(&query)? else {
                return Ok(RouteDecision::skip(
                    "store embedder exposes no uncertainty signal (needs candle)",
                ));
            };
            if u < threshold {
                let mut d =
                    RouteDecision::skip(format!("uncertainty {u:.3} < threshold {threshold:.3}"));
                d.uncertainty = Some(u);
                return Ok(d);
            }
            // Uncertain → recall regardless of similarity (the trigger is the
            // gate), and pick *which* memory via SeaKR-style selection: re-rank a
            // wider cosine prefilter by uncertainty-reduction, keep the best top_k.
            let prefilter = (top_k * 2).max(4);
            let hits = store.select_by_uncertainty(&query, prefilter, top_k)?;
            let context = store.format_hits(&hits, f32::NEG_INFINITY);
            Ok(RouteDecision {
                should_inject: true,
                context,
                reason: format!(
                    "uncertainty {u:.3} ≥ threshold {threshold:.3}; SeaKR-selected {} of {prefilter}",
                    hits.len()
                ),
                uncertainty: Some(u),
            })
        })
        .await?
    }
}

// ─────────────────────── LlmRouter (Adaptive-RAG style) ───────────────────────

/// The route the reasoner emits under JSON-schema-constrained decoding.
#[derive(Debug, Deserialize, JsonSchema)]
struct RouteQuery {
    /// True iff answering the user needs information from long-term memory.
    should_load: bool,
    /// A concise recall cue to search memory with (may differ from the raw input).
    #[serde(default)]
    query: String,
}

/// Asks the reasoner itself (one cheap, constrained, tool-free call) whether the
/// turn needs memory and what to recall — the Adaptive-RAG "classify the query"
/// stage, done by the same model that will answer.
pub struct LlmRouter<R: Reasoner> {
    reasoner: Arc<R>,
    store: Arc<MemoryStore>,
    top_k: usize,
}

impl<R: Reasoner> LlmRouter<R> {
    pub fn new(reasoner: Arc<R>, store: Arc<MemoryStore>) -> Self {
        Self {
            reasoner,
            store,
            top_k: PRIMING_TOP_K,
        }
    }

    pub fn with_top_k(mut self, k: usize) -> Self {
        self.top_k = k.max(1);
        self
    }
}

#[async_trait]
impl<R: Reasoner> MemoryRouter for LlmRouter<R> {
    async fn route(&self, user_input: &str) -> Result<RouteDecision> {
        let schema = JsonSchemaSpec {
            name: "memory_route".to_string(),
            schema: schemars::schema_for!(RouteQuery).to_value(),
            strict: true,
        };
        let req = ChatRequest::new(vec![
            Message::system(
                "You are a retrieval router. Decide whether answering the user's \
                 message requires recalling information from long-term memory \
                 (prior facts, past turns, stored preferences). Set should_load \
                 accordingly and, if true, give a concise recall query. Respond \
                 only with the JSON object.",
            ),
            Message::user(user_input.to_string()),
        ])
        .with_json_schema(schema);

        let resp = self
            .reasoner
            .generate(req)
            .await
            .context("llm-router call failed")?;
        let raw = resp.content.unwrap_or_default();
        let route: RouteQuery = serde_json::from_str(&raw)
            .with_context(|| format!("llm-router returned non-conforming JSON: {raw}"))?;

        if !route.should_load {
            return Ok(RouteDecision::skip("reasoner: memory not needed"));
        }
        let query = if route.query.trim().is_empty() {
            user_input.to_string()
        } else {
            route.query
        };

        let store = self.store.clone();
        let top_k = self.top_k;
        let context = tokio::task::spawn_blocking(move || {
            let hits = store.search(&query, top_k)?;
            Ok::<_, anyhow::Error>(store.format_hits(&hits, f32::NEG_INFINITY))
        })
        .await??;

        Ok(RouteDecision {
            should_inject: true,
            context,
            reason: "reasoner: memory needed".to_string(),
            uncertainty: None,
        })
    }
}

// ─────────────────────── LayeredRouter (§51 ambient → priming) ───────────────────────

/// Runs sub-routers in order and takes the **first** that decides to inject —
/// the concrete realization of the layered stance (ambient/static → priming →
/// on-demand). E.g. `[UncertaintyRouter, EmbeddingRouter]` primes on a
/// high-uncertainty turn, else falls back to a strong similarity match.
pub struct LayeredRouter {
    layers: Vec<Arc<dyn MemoryRouter>>,
}

impl LayeredRouter {
    pub fn new(layers: Vec<Arc<dyn MemoryRouter>>) -> Self {
        Self { layers }
    }
}

#[async_trait]
impl MemoryRouter for LayeredRouter {
    async fn route(&self, user_input: &str) -> Result<RouteDecision> {
        let mut last = RouteDecision::skip("no layers configured");
        for layer in &self.layers {
            let d = layer.route(user_input).await?;
            if d.should_inject && d.context.is_some() {
                return Ok(d);
            }
            last = d;
        }
        Ok(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{HashEmbedder, MemoryStore};
    use engram_soma::ChatResponse;

    fn store_with(entries: &[&str]) -> Arc<MemoryStore> {
        let store = Arc::new(MemoryStore::new(Arc::new(HashEmbedder::new(256))));
        for e in entries {
            store.store(e, vec![]).unwrap();
        }
        store
    }

    /// A reasoner that always returns a fixed body — for exercising [`LlmRouter`]
    /// without a live engine.
    struct MockReasoner {
        reply: String,
    }

    #[async_trait]
    impl Reasoner for MockReasoner {
        async fn generate(&self, _req: ChatRequest) -> Result<ChatResponse> {
            Ok(ChatResponse {
                content: Some(self.reply.clone()),
                tool_calls: vec![],
                finish_reason: Some("stop".to_string()),
            })
        }
    }

    #[tokio::test]
    async fn embedding_router_injects_on_strong_match() {
        let store = store_with(&["alpha beta gamma"]);
        let router = EmbeddingRouter::new(store, 0.5);
        let d = router.route("alpha beta gamma").await.unwrap();
        assert!(
            d.should_inject,
            "identical text should clear the threshold: {}",
            d.reason
        );
        assert!(d
            .context
            .as_deref()
            .unwrap_or("")
            .contains("alpha beta gamma"));
    }

    #[tokio::test]
    async fn embedding_router_skips_on_miss() {
        let store = store_with(&["alpha beta gamma"]);
        let router = EmbeddingRouter::new(store, 0.5);
        let d = router.route("delta epsilon zeta").await.unwrap();
        assert!(!d.should_inject, "disjoint text should not inject");
        assert!(d.context.is_none());
    }

    #[tokio::test]
    async fn uncertainty_router_skips_without_a_latent_model() {
        // HashEmbedder exposes no uncertainty signal, so the trigger can't fire.
        let store = store_with(&["alpha beta gamma"]);
        let router = UncertaintyRouter::new(store, 0.5);
        let d = router.route("alpha beta gamma").await.unwrap();
        assert!(!d.should_inject);
        assert_eq!(d.uncertainty, None);
    }

    #[tokio::test]
    async fn llm_router_injects_when_reasoner_says_load() {
        let store = store_with(&["alpha beta gamma"]);
        let reasoner = Arc::new(MockReasoner {
            reply: r#"{"should_load": true, "query": "alpha beta gamma"}"#.to_string(),
        });
        let router = LlmRouter::new(reasoner, store);
        let d = router.route("what is alpha?").await.unwrap();
        assert!(d.should_inject, "{}", d.reason);
        assert!(d
            .context
            .as_deref()
            .unwrap_or("")
            .contains("alpha beta gamma"));
    }

    #[tokio::test]
    async fn llm_router_skips_when_reasoner_says_no() {
        let store = store_with(&["alpha beta gamma"]);
        let reasoner = Arc::new(MockReasoner {
            reply: r#"{"should_load": false}"#.to_string(),
        });
        let router = LlmRouter::new(reasoner, store);
        let d = router.route("hi there").await.unwrap();
        assert!(!d.should_inject);
    }

    #[tokio::test]
    async fn layered_router_takes_first_injecting_layer() {
        let store = store_with(&["alpha beta gamma"]);
        // First layer can't fire (no model); second (embedding) matches.
        let layered = LayeredRouter::new(vec![
            Arc::new(UncertaintyRouter::new(store.clone(), 0.5)),
            Arc::new(EmbeddingRouter::new(store, 0.5)),
        ]);
        let d = layered.route("alpha beta gamma").await.unwrap();
        assert!(d.should_inject);
        assert!(d.context.as_deref().unwrap_or("").contains("alpha"));
    }
}
