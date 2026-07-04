//! engram-agent — the orchestrator.
//!
//! An [`AgentLoop`] drives a [`engram_soma::Reasoner`] with a schemars-typed
//! [`ToolRegistry`]: the model reasons, emits tool calls, the loop dispatches
//! them in-process and feeds results back until a final text answer.
//!
//! The memory tools ([`memory`]) back onto candle as a latent-memory scratchpad:
//! `store` prefills content in candle and keeps the KV snapshot (the latent
//! trace); `recall` does embedding top-k and returns text. See
//! `docs/impl-plan-soma-agent.md` §4.
//!
//! Memory injection is layered ([`router`]): a pre-loop [`MemoryRouter`] decides
//! *when* to inject and *which* memory to select — [`EmbeddingRouter`] (cosine
//! threshold), [`LlmRouter`] (Adaptive-RAG-style classification), and
//! [`UncertaintyRouter`] (SeaKR-style, candle's own next-token entropy),
//! composed via [`LayeredRouter`]. Attach with [`AgentLoop::with_router`]; it
//! primes the loop with recalled text (Strategy C / the uncertainty trigger)
//! while the memory tools give the model on-demand recall (Strategy A). See
//! `docs/memory-injection-implementation.md`.

mod agent;
pub mod memory;
pub mod router;
mod tool;

pub use agent::AgentLoop;
pub use memory::{
    memory_tools, CandleEmbedder, Embedder, Embedding, HashEmbedder, Hit, MemoryStore, Ranked,
    UncertaintyMode,
};
pub use router::{
    EmbeddingRouter, LayeredRouter, LlmRouter, MemoryRouter, RouteDecision, UncertaintyRouter,
};
pub use tool::{tool_spec, Tool, ToolRegistry};
