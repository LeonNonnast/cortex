//! All three memory-injection control strategies, layered on one store.
//!
//! - **A · on-demand (MemGPT-style):** the memory tools are registered, so the
//!   model can call `memory_recall` / `memory_recall_latent` mid-loop itself.
//! - **C · pre-loop router:** an [`LlmRouter`] classifies the opening turn and,
//!   if it needs memory, primes the loop with a recalled context block.
//! - **SeaKR-style uncertainty trigger:** a [`UncertaintyRouter`] fires when the
//!   candle model's own next-token entropy is high (candle-only signal).
//!
//! The two routers are stacked via [`LayeredRouter`] (uncertainty first, then a
//! strong similarity match as fallback) — the §51 "ambient → priming" layering.
//!
//! Run (candle embedder gives the real uncertainty signal + latent path):
//!   MEMORY_EMBEDDER=candle cargo run -p engram-agent --example layered_memory
//! Run (hash embedder — instant; uncertainty trigger is inert, router falls back
//! to the LLM/embedding layers):
//!   cargo run -p engram-agent --example layered_memory
//!
//! Requires Ollama on :11434 (override via SOMA_BASE_URL / SOMA_MODEL).

use std::sync::Arc;

use anyhow::Result;
use engram_agent::{
    memory_tools, AgentLoop, EmbeddingRouter, HashEmbedder, LayeredRouter, LlmRouter, MemoryRouter,
    MemoryStore, UncertaintyRouter,
};
use engram_soma::SomaClient;

const SYSTEM: &str = "You are an assistant with long-term memory. \
When the user tells you a fact to remember, call memory_store. \
Relevant memory may already be injected above; if so, use it. \
Otherwise call memory_recall before answering. Be concise.";

#[tokio::main]
async fn main() -> Result<()> {
    let soma = Arc::new(SomaClient::from_env());
    eprintln!(
        "reasoner: {} @ {}",
        soma.config().model,
        soma.config().base_url
    );

    let store = match std::env::var("MEMORY_EMBEDDER").as_deref() {
        Ok("candle") => {
            let model = std::env::var("MEMORY_MODEL")
                .unwrap_or_else(|_| "Qwen/Qwen2.5-1.5B-Instruct".to_string());
            eprintln!("embedder: candle ({model}) on CPU — latent path + real uncertainty signal");
            engram_agent::memory::candle_memory(&model)?
        }
        _ => {
            eprintln!("embedder: hash (uncertainty trigger inert; routers fall back)");
            Arc::new(MemoryStore::new(Arc::new(HashEmbedder::new(256))))
        }
    };

    // Layer the routers: SeaKR-style uncertainty trigger first, then an
    // LLM-classified route, then a strong cosine match as the final fallback.
    let router: Arc<dyn MemoryRouter> = Arc::new(LayeredRouter::new(vec![
        Arc::new(UncertaintyRouter::new(store.clone(), 0.55)),
        Arc::new(LlmRouter::new(soma.clone(), store.clone())),
        Arc::new(EmbeddingRouter::new(store.clone(), 0.45)),
    ]));

    // Strategy A: on-demand tools on the same store.
    let mut registry = engram_agent::ToolRegistry::new();
    registry.extend(memory_tools(store.clone()));

    // Seed several competing memories so selection has a real choice to make.
    store.store(
        "We chose Ollama over vLLM because the laptop GPU only has 8 GB of VRAM; candle stays our latent engine.",
        vec!["decision".to_string()],
    )?;
    store.store(
        "The team's favorite lunch spot is the ramen place two blocks north of the office.",
        vec!["trivia".to_string()],
    )?;
    store.store(
        "candle runs on CPU so the 8 GB of VRAM stays free for the Ollama reasoner.",
        vec!["decision".to_string()],
    )?;

    let question = "Why did we decide against vLLM?";

    // Diagnostics: show the raw SeaKR machinery on candle directly, independent
    // of whether the layered router's threshold happens to fire this turn.
    println!("\n=== SeaKR signal (candle) ===");
    match store.uncertainty(question)? {
        Some(u) => {
            println!("self-aware uncertainty for the query: {u:.3} (trigger threshold 0.55)")
        }
        None => println!("no uncertainty signal (hash embedder — run with MEMORY_EMBEDDER=candle)"),
    }
    println!("plain cosine order:");
    for h in store.search(question, 3)? {
        println!("  {:.3}  [{}] {}", h.score, h.memory_id, h.text);
    }
    println!("SeaKR uncertainty-reduction order (which state to inject):");
    for h in store.select_by_uncertainty(question, 3, 3)? {
        println!("  [{}] {}", h.memory_id, h.text);
    }

    // `Arc<SomaClient>` is itself a `Reasoner`, so the loop and the LlmRouter
    // share one client.
    let agent = AgentLoop::new(soma.clone(), registry)
        .with_system(SYSTEM)
        .with_router(router)
        .verbose(true);

    println!("\n=== Turn: the router should prime this from memory ===");
    let answer = agent.run(question).await?;
    println!("agent: {answer}");

    Ok(())
}
