//! End-to-end demo: an agent with a latent-memory scratchpad.
//!
//! Session 1 tells the agent a fact; session 2 (fresh conversation, same store)
//! asks about it — the agent must recall it via the memory tools.
//!
//! Run (instant, non-semantic hash embedder):
//!   cargo run -p engram-agent --example agent_memory
//! Run (vision path — candle latent embedder, downloads the model on first use):
//!   MEMORY_EMBEDDER=candle cargo run -p engram-agent --example agent_memory
//!
//! Requires Ollama on :11434 (override via SOMA_BASE_URL / SOMA_MODEL).

use std::sync::Arc;

use anyhow::Result;
use engram_agent::{memory_tools, AgentLoop, HashEmbedder, MemoryStore};
use engram_soma::SomaClient;

const SYSTEM: &str = "You are an assistant with long-term memory. \
When the user tells you a fact or decision to remember, call memory_store. \
When the user asks about something that might have been discussed before, \
call memory_recall FIRST, then answer using what you recalled. Be concise.";

#[tokio::main]
async fn main() -> Result<()> {
    let soma = SomaClient::from_env();
    eprintln!(
        "reasoner: {} @ {}",
        soma.config().model,
        soma.config().base_url
    );

    // Pick the embedder: hash (instant) by default, candle (vision) via env.
    let store = match std::env::var("MEMORY_EMBEDDER").as_deref() {
        Ok("candle") => {
            let model = std::env::var("MEMORY_MODEL")
                .unwrap_or_else(|_| "Qwen/Qwen2.5-1.5B-Instruct".to_string());
            eprintln!("embedder: candle ({model}) on CPU — the latent path");
            engram_agent::memory::candle_memory(&model)?
        }
        _ => {
            eprintln!(
                "embedder: hash (non-semantic; set MEMORY_EMBEDDER=candle for the latent path)"
            );
            Arc::new(MemoryStore::new(Arc::new(HashEmbedder::new(256))))
        }
    };

    let mut registry = engram_agent::ToolRegistry::new();
    registry.extend(memory_tools(store));

    let agent = AgentLoop::new(soma, registry)
        .with_system(SYSTEM)
        .verbose(true);

    println!("\n=== Session 1 (store) ===");
    let a1 = agent
        .run("Remember this decision: we chose Ollama over vLLM because the laptop GPU only has 8 GB of VRAM, and candle stays our latent engine.")
        .await?;
    println!("agent: {a1}");

    println!("\n=== Session 2 (fresh conversation, same memory) ===");
    let a2 = agent.run("Why did we decide not to use vLLM?").await?;
    println!("agent: {a2}");

    Ok(())
}
