//! Demonstrates the latent round-trip (M6 Step B): store a fact in the candle
//! latent memory, then resume the model from the STORED KV snapshot — not from
//! re-fed text — and print the continuation.
//!
//! Run (downloads Qwen2.5-1.5B on first use; runs on CPU):
//!   cargo run -p engram-agent --example latent_memory
//!
//! No reasoner/Ollama needed — this exercises candle directly.

use anyhow::Result;

fn main() -> Result<()> {
    let model =
        std::env::var("MEMORY_MODEL").unwrap_or_else(|_| "Qwen/Qwen2.5-1.5B-Instruct".to_string());

    // Persistent store: the KV payload is written to disk and loaded lazily.
    let dir = std::env::temp_dir().join("engram-latent-demo");
    eprintln!("loading candle memory ({model}) on CPU; payloads → {dir:?}");
    let store = engram_agent::memory::candle_memory_persistent(&model, dir)?;

    let fact = "The Eiffel Tower is 330 metres tall and stands on the Champ de Mars in Paris.";
    println!("\n[store] {fact}");
    let stored = store.store(fact, vec!["fact".into()])?;
    println!("[store] → {stored}");
    let memory_id = stored["memory_id"].as_str().unwrap().to_string();
    println!(
        "        persistent={} — index resident, KV payload on disk (lazy)",
        store.is_persistent()
    );

    // Text tier: search the resident embedding index.
    println!("\n[recall text] query = \"how tall is the eiffel tower\"");
    let hits = store.recall("how tall is the eiffel tower", 1)?;
    println!("[recall text] → {hits}");

    // Latent tier: restore the stored KV (loaded lazily from disk) and continue.
    println!("\n[recall latent] resume the model from memory {memory_id}'s KV snapshot");
    let cont = store.recall_latent(&memory_id, 24)?;
    println!("[recall latent] → {cont}");

    Ok(())
}
