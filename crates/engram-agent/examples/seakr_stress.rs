//! SeaKR stress test — does uncertainty-based selection beat cosine when a
//! lexical distractor outranks the real answer?
//!
//! Setup: the true answer is phrased *differently* from the query (lower cosine),
//! while a distractor echoes the query's surface tokens (higher cosine) but
//! carries no answer. If SeaKR selection works, restoring the answer memory's
//! latent state and reading the query should leave the model *less* uncertain
//! than the distractor — so the answer should rank first despite losing on cosine.
//!
//! This is an honest probe, not a rigged demo: it prints cosine score and
//! residual uncertainty side by side and reports whether the orders diverge. On
//! a 1.5B CPU model the effect may or may not appear — the numbers are the point.
//!
//! Run (needs the candle latent path; downloads model on first use):
//!   MEMORY_EMBEDDER=candle cargo run --release -p engram-agent --example seakr_stress

use std::sync::Arc;

use anyhow::Result;
use engram_agent::{HashEmbedder, MemoryStore};

struct Case {
    query: &'static str,
    /// The memory we *want* selected (the real answer).
    answer_id: String,
}

fn main() -> Result<()> {
    let store = match std::env::var("MEMORY_EMBEDDER").as_deref() {
        Ok("candle") => {
            let model = std::env::var("MEMORY_MODEL")
                .unwrap_or_else(|_| "Qwen/Qwen2.5-1.5B-Instruct".to_string());
            eprintln!("embedder: candle ({model}) on CPU");
            engram_agent::memory::candle_memory(&model)?
        }
        _ => {
            eprintln!("embedder: hash — no latent signal; run with MEMORY_EMBEDDER=candle");
            Arc::new(MemoryStore::new(Arc::new(HashEmbedder::new(256))))
        }
    };

    // Memory set: answers phrased away from the query + lexical distractors that
    // echo query tokens but do not answer, + unrelated trivia.
    let memories: &[(&str, &str)] = &[
        // (label, text)
        (
            "ANSWER-ledger",
            "For financial records we standardized on Postgres with the pgvector extension.",
        ),
        (
            "DISTRACT-ledger",
            "The ledger service database choice was debated at length during Q2 planning.",
        ),
        (
            "ANSWER-queue",
            "Background jobs run through NATS JetStream, chosen for at-least-once delivery.",
        ),
        (
            "DISTRACT-queue",
            "Which message queue to pick for background jobs was a recurring topic all quarter.",
        ),
        (
            "TRIVIA",
            "The team's favorite lunch spot is the ramen place two blocks north of the office.",
        ),
    ];
    let mut ids = Vec::new();
    for (_label, text) in memories {
        let v = store.store(text, vec![])?;
        ids.push(v["memory_id"].as_str().unwrap_or("?").to_string());
    }
    // Map label → assigned id for readable output.
    let label_of = |id: &str| -> String {
        ids.iter()
            .position(|x| x == id)
            .map(|i| memories[i].0.to_string())
            .unwrap_or_else(|| id.to_string())
    };
    // The answer memory ids (index 0 and 2 in `memories`).
    let cases = [
        Case {
            query: "What database did we pick for the ledger service?",
            answer_id: ids[0].clone(),
        },
        Case {
            query: "What did we choose for the background job queue?",
            answer_id: ids[2].clone(),
        },
    ];

    for case in &cases {
        println!("\n=== Query: {} ===", case.query);
        match store.uncertainty(case.query)? {
            Some(u) => println!("trigger uncertainty: {u:.3}  (UncertaintyRouter fires at ≥ 0.55)"),
            None => println!("trigger uncertainty: (none — hash embedder)"),
        }

        let ranked = store.rank_by_uncertainty(case.query, 5)?;
        println!("rank | cosine | residual-uncert | memory");
        for (i, r) in ranked.iter().enumerate() {
            let u = r
                .residual_uncertainty
                .map(|x| format!("{x:.3}"))
                .unwrap_or_else(|| "  -  ".to_string());
            println!(
                "  {}. | {:.3}  |     {}     | {}",
                i + 1,
                r.hit.score,
                u,
                label_of(&r.hit.memory_id)
            );
        }

        // Compare: does SeaKR put the true answer above the cosine winner?
        let cosine_top = store.search(case.query, 5)?[0].memory_id.clone();
        let seakr_top = ranked[0].hit.memory_id.clone();
        let answer_cosine_rank = store
            .search(case.query, 5)?
            .iter()
            .position(|h| h.memory_id == case.answer_id)
            .map(|i| i + 1);
        let answer_seakr_rank = ranked
            .iter()
            .position(|r| r.hit.memory_id == case.answer_id)
            .map(|i| i + 1);
        println!(
            "cosine top: {} | SeaKR top: {} | answer rank cosine→SeaKR: {:?}→{:?}",
            label_of(&cosine_top),
            label_of(&seakr_top),
            answer_cosine_rank,
            answer_seakr_rank
        );
        if seakr_top != cosine_top {
            println!(">> SeaKR REORDERED the top pick vs cosine.");
        } else {
            println!(">> SeaKR agreed with cosine here.");
        }
    }

    Ok(())
}
