//! End-to-end smoke test against a running OpenAI-compatible engine (Ollama).
//!
//! Run: `cargo run -p engram-soma --example smoke`
//! Requires: `ollama serve` on :11434 with the model pulled
//! (override via SOMA_BASE_URL / SOMA_MODEL).

use anyhow::Result;
use engram_soma::{ChatRequest, Message, Reasoner, SomaClient, ToolSpec};
use serde_json::json;

#[tokio::main]
async fn main() -> Result<()> {
    let soma = SomaClient::from_env();
    println!(
        "engine: {} @ {}",
        soma.config().model,
        soma.config().base_url
    );

    // 1) Plain chat.
    println!("\n[1] plain chat");
    let resp = soma
        .generate(ChatRequest::new(vec![
            Message::system("You are terse. Answer in one word."),
            Message::user("What is the capital of France?"),
        ]))
        .await?;
    println!("  content: {:?}", resp.content);
    println!("  finish:  {:?}", resp.finish_reason);

    // 2) Tool call — advertise a tool and see if the model invokes it.
    println!("\n[2] tool call");
    let weather = ToolSpec {
        name: "get_weather".into(),
        description: "Get the current weather for a city.".into(),
        parameters: json!({
            "type": "object",
            "properties": { "city": { "type": "string", "description": "City name" } },
            "required": ["city"]
        }),
    };
    let resp = soma
        .generate(
            ChatRequest::new(vec![Message::user(
                "What's the weather in Berlin right now?",
            )])
            .with_tools(vec![weather]),
        )
        .await?;
    println!("  content:    {:?}", resp.content);
    println!("  finish:     {:?}", resp.finish_reason);
    println!("  tool_calls: {} call(s)", resp.tool_calls.len());
    for tc in &resp.tool_calls {
        println!("    → {}({})", tc.name, tc.arguments);
    }

    Ok(())
}
