//! engram-soma — the "soma" reasoner.
//!
//! An OpenAI-compatible chat client (Ollama today, vLLM on bigger hardware)
//! behind a transport-agnostic [`Reasoner`] trait. The engine underneath is
//! swappable via [`SomaConfig::base_url`] with no code change.
//!
//! Deliberately NOT an engram `Backend`: a serving engine cannot expose an
//! opaque KV snapshot, so `soma` does not implement `get_state`/`set_state`.
//! True latent snapshot/branch/gist lives in `engram-backend-candle`.
//! See `docs/impl-plan-soma-agent.md` §1.1 / §2.

mod client;
mod config;

pub use client::SomaClient;
pub use config::SomaConfig;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Role of a message in the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A single conversation message (transport-agnostic).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    /// Text content. May be empty for an assistant turn that only carries tool calls.
    #[serde(default)]
    pub content: String,
    /// Tool calls emitted by the assistant (only meaningful when `role == Assistant`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For `role == Tool`: the id of the tool call this message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
    /// An assistant turn that only issues tool calls (no visible text).
    pub fn assistant_tool_calls(tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: String::new(),
            tool_calls,
            tool_call_id: None,
        }
    }
    /// The result of executing a tool, fed back to the model.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_calls: vec![],
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// A tool advertised to the model. `parameters` is a JSON Schema object
/// (e.g. produced by `schemars` in `engram-agent`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// A tool call the model wants to make. `arguments` is the parsed JSON payload
/// (falls back to a JSON string if the model emitted invalid JSON).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// Structured-output constraint — maps to Ollama/vLLM JSON-schema guided decoding
/// (`response_format: json_schema`).
#[derive(Debug, Clone)]
pub struct JsonSchemaSpec {
    pub name: String,
    pub schema: Value,
    pub strict: bool,
}

/// A request to the reasoner.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub json_schema: Option<JsonSchemaSpec>,
}

impl ChatRequest {
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            tools: vec![],
            json_schema: None,
        }
    }
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }
    pub fn with_json_schema(mut self, schema: JsonSchemaSpec) -> Self {
        self.json_schema = Some(schema);
        self
    }
}

/// The reasoner's reply.
#[derive(Debug, Clone)]
pub struct ChatResponse {
    /// Visible text (None if the turn was purely tool calls).
    pub content: Option<String>,
    /// Tool calls the model wants executed.
    pub tool_calls: Vec<ToolCall>,
    /// e.g. "stop", "tool_calls", "length".
    pub finish_reason: Option<String>,
}

/// A chat reasoner backed by some OpenAI-compatible engine.
#[async_trait]
pub trait Reasoner: Send + Sync {
    async fn generate(&self, req: ChatRequest) -> anyhow::Result<ChatResponse>;
}

/// Share one reasoner across an [`crate::Reasoner`]-by-value consumer (e.g. an
/// agent loop) and an `Arc`-holding one (e.g. a router) without cloning the
/// underlying client.
#[async_trait]
impl<T: Reasoner + ?Sized> Reasoner for std::sync::Arc<T> {
    async fn generate(&self, req: ChatRequest) -> anyhow::Result<ChatResponse> {
        (**self).generate(req).await
    }
}
