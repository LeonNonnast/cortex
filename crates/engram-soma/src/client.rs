use anyhow::{Context, Result};
use async_openai::{
    config::OpenAIConfig,
    types::chat::{
        ChatCompletionMessageToolCall, ChatCompletionMessageToolCalls,
        ChatCompletionRequestAssistantMessageArgs, ChatCompletionRequestMessage,
        ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestToolMessageArgs,
        ChatCompletionRequestUserMessageArgs, ChatCompletionTool, ChatCompletionTools,
        CreateChatCompletionRequestArgs, FunctionCall, FunctionObject, ResponseFormat,
        ResponseFormatJsonSchema,
    },
    Client,
};
use async_trait::async_trait;
use serde_json::Value;

use crate::{ChatRequest, ChatResponse, Message, Reasoner, Role, SomaConfig, ToolCall};

/// OpenAI-compatible reasoner client (Ollama/vLLM).
pub struct SomaClient {
    client: Client<OpenAIConfig>,
    cfg: SomaConfig,
}

impl SomaClient {
    pub fn new(cfg: SomaConfig) -> Self {
        let oa = OpenAIConfig::new()
            .with_api_base(cfg.base_url.clone())
            .with_api_key(cfg.api_key.clone());
        Self {
            client: Client::with_config(oa),
            cfg,
        }
    }

    /// Build from `SOMA_*` env vars (see [`SomaConfig::from_env`]).
    pub fn from_env() -> Self {
        Self::new(SomaConfig::from_env())
    }

    pub fn config(&self) -> &SomaConfig {
        &self.cfg
    }
}

#[async_trait]
impl Reasoner for SomaClient {
    async fn generate(&self, req: ChatRequest) -> Result<ChatResponse> {
        let mut builder = CreateChatCompletionRequestArgs::default();
        builder
            .model(self.cfg.model.clone())
            .messages(to_openai_messages(&req.messages)?);

        if let Some(t) = self.cfg.temperature {
            builder.temperature(t);
        }
        if let Some(mt) = self.cfg.max_tokens {
            builder.max_completion_tokens(mt);
        }
        if !req.tools.is_empty() {
            let tools: Vec<ChatCompletionTools> = req
                .tools
                .iter()
                .map(|t| {
                    ChatCompletionTools::Function(ChatCompletionTool {
                        function: FunctionObject {
                            name: t.name.clone(),
                            description: Some(t.description.clone()),
                            parameters: Some(t.parameters.clone()),
                            strict: None,
                        },
                    })
                })
                .collect();
            builder.tools(tools);
        }
        if let Some(js) = &req.json_schema {
            builder.response_format(ResponseFormat::JsonSchema {
                json_schema: ResponseFormatJsonSchema {
                    description: None,
                    name: js.name.clone(),
                    schema: js.schema.clone(),
                    strict: Some(js.strict),
                },
            });
        }

        let request = builder.build().context("building chat request")?;
        let resp = self
            .client
            .chat()
            .create(request)
            .await
            .context("soma chat completion request failed")?;

        let choice = resp
            .choices
            .into_iter()
            .next()
            .context("reasoner returned no choices")?;
        let msg = choice.message;

        let tool_calls = msg
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .filter_map(|tc| match tc {
                ChatCompletionMessageToolCalls::Function(f) => Some(parse_tool_call(f)),
                // Custom (grammar) tool calls are not used by our tool surface.
                _ => None,
            })
            .collect();

        Ok(ChatResponse {
            content: msg.content,
            tool_calls,
            finish_reason: choice
                .finish_reason
                .map(|f| format!("{f:?}").to_lowercase()),
        })
    }
}

fn parse_tool_call(f: ChatCompletionMessageToolCall) -> ToolCall {
    let raw = f.function.arguments;
    // Models may emit invalid JSON; keep the raw string rather than dropping it.
    let arguments = serde_json::from_str(&raw).unwrap_or(Value::String(raw));
    ToolCall {
        id: f.id,
        name: f.function.name,
        arguments,
    }
}

fn to_openai_messages(msgs: &[Message]) -> Result<Vec<ChatCompletionRequestMessage>> {
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let converted: ChatCompletionRequestMessage = match m.role {
            Role::System => ChatCompletionRequestSystemMessageArgs::default()
                .content(m.content.clone())
                .build()?
                .into(),
            Role::User => ChatCompletionRequestUserMessageArgs::default()
                .content(m.content.clone())
                .build()?
                .into(),
            Role::Assistant => {
                let mut b = ChatCompletionRequestAssistantMessageArgs::default();
                if !m.content.is_empty() {
                    b.content(m.content.clone());
                }
                if !m.tool_calls.is_empty() {
                    let tcs: Vec<ChatCompletionMessageToolCalls> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            ChatCompletionMessageToolCalls::Function(
                                ChatCompletionMessageToolCall {
                                    id: tc.id.clone(),
                                    function: FunctionCall {
                                        name: tc.name.clone(),
                                        arguments: tc.arguments.to_string(),
                                    },
                                },
                            )
                        })
                        .collect();
                    b.tool_calls(tcs);
                }
                b.build()?.into()
            }
            Role::Tool => {
                let id = m
                    .tool_call_id
                    .clone()
                    .context("tool message is missing tool_call_id")?;
                ChatCompletionRequestToolMessageArgs::default()
                    .content(m.content.clone())
                    .tool_call_id(id)
                    .build()?
                    .into()
            }
        };
        out.push(converted);
    }
    Ok(out)
}
