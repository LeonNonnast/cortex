//! The MCP layer: the `initialize` handshake, `tools/list`, `tools/call` and
//! `ping`, on top of the JSON-RPC transport. Engram semantics live behind the
//! [`Tools`] trait so this layer stays a generic MCP shell.

use crate::jsonrpc::{Handler, Outcome, Request, Response, INVALID_PARAMS, METHOD_NOT_FOUND};
use serde_json::{json, Value};

/// The MCP protocol revision we speak. We echo back the client's requested
/// version when present (spec: agree on a shared version), else advertise this.
const PROTOCOL_VERSION: &str = "2024-11-05";

/// One tool as advertised in `tools/list`.
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    /// JSON Schema for the tool's arguments (a JSON object).
    pub input_schema: Value,
}

/// A tool call either yields human/agent-readable text or fails with a message
/// that is surfaced to the model as an in-band tool error (`isError: true`).
pub type ToolResult = Result<String, String>;

/// The engram capability surface. Implemented by the engine; kept free of any
/// MCP/JSON-RPC detail so it is trivially unit-testable.
pub trait Tools {
    fn list(&self) -> Vec<ToolSpec>;
    fn call(&mut self, name: &str, args: &Value) -> ToolResult;
}

pub struct Server<T: Tools> {
    tools: T,
    server_name: String,
    server_version: String,
}

impl<T: Tools> Server<T> {
    pub fn new(tools: T, server_name: impl Into<String>, server_version: impl Into<String>) -> Self {
        Server {
            tools,
            server_name: server_name.into(),
            server_version: server_version.into(),
        }
    }

    fn initialize(&self, params: &Value) -> Value {
        let version = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or(PROTOCOL_VERSION)
            .to_string();
        json!({
            "protocolVersion": version,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": self.server_name, "version": self.server_version },
        })
    }

    fn tools_list(&self) -> Value {
        let tools: Vec<Value> = self
            .tools
            .list()
            .into_iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": t.input_schema,
                })
            })
            .collect();
        json!({ "tools": tools })
    }

    fn tools_call(&mut self, params: &Value) -> Result<Value, (i32, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((INVALID_PARAMS, "missing tool name".to_string()))?;
        let args = params.get("arguments").cloned().unwrap_or(json!({}));
        // Tool execution errors are reported IN-BAND (isError: true) so the model
        // can see and react to them — only malformed calls become RPC errors.
        let (text, is_error) = match self.tools.call(name, &args) {
            Ok(text) => (text, false),
            Err(msg) => (msg, true),
        };
        Ok(json!({
            "content": [{ "type": "text", "text": text }],
            "isError": is_error,
        }))
    }
}

impl<T: Tools> Handler for Server<T> {
    fn handle(&mut self, req: Request) -> Outcome {
        // Notifications (no id) get no response, whatever the method.
        let id = match req.id {
            Some(id) => id,
            None => {
                if req.method == "notifications/cancelled" {
                    // nothing to cancel in this synchronous server
                }
                return Outcome::Silent;
            }
        };

        let resp = match req.method.as_str() {
            "initialize" => Response::ok(id, self.initialize(&req.params)),
            "ping" => Response::ok(id, json!({})),
            "tools/list" => Response::ok(id, self.tools_list()),
            "tools/call" => match self.tools_call(&req.params) {
                Ok(result) => Response::ok(id, result),
                Err((code, msg)) => Response::err(id, code, msg),
            },
            other => Response::err(id, METHOD_NOT_FOUND, format!("method not found: {other}")),
        };
        Outcome::Reply(resp)
    }
}
