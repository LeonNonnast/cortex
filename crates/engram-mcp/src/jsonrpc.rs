//! Minimal JSON-RPC 2.0 over stdio — the MCP stdio transport.
//!
//! MCP's stdio transport frames each message as a single line of JSON delimited
//! by a newline (messages MUST NOT contain embedded newlines). No Content-Length
//! framing (that's LSP). So a hand-rolled `BufRead::read_line` loop over stdin,
//! writing one compact JSON line per response to stdout, is the whole transport
//! — no async runtime, no external SDK. Logs go to stderr so they never corrupt
//! the protocol stream on stdout.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{BufRead, Write};

/// A JSON-RPC 2.0 request or notification (notifications omit `id`).
#[derive(Debug, Deserialize)]
pub struct Request {
    #[allow(dead_code)]
    pub jsonrpc: String,
    /// Absent for notifications (which get no response).
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Serialize)]
pub struct Response {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

#[derive(Debug, Serialize)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

// Standard JSON-RPC 2.0 error codes (the subset this server emits).
pub const PARSE_ERROR: i32 = -32700;
pub const METHOD_NOT_FOUND: i32 = -32601;
pub const INVALID_PARAMS: i32 = -32602;
pub const INTERNAL_ERROR: i32 = -32603;

impl Response {
    pub fn ok(id: Value, result: Value) -> Self {
        Response { jsonrpc: "2.0", id, result: Some(result), error: None }
    }

    pub fn err(id: Value, code: i32, message: impl Into<String>) -> Self {
        Response {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(RpcError { code, message: message.into(), data: None }),
        }
    }
}

/// How a handler chooses to answer one inbound message. Shutdown is implicit:
/// when the client closes stdin the read loop hits EOF and returns.
pub enum Outcome {
    /// Send this response back on stdout.
    Reply(Response),
    /// A notification (no `id`) or otherwise silent — send nothing.
    Silent,
}

/// Anything that can turn a parsed request into an outcome. The MCP layer
/// implements this; the transport stays oblivious to engram semantics.
pub trait Handler {
    fn handle(&mut self, req: Request) -> Outcome;
}

/// Read newline-delimited JSON-RPC from `input`, dispatch to `handler`, write
/// responses to `output`. Blocks until EOF or a shutdown outcome.
pub fn serve(
    mut handler: impl Handler,
    input: impl BufRead,
    mut output: impl Write,
) -> std::io::Result<()> {
    for line in input.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let outcome = match serde_json::from_str::<Request>(trimmed) {
            Ok(req) => handler.handle(req),
            Err(e) => Outcome::Reply(Response::err(
                Value::Null,
                PARSE_ERROR,
                format!("parse error: {e}"),
            )),
        };
        match outcome {
            Outcome::Reply(resp) => {
                let bytes = serde_json::to_string(&resp)
                    .unwrap_or_else(|e| format!(r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":{INTERNAL_ERROR},"message":"serialize error: {e}"}}}}"#));
                writeln!(output, "{bytes}")?;
                output.flush()?;
            }
            Outcome::Silent => {}
        }
    }
    Ok(())
}
