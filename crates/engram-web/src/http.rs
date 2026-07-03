//! A minimal, dependency-free HTTP/1.1 server — the Web Flight Deck transport.
//!
//! Same ethos as the MCP deck's hand-rolled JSON-RPC: no framework, no async
//! runtime. A single-threaded accept loop handles one connection at a time, which
//! is exactly right here — there is one model and inference is serialized anyway,
//! so the `&mut Engine` needs no lock. Connections are `Connection: close`
//! (no keep-alive) to keep framing trivial.

use engram_deck::{Engine, Tools};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

/// The single-page Flight Deck UI, inlined at compile time (no external assets).
const INDEX_HTML: &str = include_str!("index.html");

pub struct Server {
    engine: Engine,
    model: String,
    device: String,
    dir: String,
}

impl Server {
    pub fn new(engine: Engine, model: String, device: String, dir: String) -> Self {
        Server { engine, model, device, dir }
    }

    /// Bind and serve forever (until the process is killed).
    pub fn serve(mut self, host: &str, port: u16) -> std::io::Result<()> {
        let listener = TcpListener::bind((host, port))?;
        eprintln!("[engram-web] Flight Deck on http://{host}:{port}  (model loads on first inference)");
        for stream in listener.incoming() {
            match stream {
                Ok(s) => {
                    if let Err(e) = self.handle(s) {
                        eprintln!("[engram-web] connection error: {e}");
                    }
                }
                Err(e) => eprintln!("[engram-web] accept error: {e}"),
            }
        }
        Ok(())
    }

    fn handle(&mut self, stream: TcpStream) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream);

        // --- request line: "METHOD PATH HTTP/1.1" ---
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Ok(()); // client closed
        }
        let mut parts = line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("/").to_string();

        // --- headers until blank line; we only need Content-Length ---
        let mut content_length = 0usize;
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h)? == 0 {
                break;
            }
            let h = h.trim_end();
            if h.is_empty() {
                break;
            }
            if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }

        // --- body (for POST) ---
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            reader.read_exact(&mut body)?;
        }

        let stream = reader.into_inner();
        let (status, content_type, payload) = self.route(&method, &path, &body);
        write_response(stream, status, content_type, &payload)
    }

    /// Returns (status line, content-type, body bytes).
    fn route(&mut self, method: &str, path: &str, body: &[u8]) -> (&'static str, &'static str, Vec<u8>) {
        match (method, path) {
            ("GET", "/") => ("200 OK", "text/html; charset=utf-8", INDEX_HTML.as_bytes().to_vec()),
            ("GET", "/health") => {
                let v = json!({
                    "status": "ok",
                    "model": self.model,
                    "device": self.device,
                    "dir": self.dir,
                });
                ("200 OK", "application/json", v.to_string().into_bytes())
            }
            ("GET", "/tools") => {
                let tools: Vec<Value> = self
                    .engine
                    .list()
                    .into_iter()
                    .map(|t| json!({ "name": t.name, "description": t.description, "inputSchema": t.input_schema }))
                    .collect();
                ("200 OK", "application/json", json!({ "tools": tools }).to_string().into_bytes())
            }
            ("POST", "/call") => {
                let v = self.handle_call(body);
                ("200 OK", "application/json", v.to_string().into_bytes())
            }
            ("GET", _) | ("POST", _) => (
                "404 Not Found",
                "application/json",
                json!({ "error": format!("no route for {method} {path}") }).to_string().into_bytes(),
            ),
            _ => (
                "405 Method Not Allowed",
                "application/json",
                json!({ "error": "method not allowed" }).to_string().into_bytes(),
            ),
        }
    }

    /// Dispatch a `{ "name": ..., "arguments": {...} }` tool call. Tool text is
    /// JSON, so we parse it back to embed a real object in the response.
    fn handle_call(&mut self, body: &[u8]) -> Value {
        let req: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(e) => return json!({ "ok": false, "error": format!("invalid JSON body: {e}") }),
        };
        let name = match req.get("name").and_then(Value::as_str) {
            Some(n) => n.to_string(),
            None => return json!({ "ok": false, "error": "missing 'name'" }),
        };
        let args = req.get("arguments").cloned().unwrap_or(json!({}));
        match self.engine.call(&name, &args) {
            Ok(text) => {
                let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::String(text));
                json!({ "ok": true, "result": parsed })
            }
            Err(msg) => json!({ "ok": false, "error": msg }),
        }
    }
}

fn write_response(
    mut stream: TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}
