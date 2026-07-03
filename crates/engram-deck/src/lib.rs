//! engram-deck — the shared Flight Deck engine.
//!
//! A Flight Deck frontend (SPEC §4) is just a transport wrapped around one thing:
//! the [`Engine`], which turns the engram Tap surface (snapshot / branch / resume
//! / tree / diff / probe / run) into a set of named [`Tools`] over a single,
//! reused backend. The MCP deck (`engram-mcp`, JSON-RPC over stdio) and the Web
//! deck (`engram-web`, HTTP) both import this crate and differ only in transport
//! — proving the core/frontend split without duplicating orchestration.

pub mod tools;

pub use tools::{Engine, ToolResult, ToolSpec, Tools};
