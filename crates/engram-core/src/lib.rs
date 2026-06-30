//! engram-core — backend-agnostic runtime contract & orchestration.
//!
//! This crate is the stable spine of engram. It deliberately depends on **no**
//! inference engine (candle, llama.cpp, …). Backends implement the [`Backend`]
//! trait; latent activations cross that boundary as plain `f32` vectors, so the
//! core never sees an engine-specific tensor type.
//!
//! Layering (see SPEC.md §4):
//!   Flight Deck (CLI/Web/MCP)  ->  engram-Protokoll (Tap)  ->  engram-core  ->  Backend

pub mod backend;
pub mod controller;
pub mod inspector;
pub mod protocol;
pub mod snapshot;
pub mod state;
pub mod telemetry;

pub use backend::{
    Backend, Compression, CompressionStats, Device, LayerActivations, RuntimeState, SamplerConfig,
    StepResult,
};
pub use controller::{Controller, GenerateOutput};
pub use protocol::Event;
pub use telemetry::{Bus, Observer};

/// Snapshot serialization schema version. Bumped on breaking format changes.
pub const SNAPSHOT_SCHEMA_VERSION: u32 = 2;
