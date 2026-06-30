//! engram-backend-candle — the first inference adapter, built on `candle`.
//!
//! A vendored + instrumented Qwen2 forward pass ([`model_qwen2`]) that exposes
//! per-layer hidden states, wrapped by [`CandleBackend`] behind
//! `engram_core::Backend`.

pub mod adapter;
pub mod model_qwen2;

pub use adapter::CandleBackend;
