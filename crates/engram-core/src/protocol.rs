//! The engram-Protokoll (the "Tap"): a JSON-serializable event stream that any
//! Flight Deck frontend consumes. This is the stable boundary between the core
//! and its observers — like libpcap vs. the Wireshark viewer (SPEC.md §4).

use crate::backend::Device;
use serde::{Deserialize, Serialize};

/// A telemetry/inspection event emitted on the bus.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum Event {
    ModelLoaded {
        model_id: String,
        device: Device,
        num_layers: usize,
    },
    TokenGenerated {
        position: usize,
        token: u32,
        text: String,
    },
    /// Per-layer L2 norm of the hidden state at `position` — the first
    /// inspection signal (Viz roadmap #1).
    ActivationCaptured {
        position: usize,
        l2_per_layer: Vec<f32>,
    },
    SnapshotCreated {
        id: String,
        parent_id: Option<String>,
        position: usize,
    },
    BranchCreated {
        id: String,
        parent_id: String,
    },
}

impl Event {
    /// Serialize to a single-line JSON record (handy for CLI/log transports).
    pub fn to_json_line(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
    }
}
