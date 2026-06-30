//! Latent inspection: turn captured activations into research signals.
//!
//! Viz roadmap (SPEC.md §10): (1) L2-norm per layer → (2) cosine-diff of two
//! snapshots → (3) heatmap. (1) and (2) live here; (3) is post-MVP.

use crate::backend::LayerActivations;
use anyhow::{ensure, Result};

/// L2 norm of each layer's hidden-state vector. The first inspection signal:
/// shows the "shape" of the latent state across depth.
pub fn l2_norm_per_layer(act: &LayerActivations) -> Vec<f32> {
    act.per_layer
        .iter()
        .map(|v| v.iter().map(|x| x * x).sum::<f32>().sqrt())
        .collect()
}

/// Per-layer cosine similarity between two activation snapshots. Values near
/// 1.0 mean the layer's latent state barely diverged; lower means the branches
/// drifted apart at that depth.
pub fn cosine_diff(a: &LayerActivations, b: &LayerActivations) -> Result<Vec<f32>> {
    ensure!(
        a.per_layer.len() == b.per_layer.len(),
        "layer count mismatch: {} vs {}",
        a.per_layer.len(),
        b.per_layer.len()
    );
    a.per_layer
        .iter()
        .zip(&b.per_layer)
        .map(|(x, y)| -> Result<f32> {
            ensure!(x.len() == y.len(), "hidden-dim mismatch: {} vs {}", x.len(), y.len());
            let dot: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
            let nx: f32 = x.iter().map(|p| p * p).sum::<f32>().sqrt();
            let ny: f32 = y.iter().map(|q| q * q).sum::<f32>().sqrt();
            Ok(if nx == 0.0 || ny == 0.0 { 0.0 } else { dot / (nx * ny) })
        })
        .collect()
}
