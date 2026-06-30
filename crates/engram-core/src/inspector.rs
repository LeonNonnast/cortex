//! Latent inspection: turn captured activations into research signals.
//!
//! Viz roadmap (SPEC.md §10): (1) L2-norm per layer → (2) cosine-diff of two
//! snapshots → (3) heatmap. (1) and (2) live here; (3) is post-MVP.
//!
//! It also hosts the **fidelity** metrics (softmax + KL divergence) that compare
//! two runs' next-token distributions — the yardstick for "did a restored (and
//! later: compressed) state preserve the model's understanding?" (SPEC.md §11).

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

/// Numerically-stable softmax of raw logits → a probability distribution.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let maxv = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|l| (l - maxv).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 {
        for e in exps.iter_mut() {
            *e /= sum;
        }
    }
    exps
}

/// Kullback–Leibler divergence `KL(p || q)` in nats, accumulated in f64 for
/// stability. `p`/`q` are probability distributions (e.g. from [`softmax`]) over
/// the same support. Terms with `p_i == 0` contribute nothing; `q_i` is floored
/// to a tiny epsilon so a zero there can't produce a non-finite result.
///
/// In the fidelity harness, `p` is the uninterrupted ("ground-truth") run and
/// `q` is the restored/compressed run: 0 means the distributions are identical
/// (the state lost nothing), larger means the restored run drifted.
pub fn kl_divergence(p: &[f32], q: &[f32]) -> Result<f32> {
    ensure!(p.len() == q.len(), "distribution length mismatch: {} vs {}", p.len(), q.len());
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 0.0 {
            let pi = pi as f64;
            let qi = (qi as f64).max(1e-12);
            kl += pi * (pi.ln() - qi.ln());
        }
    }
    // Tiny negative values can appear from float error when p ≈ q; clamp to 0.
    Ok((kl.max(0.0)) as f32)
}

/// Index of the largest value (argmax) — the greedy next token of a distribution.
pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv {
                (i, x)
            } else {
                (bi, bv)
            }
        })
        .0
}
