//! Vendored + instrumented Qwen2 forward pass.
//!
//! Adapted from `candle-transformers` 0.11.0 (`models/qwen2.rs`, Apache-2.0 /
//! MIT). Two engram-specific changes vs. upstream:
//!   1. internal `with_tracing`/`utils::repeat_kv` deps replaced with plain
//!      `candle_nn` + a local `repeat_kv`, so the file is self-contained;
//!   2. `Model::forward` captures the **last-token hidden state after every
//!      layer** into `captured`, exposed via [`ModelForCausalLM::last_activations`].
//!      This is the per-layer latent introspection engram is built around — it
//!      is the reason we own the forward instead of using a black-box backend.

use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};
use candle_nn::{Activation, VarBuilder};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub max_window_layers: usize,
    pub tie_word_embeddings: bool,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub use_sliding_window: bool,
    pub hidden_act: Activation,
}

/// Grouped-query-attention head expansion (replaces `candle_transformers::utils::repeat_kv`).
fn repeat_kv(xs: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        Ok(xs)
    } else {
        let (b_sz, n_kv_head, seq_len, head_dim) = xs.dims4()?;
        xs.unsqueeze(2)?
            .expand((b_sz, n_kv_head, n_rep, seq_len, head_dim))?
            .reshape((b_sz, n_kv_head * n_rep, seq_len, head_dim))
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    sin: Tensor,
    cos: Tensor,
}

impl RotaryEmbedding {
    fn new(dtype: DType, cfg: &Config, dev: &Device) -> Result<Self> {
        let dim = cfg.hidden_size / cfg.num_attention_heads;
        let max_seq_len = cfg.max_position_embeddings;
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / cfg.rope_theta.powf(i as f64 / dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (1, inv_freq_len), dev)?.to_dtype(dtype)?;
        let t = Tensor::arange(0u32, max_seq_len as u32, dev)?
            .to_dtype(dtype)?
            .reshape((max_seq_len, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        Ok(Self {
            sin: freqs.sin()?,
            cos: freqs.cos()?,
        })
    }

    fn apply_rotary_emb_qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        seqlen_offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (_b_sz, _h, seq_len, _n_embd) = q.dims4()?;
        let cos = self.cos.narrow(0, seqlen_offset, seq_len)?;
        let sin = self.sin.narrow(0, seqlen_offset, seq_len)?;
        let q_embed = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
        let k_embed = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
        Ok((q_embed, k_embed))
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
struct MLP {
    gate_proj: candle_nn::Linear,
    up_proj: candle_nn::Linear,
    down_proj: candle_nn::Linear,
    act_fn: Activation,
}

impl MLP {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let intermediate_sz = cfg.intermediate_size;
        let gate_proj = candle_nn::linear_no_bias(hidden_sz, intermediate_sz, vb.pp("gate_proj"))?;
        let up_proj = candle_nn::linear_no_bias(hidden_sz, intermediate_sz, vb.pp("up_proj"))?;
        let down_proj = candle_nn::linear_no_bias(intermediate_sz, hidden_sz, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn: cfg.hidden_act,
        })
    }
}

impl Module for MLP {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = xs.apply(&self.gate_proj)?.apply(&self.act_fn)?;
        let rhs = xs.apply(&self.up_proj)?;
        (lhs * rhs)?.apply(&self.down_proj)
    }
}

#[derive(Debug, Clone)]
struct Attention {
    q_proj: candle_nn::Linear,
    k_proj: candle_nn::Linear,
    v_proj: candle_nn::Linear,
    o_proj: candle_nn::Linear,
    num_heads: usize,
    num_kv_heads: usize,
    num_kv_groups: usize,
    head_dim: usize,
    hidden_size: usize,
    rotary_emb: Arc<RotaryEmbedding>,
    kv_cache: Option<(Tensor, Tensor)>,
    /// Per-key attention mass from the last multi-token (prefill) forward:
    /// `last_importance[j]` = total attention every query/head paid to key
    /// position `j`. The H2O eviction signal — captured only at prefill.
    last_importance: Option<Vec<f32>>,
}

impl Attention {
    fn new(rotary_emb: Arc<RotaryEmbedding>, cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let num_kv_groups = num_heads / num_kv_heads;
        let head_dim = hidden_sz / num_heads;
        let q_proj = candle_nn::linear(hidden_sz, num_heads * head_dim, vb.pp("q_proj"))?;
        let k_proj = candle_nn::linear(hidden_sz, num_kv_heads * head_dim, vb.pp("k_proj"))?;
        let v_proj = candle_nn::linear(hidden_sz, num_kv_heads * head_dim, vb.pp("v_proj"))?;
        let o_proj = candle_nn::linear_no_bias(num_heads * head_dim, hidden_sz, vb.pp("o_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads,
            num_kv_heads,
            num_kv_groups,
            head_dim,
            hidden_size: hidden_sz,
            rotary_emb,
            kv_cache: None,
            last_importance: None,
        })
    }

    fn forward(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        seqlen_offset: usize,
    ) -> Result<Tensor> {
        let (b_sz, q_len, _) = xs.dims3()?;

        let query_states = self.q_proj.forward(xs)?;
        let key_states = self.k_proj.forward(xs)?;
        let value_states = self.v_proj.forward(xs)?;

        let query_states = query_states
            .reshape((b_sz, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let key_states = key_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let value_states = value_states
            .reshape((b_sz, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let (query_states, key_states) =
            self.rotary_emb
                .apply_rotary_emb_qkv(&query_states, &key_states, seqlen_offset)?;

        let (key_states, value_states) = match &self.kv_cache {
            None => (key_states, value_states),
            Some((prev_k, prev_v)) => {
                let key_states = Tensor::cat(&[prev_k, &key_states], 2)?;
                let value_states = Tensor::cat(&[prev_v, &value_states], 2)?;
                (key_states, value_states)
            }
        };
        self.kv_cache = Some((key_states.clone(), value_states.clone()));

        let key_states = repeat_kv(key_states, self.num_kv_groups)?.contiguous()?;
        let value_states = repeat_kv(value_states, self.num_kv_groups)?.contiguous()?;

        let attn_output = {
            let scale = 1f64 / f64::sqrt(self.head_dim as f64);
            let attn_weights = (query_states.matmul(&key_states.transpose(2, 3)?)? * scale)?;

            let attn_weights = match attention_mask {
                None => attn_weights,
                Some(mask) => attn_weights.broadcast_add(mask)?,
            };
            // NB: candle 0.11's `softmax_last_dim` has no backward op, which
            // severs the autograd graph through attention (blocked L3 learned
            // steering). `log_softmax(x).exp()` is numerically equivalent AND
            // differentiable, so gradients flow through the forward.
            let attn_weights = candle_nn::ops::log_softmax(&attn_weights, D::Minus1)?.exp()?;
            if q_len > 1 {
                // Accumulate per-key attention mass over [batch, heads, query] →
                // [kv_len]. Only meaningful at prefill; left untouched on single
                // token steps so it keeps reflecting the document.
                let imp = attn_weights.sum(0)?.sum(0)?.sum(0)?.to_dtype(DType::F32)?;
                self.last_importance = Some(imp.to_vec1::<f32>()?);
            }
            attn_weights.matmul(&value_states)?
        };
        attn_output
            .transpose(1, 2)?
            .reshape((b_sz, q_len, self.hidden_size))?
            .apply(&self.o_proj)
    }

    fn clear_kv_cache(&mut self) {
        self.kv_cache = None
    }

    fn kv_cache(&self) -> Option<&(Tensor, Tensor)> {
        self.kv_cache.as_ref()
    }

    fn set_kv_cache(&mut self, kv: Option<(Tensor, Tensor)>) {
        self.kv_cache = kv;
    }
}

/// Differentiable RMSNorm. candle 0.11's fused `rms_norm` op has no backward
/// (it severs autograd — see the softmax note), so we implement it from
/// primitive ops that do. Computes in F32 (matching Qwen's reference) and casts
/// back. Numerically equivalent to the fused op for inference.
#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { weight: vb.get(size, "weight")?, eps })
    }
}

impl Module for RmsNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let xf = if orig == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = xf.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let normed = if orig == DType::F32 { normed } else { normed.to_dtype(orig)? };
        normed.broadcast_mul(&self.weight)
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    self_attn: Attention,
    mlp: MLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl DecoderLayer {
    fn new(rotary_emb: Arc<RotaryEmbedding>, cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let self_attn = Attention::new(rotary_emb, cfg, vb.pp("self_attn"))?;
        let mlp = MLP::new(cfg, vb.pp("mlp"))?;
        let input_layernorm =
            RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let post_attention_layernorm = RmsNorm::new(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    fn forward(
        &mut self,
        xs: &Tensor,
        attention_mask: Option<&Tensor>,
        seqlen_offset: usize,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self.self_attn.forward(&xs, attention_mask, seqlen_offset)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let xs = xs.apply(&self.post_attention_layernorm)?.apply(&self.mlp)?;
        residual + xs
    }

    fn clear_kv_cache(&mut self) {
        self.self_attn.clear_kv_cache()
    }

    fn kv_cache(&self) -> Option<&(Tensor, Tensor)> {
        self.self_attn.kv_cache()
    }

    fn set_kv_cache(&mut self, kv: Option<(Tensor, Tensor)>) {
        self.self_attn.set_kv_cache(kv)
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    embed_tokens: candle_nn::Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    sliding_window: usize,
    device: Device,
    dtype: DType,
    /// engram instrumentation: last-token hidden state after embedding (index 0)
    /// and after each decoder layer (1..=num_layers), as 1-D F32 tensors.
    captured: Vec<Tensor>,
    /// Latent-state steering: after decoder layer `L`, add `alpha · v` to the
    /// residual stream (`v` is `[1, 1, hidden]`, broadcast over positions). This
    /// is the off-text-manifold edit — no prompt corresponds to it.
    steering: Option<(usize, Tensor, f64)>,
}

/// Extract the hidden-state row of the **last** sequence position for batch 0,
/// as a 1-D F32 tensor `[hidden_size]`.
fn last_token_row(xs: &Tensor) -> Result<Tensor> {
    let (_b, seq, _h) = xs.dims3()?;
    xs.i((0, seq - 1))?.to_dtype(DType::F32)?.contiguous()
}

impl Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens =
            candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;
        let rotary_emb = Arc::new(RotaryEmbedding::new(vb.dtype(), cfg, vb_m.device())?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb_m.pp("layers");
        for layer_idx in 0..cfg.num_hidden_layers {
            let layer = DecoderLayer::new(rotary_emb.clone(), cfg, vb_l.pp(layer_idx))?;
            layers.push(layer)
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            sliding_window: cfg.sliding_window,
            device: vb.device().clone(),
            dtype: vb.dtype(),
            captured: Vec::new(),
            steering: None,
        })
    }

    fn prepare_causal_attention_mask(
        &self,
        b_size: usize,
        tgt_len: usize,
        seqlen_offset: usize,
    ) -> Result<Tensor> {
        let mask: Vec<_> = (0..tgt_len)
            .flat_map(|i| {
                (0..tgt_len).map(move |j| {
                    if i < j || j + self.sliding_window < i {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
            })
            .collect();
        let mask = Tensor::from_slice(&mask, (tgt_len, tgt_len), &self.device)?;
        let mask = if seqlen_offset > 0 {
            let mask0 = Tensor::zeros((tgt_len, seqlen_offset), self.dtype, &self.device)?;
            Tensor::cat(&[&mask0, &mask], D::Minus1)?
        } else {
            mask
        };
        mask.expand((b_size, 1, tgt_len, tgt_len + seqlen_offset))?
            .to_dtype(self.dtype)
    }

    pub fn forward(&mut self, input_ids: &Tensor, seqlen_offset: usize) -> Result<Tensor> {
        let (b_size, seq_len) = input_ids.dims2()?;
        let attention_mask: Option<Tensor> = if seq_len <= 1 {
            None
        } else {
            Some(self.prepare_causal_attention_mask(b_size, seq_len, seqlen_offset)?)
        };
        let mut captured: Vec<Tensor> = Vec::with_capacity(self.layers.len() + 1);
        let mut xs = self.embed_tokens.forward(input_ids)?;
        captured.push(last_token_row(&xs)?);
        for (i, layer) in self.layers.iter_mut().enumerate() {
            xs = layer.forward(&xs, attention_mask.as_ref(), seqlen_offset)?;
            // Latent-state steering: inject the edit into the residual stream.
            // Explicit broadcast_as + add (rather than broadcast_add) so the
            // autograd graph propagates the gradient back to `v` when it is a
            // trainable Var (L3 learned steering).
            if let Some((l, v, alpha)) = &self.steering {
                if i == *l {
                    xs = xs.broadcast_add(&(v * *alpha)?)?;
                }
            }
            captured.push(last_token_row(&xs)?);
        }
        self.captured = captured;
        xs.apply(&self.norm)
    }

    pub fn clear_kv_cache(&mut self) {
        for layer in self.layers.iter_mut() {
            layer.clear_kv_cache()
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Export each decoder layer's KV-cache `(k, v)` for snapshotting.
    pub fn export_kv(&self) -> Vec<Option<(Tensor, Tensor)>> {
        self.layers
            .iter()
            .map(|l| l.kv_cache().map(|(k, v)| (k.clone(), v.clone())))
            .collect()
    }

    /// Per-layer key-importance from the last prefill (per kv position). A layer
    /// is an empty vec if it has not run a multi-token forward.
    pub fn kv_importance(&self) -> Vec<Vec<f32>> {
        self.layers
            .iter()
            .map(|l| l.self_attn.last_importance.clone().unwrap_or_default())
            .collect()
    }

    /// Set (or clear) residual steering: after layer `l`, add `alpha · v`.
    /// `v` is a 1-D `[hidden]` tensor; it is reshaped/cast to match the model.
    pub fn set_steering(&mut self, steering: Option<(usize, Tensor, f64)>) -> Result<()> {
        self.steering = match steering {
            Some((l, v, alpha)) => {
                let h = v.elem_count();
                // reshape is differentiable; only cast/move when actually needed,
                // so an autograd graph (CPU/F32 training) is preserved verbatim.
                let mut v = v.reshape((1, 1, h))?;
                if v.dtype() != self.dtype {
                    v = v.to_dtype(self.dtype)?;
                }
                if !v.device().same_device(&self.device) {
                    v = v.to_device(&self.device)?;
                }
                Some((l, v, alpha))
            }
            None => None,
        };
        Ok(())
    }

    /// Store a steering tensor verbatim (already `[1,1,hidden]`, right dtype/
    /// device). Unlike `set_steering` it does not reshape/cast/clone — so an
    /// autograd graph on the passed tensor reaches its source `Var` intact.
    pub fn set_steering_raw(&mut self, steering: Option<(usize, Tensor, f64)>) {
        self.steering = steering;
    }

    /// Restore each decoder layer's KV-cache. `kvs.len()` must equal the layer
    /// count — otherwise `zip` would silently leave trailing layers stale.
    pub fn import_kv(&mut self, kvs: Vec<Option<(Tensor, Tensor)>>) {
        assert_eq!(
            kvs.len(),
            self.layers.len(),
            "import_kv: kv count {} != layer count {}",
            kvs.len(),
            self.layers.len()
        );
        for (layer, kv) in self.layers.iter_mut().zip(kvs) {
            layer.set_kv_cache(kv);
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelForCausalLM {
    base_model: Model,
    lm_head: candle_nn::Linear,
}

impl ModelForCausalLM {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let base_model = Model::new(cfg, vb.clone())?;
        let lm_head = if vb.contains_tensor("lm_head.weight") {
            candle_nn::linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        } else {
            candle_nn::Linear::new(base_model.embed_tokens.embeddings().clone(), None)
        };
        Ok(Self { base_model, lm_head })
    }

    /// Forward the prompt/token and return logits `[b, 1, vocab]` for the last
    /// position. Per-layer activations from this pass are available via
    /// [`Self::last_activations`].
    pub fn forward(&mut self, input_ids: &Tensor, seqlen_offset: usize) -> Result<Tensor> {
        let (_b_size, seq_len) = input_ids.dims2()?;
        self.base_model
            .forward(input_ids, seqlen_offset)?
            .narrow(1, seq_len - 1, 1)?
            .apply(&self.lm_head)
    }

    /// Last-token hidden states captured during the most recent forward:
    /// index 0 = embedding output, 1..=num_layers = each decoder layer.
    pub fn last_activations(&self) -> &[Tensor] {
        &self.base_model.captured
    }

    pub fn clear_kv_cache(&mut self) {
        self.base_model.clear_kv_cache()
    }

    pub fn export_kv(&self) -> Vec<Option<(Tensor, Tensor)>> {
        self.base_model.export_kv()
    }

    pub fn kv_importance(&self) -> Vec<Vec<f32>> {
        self.base_model.kv_importance()
    }

    pub fn set_steering(&mut self, steering: Option<(usize, Tensor, f64)>) -> Result<()> {
        self.base_model.set_steering(steering)
    }

    pub fn set_steering_raw(&mut self, steering: Option<(usize, Tensor, f64)>) {
        self.base_model.set_steering_raw(steering)
    }

    pub fn import_kv(&mut self, kvs: Vec<Option<(Tensor, Tensor)>>) {
        self.base_model.import_kv(kvs)
    }
}
