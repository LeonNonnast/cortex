//! `CandleBackend` — implements `engram_core::Backend` on top of the vendored,
//! instrumented Qwen2 model (CPU first; CUDA when the toolkit is installed).
//!
//! Sampling is implemented here (greedy argmax + seeded temperature/top-p) so we
//! never pull in candle-transformers. Snapshot (get/set_state) lands in Slice 1.

use crate::model_qwen2::{Config, ModelForCausalLM};
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device as CandleDevice, IndexOp, Tensor, Var, D};
use candle_nn::VarBuilder;
use engram_core::backend::{
    Backend, Compression, CompressionStats, Device, LayerActivations, RuntimeState, SamplerConfig,
    StepResult,
};
use hf_hub::api::sync::Api;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::path::PathBuf;
use tokenizers::Tokenizer;

pub struct CandleBackend {
    model_id: String,
    device: CandleDevice,
    eng_device: Device,
    cfg: Config,
    model: ModelForCausalLM,
    tokenizer: Tokenizer,
    /// Number of captured activation layers = embedding + decoder layers.
    num_layers: usize,
    /// Tokens already committed to the KV-cache (= seqlen_offset for the next step).
    position: usize,
    /// Full token history (prompt + generated). Read back when snapshotting.
    token_ids: Vec<u32>,
    rng: StdRng,
    /// Seed the sampler RNG was last initialized with (stored in snapshots).
    rng_seed: u64,
    /// Number of RNG draws since seeding (one per stochastic sample). Lets a
    /// restore fast-forward the RNG so temperature>0 resume is bit-exact.
    rng_draws: u64,
}

/// Result of a learned-KV-gist run (Roadmap 4.1 / L3b).
pub struct GistReport {
    /// Mean per-position KL (nats) at each training step.
    pub losses: Vec<f32>,
    pub init_kl: f32,
    pub final_kl: f32,
    /// Mean KL after int8-per-vector quantizing the learned gist (if requested).
    pub quant_kl: Option<f32>,
    /// Gist tokens per layer actually used (min(requested, doc length)).
    pub k: usize,
    /// Full-KV positions per layer (the doc length in tokens).
    pub doc_len: usize,
    /// The full-KV run's greedy answer (teacher).
    pub teacher_answer: Vec<u32>,
    /// Per-position argmax under the final f32 gist (student).
    pub gist_answer: Vec<u32>,
    /// Per-position argmax under the quantized gist (if requested).
    pub quant_answer: Option<Vec<u32>>,
}

/// Result of an *amortized* KV-encoder run (Roadmap 4.1, the open frontier past
/// L3b/#18). Unlike the transductive gist — optimized per (doc, question) — one
/// small cross-attention encoder is trained across `train` docs and then applied
/// with a single forward pass to held-out `eval` docs. The eval numbers say
/// whether latent→latent projection *generalizes*.
pub struct EncoderReport {
    /// Mean per-doc training KL (nats) at each optimizer step.
    pub losses: Vec<f32>,
    /// Final mean KL over all train docs (encoder forward, no per-doc opt).
    pub train_kl: f32,
    /// Mean KL over held-out eval docs (encoder forward only) — the headline.
    pub eval_kl: f32,
    pub eval_exact: usize,
    pub eval_n: usize,
    pub eval_fact_hits: usize,
    pub eval_fact_total: usize,
    /// Fact-hits of the full-KV *teacher* on eval (anchor: validates the corpus —
    /// a compressed miss is only meaningful if the teacher itself answers).
    pub teacher_fact_hits: usize,
    /// Mean transductive same-doc gist KL on the eval docs (if measured) — the
    /// reference the amortized encoder is trying to approach (the "amortization gap").
    pub trans_kl: Option<f32>,
    pub trans_fact_hits: Option<usize>,
    /// Gist tokens per layer.
    pub k: usize,
    /// Mean k / doc_len over the eval docs (byte ratio vs. full KV).
    pub mean_pct: f64,
    /// Learnable encoder parameter count (query slots across layers).
    pub n_params: usize,
}

/// Per-doc teacher data precomputed once (full KV as encoder input + the
/// teacher-forced answer distributions the KL is measured against).
struct TeacherDoc {
    full_k: Vec<Tensor>,
    full_v: Vec<Tensor>,
    q_input: Tensor,
    p_teacher: Vec<Tensor>,
    h_teacher: Vec<f32>,
    teacher_answer: Vec<u32>,
    lq: usize,
    doc_len: usize,
    expect: Option<String>,
}

impl CandleBackend {
    /// Download (or use cached) weights/tokenizer/config from the HF hub and
    /// build the model on `device`. MVP loads in F32 (safe on CPU).
    pub fn load(model_id: &str, device: Device) -> Result<Self> {
        let cdevice = match device {
            Device::Cpu => CandleDevice::Cpu,
            Device::Cuda(i) => CandleDevice::new_cuda(i)
                .with_context(|| format!("init CUDA device {i} (CUDA toolkit installed?)"))?,
        };
        // CPU: F32 (safe + deterministic). CUDA: BF16 (Qwen's native dtype;
        // F32 weights would be ~6 GB and risk OOM on an 8 GB GPU).
        let dtype = match device {
            Device::Cpu => DType::F32,
            Device::Cuda(_) => DType::BF16,
        };

        let api = Api::new().context("create hf-hub api")?;
        let repo = api.model(model_id.to_string());

        let config_path = repo.get("config.json").context("fetch config.json")?;
        let tokenizer_path = repo.get("tokenizer.json").context("fetch tokenizer.json")?;
        let weight_paths = Self::resolve_weight_files(&repo)?;

        let cfg: Config = serde_json::from_slice(&std::fs::read(&config_path)?)
            .context("parse config.json into qwen2::Config")?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;

        // SAFETY: mmap of on-disk safetensors; inherited unsafe from memmap2.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&weight_paths, dtype, &cdevice)? };
        let model = ModelForCausalLM::new(&cfg, vb).context("build Qwen2 model from weights")?;

        let num_layers = cfg.num_hidden_layers + 1; // embeddings + decoder layers

        Ok(Self {
            model_id: model_id.to_string(),
            device: cdevice,
            eng_device: device,
            cfg,
            model,
            tokenizer,
            num_layers,
            position: 0,
            token_ids: Vec::new(),
            rng: StdRng::seed_from_u64(0),
            rng_seed: 0,
            rng_draws: 0,
        })
    }

    /// Single `model.safetensors` vs. sharded (`*.index.json`) — probe at runtime.
    fn resolve_weight_files(repo: &hf_hub::api::sync::ApiRepo) -> Result<Vec<PathBuf>> {
        match repo.get("model.safetensors.index.json") {
            Ok(index_path) => {
                let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
                let mut shards: std::collections::BTreeSet<String> = Default::default();
                if let Some(map) = idx.get("weight_map").and_then(|v| v.as_object()) {
                    for v in map.values() {
                        if let Some(s) = v.as_str() {
                            shards.insert(s.to_string());
                        }
                    }
                }
                if shards.is_empty() {
                    bail!("model.safetensors.index.json had no weight_map entries");
                }
                let mut paths = Vec::with_capacity(shards.len());
                for s in shards {
                    paths.push(repo.get(&s).with_context(|| format!("fetch shard {s}"))?);
                }
                Ok(paths)
            }
            Err(_) => Ok(vec![repo
                .get("model.safetensors")
                .context("fetch model.safetensors")?]),
        }
    }

    /// Read this generation's captured per-layer hidden states as plain f32s.
    fn collect_activations(&self) -> Result<LayerActivations> {
        let acts = self.model.last_activations();
        let mut per_layer = Vec::with_capacity(acts.len());
        for t in acts {
            per_layer.push(t.to_vec1::<f32>()?);
        }
        Ok(LayerActivations { per_layer, hidden_size: self.cfg.hidden_size })
    }

    /// Sample a token id from 1-D logits `[vocab]`.
    fn sample(&mut self, logits_1d: &Tensor, sampler: &SamplerConfig) -> Result<u32> {
        if sampler.is_greedy() {
            return Ok(logits_1d.argmax(D::Minus1)?.to_scalar::<u32>()?);
        }
        let mut logits = logits_1d.to_vec1::<f32>()?;
        let temp = sampler.temperature as f32;
        for l in logits.iter_mut() {
            *l /= temp;
        }
        // softmax (numerically stable)
        let maxv = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|l| (l - maxv).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
        // nucleus (top-p) truncation
        if let Some(top_p) = sampler.top_p {
            let top_p = top_p as f32;
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            let mut cum = 0.0f32;
            let mut cutoff = order.len();
            for (rank, &i) in order.iter().enumerate() {
                cum += probs[i];
                if cum > top_p {
                    cutoff = rank + 1;
                    break;
                }
            }
            let keep: std::collections::HashSet<usize> = order[..cutoff].iter().copied().collect();
            let mut newsum = 0.0f32;
            for (i, p) in probs.iter_mut().enumerate() {
                if keep.contains(&i) {
                    newsum += *p;
                } else {
                    *p = 0.0;
                }
            }
            for p in probs.iter_mut() {
                *p /= newsum;
            }
        }
        // inverse-CDF sample (one RNG draw — tracked for exact restore)
        let r: f32 = self.rng.gen::<f32>();
        self.rng_draws += 1;
        let mut acc = 0.0f32;
        for (i, p) in probs.iter().enumerate() {
            acc += *p;
            if r < acc {
                return Ok(i as u32);
            }
        }
        Ok((probs.len() - 1) as u32)
    }

    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }
    pub fn position(&self) -> usize {
        self.position
    }

    /// Prefill `text` (steering OFF) and return the last-token hidden state at
    /// `layer` (0 = embedding, 1..=N = after decoder layer) as plain f32s.
    pub fn capture_layer(&mut self, text: &str, layer: usize) -> Result<Vec<f32>> {
        let toks = self.tokenize(text)?;
        self.model.set_steering(None)?;
        self.prefill(&toks, &SamplerConfig::greedy())?;
        let acts = self.model.last_activations();
        let t = acts.get(layer).context("steering layer index out of range")?;
        Ok(t.to_vec1::<f32>()?)
    }

    /// Contrastive steering vector at `layer`: unit-normalized difference of the
    /// mean hidden states of the positive vs. negative example sets.
    pub fn steering_vector(
        &mut self,
        pos: &[String],
        neg: &[String],
        layer: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(!pos.is_empty() && !neg.is_empty(), "need >=1 positive and negative example");
        let h = self.cfg.hidden_size;
        // Injection adds after decoder layer `layer` (= activation index layer+1,
        // since capture index 0 is the embedding). Extract at the same point.
        let act_idx = layer + 1;
        let mean = |sets: &[String], me: &mut Self| -> Result<Vec<f32>> {
            let mut acc = vec![0f32; h];
            for s in sets {
                let a = me.capture_layer(s, act_idx)?;
                anyhow::ensure!(a.len() == h, "activation dim {} != hidden {h}", a.len());
                for (i, x) in a.iter().enumerate() {
                    acc[i] += x;
                }
            }
            let n = sets.len() as f32;
            for x in acc.iter_mut() {
                *x /= n;
            }
            Ok(acc)
        };
        let mp = mean(pos, self)?;
        let mn = mean(neg, self)?;
        let mut v: Vec<f32> = (0..h).map(|i| mp[i] - mn[i]).collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        Ok(v)
    }

    /// Activate residual steering: after `layer`, add `alpha · v` (v is `[hidden]`).
    pub fn set_steering_vec(&mut self, layer: usize, v: &[f32], alpha: f64) -> Result<()> {
        let t = Tensor::new(v, &self.device)?;
        Ok(self.model.set_steering(Some((layer, t, alpha)))?)
    }

    pub fn clear_steering(&mut self) -> Result<()> {
        Ok(self.model.set_steering(None)?)
    }

    /// `-log P(target)` after the probe, with steering vector `vec` injected at
    /// `layer`. The optimization objective; forward-only (no autograd).
    fn steer_loss(&mut self, probe: &[u32], vec: &[f32], target_id: usize, layer: usize) -> Result<f32> {
        self.set_steering_vec(layer, vec, 1.0)?;
        let logits = self.prefill(probe, &SamplerConfig::greedy())?.logits;
        let maxv = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|l| (l - maxv).exp()).sum();
        let p = (logits[target_id] - maxv).exp() / sum.max(1e-30);
        Ok(-p.max(1e-12).ln())
    }

    /// Learn a steering vector by **gradient-free SPSA** instead of deriving it
    /// contrastively: minimize `-log P(target)` over forward evaluations only
    /// (candle autograd does not propagate to the injected vector — see
    /// RESEARCH-ROADMAP L3). Each step perturbs the vector by `±c·Δ` (random
    /// ±1 Δ), estimates the gradient from the two losses, and steps by `lr`.
    /// Returns the per-step loss history and the learned vector.
    pub fn learn_steering(
        &mut self,
        probe: &[u32],
        target_id: usize,
        layer: usize,
        steps: usize,
        lr: f64,
        c: f64,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.cfg.hidden_size;
        let mut v = vec![0f32; h];
        let mut rng = StdRng::seed_from_u64(0x5EED_5EED);
        let c = c as f32;
        let lr = lr as f32;
        let mut losses = Vec::with_capacity(steps);
        for _ in 0..steps {
            let delta: Vec<f32> = (0..h).map(|_| if rng.gen::<bool>() { 1.0 } else { -1.0 }).collect();
            let vp: Vec<f32> = v.iter().zip(&delta).map(|(x, d)| x + c * d).collect();
            let vm: Vec<f32> = v.iter().zip(&delta).map(|(x, d)| x - c * d).collect();
            let lp = self.steer_loss(probe, &vp, target_id, layer)?;
            let lm = self.steer_loss(probe, &vm, target_id, layer)?;
            let coef = (lp - lm) / (2.0 * c); // Δ is ±1, so 1/Δ = Δ
            for (x, d) in v.iter_mut().zip(&delta) {
                *x -= lr * coef * d;
            }
            losses.push((lp + lm) * 0.5);
        }
        self.clear_steering()?;
        Ok((losses, v))
    }

    /// Learn a steering vector by **exact gradient descent** (AdamW) through the
    /// frozen model — enabled now that the attention softmax is differentiable
    /// (see model_qwen2). Minimizes `-log P(target)`. Weights are constants; only
    /// the injected vector is a `Var`. CPU/F32 recommended. Returns loss history
    /// + learned vector. Errors if no gradient reaches the vector.
    pub fn learn_steering_exact(
        &mut self,
        probe: &[u32],
        target_id: usize,
        layer: usize,
        steps: usize,
        lr: f64,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        use candle_nn::optim::{AdamW, ParamsAdamW};
        use candle_nn::Optimizer;
        let h = self.cfg.hidden_size;
        let v = Var::zeros(h, DType::F32, &self.device)?;
        let mut opt = AdamW::new(vec![v.clone()], ParamsAdamW { lr, ..Default::default() })?;
        let input = Tensor::new(probe, &self.device)?.unsqueeze(0)?;
        let mut losses = Vec::with_capacity(steps);
        for step in 0..steps {
            // Reshape the Var directly so the graph node references it.
            self.model.set_steering_raw(Some((layer, v.reshape((1, 1, h))?, 1.0)));
            self.model.clear_kv_cache();
            let logits = self.model.forward(&input, 0)?; // [1,1,vocab], differentiable
            let logp = candle_nn::ops::log_softmax(&logits.i((0, 0))?, D::Minus1)?;
            let loss = logp.i(target_id)?.neg()?;
            losses.push(loss.to_scalar::<f32>()?);
            if step == 0 {
                let grads = loss.backward()?;
                anyhow::ensure!(
                    grads.get(v.as_tensor()).is_some(),
                    "autograd still not connected after softmax fix"
                );
            }
            opt.backward_step(&loss)?;
        }
        self.model.set_steering(None)?;
        Ok((losses, v.as_tensor().to_vec1::<f32>()?))
    }

    /// Train a **gist** steering vector (layer `layer`) to solve a task from a
    /// set of `(prompt, target_token)` training pairs — mean `-log P(target)`
    /// minimized by exact AdamW gradients over the full model. The gist encodes
    /// the task in one vector, with NO examples in the context. Returns the vector.
    pub fn learn_gist(
        &mut self,
        train: &[(Vec<u32>, usize)],
        layer: usize,
        steps: usize,
        lr: f64,
    ) -> Result<Vec<f32>> {
        use candle_nn::optim::{AdamW, ParamsAdamW};
        use candle_nn::Optimizer;
        let h = self.cfg.hidden_size;
        let v = Var::zeros(h, DType::F32, &self.device)?;
        let mut opt = AdamW::new(vec![v.clone()], ParamsAdamW { lr, ..Default::default() })?;
        for _ in 0..steps {
            let mut batch: Option<Tensor> = None;
            for (prompt, target) in train {
                self.model.set_steering_raw(Some((layer, v.reshape((1, 1, h))?, 1.0)));
                self.model.clear_kv_cache();
                let input = Tensor::new(prompt.as_slice(), &self.device)?.unsqueeze(0)?;
                let logits = self.model.forward(&input, 0)?;
                let logp = candle_nn::ops::log_softmax(&logits.i((0, 0))?, D::Minus1)?;
                let l = logp.i(*target)?.neg()?;
                batch = Some(match batch {
                    None => l,
                    Some(acc) => (acc + l)?,
                });
            }
            let loss = (batch.context("empty training set")? / train.len() as f64)?;
            opt.backward_step(&loss)?;
        }
        self.model.set_steering(None)?;
        Ok(v.as_tensor().to_vec1::<f32>()?)
    }

    /// Roadmap 4.1 (transductive form / L3b "optimierte Gist-Zustände"): learn a
    /// compact set of `k` "gist" KV tokens **per layer** that reproduce a
    /// document's behaviour, by minimizing the mean per-position KL of the
    /// gist-conditioned answer against the full-KV run — the `probe` metric turned
    /// into a training loss. Gradient-based (AdamW) through the frozen model, now
    /// that attention is differentiable. The teacher's greedy answer of
    /// `answer_tokens` is teacher-forced, so the KL is measured over the whole
    /// answer, not just the first token. Gist KV is warm-started by mean-pooling
    /// the full doc KV into `k` buckets. If `quantize`, the learned gist is also
    /// int8-per-vector quantized and re-measured (pushes the byte frontier left).
    /// CPU/F32 recommended.
    #[allow(clippy::too_many_arguments)] // a research harness knob-set
    pub fn learn_kv_gist(
        &mut self,
        doc: &[u32],
        question: &[u32],
        answer_tokens: usize,
        k: usize,
        steps: usize,
        lr: f64,
        quantize: bool,
    ) -> Result<GistReport> {
        use candle_nn::optim::{AdamW, ParamsAdamW};
        use candle_nn::Optimizer;
        anyhow::ensure!(k >= 1 && answer_tokens >= 1, "k and answer_tokens must be >= 1");
        anyhow::ensure!(!question.is_empty(), "question must be non-empty");
        let greedy = SamplerConfig::greedy();
        let kvh = self.cfg.num_key_value_heads;
        let d = self.cfg.hidden_size / self.cfg.num_attention_heads;
        let dev = self.device.clone();
        let softmax = |lg: &[f32]| -> Vec<f32> {
            let m = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut e: Vec<f32> = lg.iter().map(|x| (x - m).exp()).collect();
            let z: f32 = e.iter().sum();
            for x in e.iter_mut() {
                *x /= z;
            }
            e
        };

        // --- Teacher: full-KV greedy answer + per-position distributions. ---
        self.model.clear_kv_cache();
        self.prefill(doc, &greedy)?;
        let mut dist = None;
        for &q in question {
            dist = Some(self.step(q, &greedy)?.logits);
        }
        let mut tlogits = dist.context("question produced no logits")?;
        let mut teacher_answer: Vec<u32> = Vec::with_capacity(answer_tokens);
        let mut p_teacher: Vec<Tensor> = Vec::with_capacity(answer_tokens);
        let mut h_teacher: Vec<f32> = Vec::with_capacity(answer_tokens);
        for i in 0..answer_tokens {
            let p = softmax(&tlogits);
            let a = p
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (j, &x)| {
                    if x > bv {
                        (j, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0 as u32;
            h_teacher.push(p.iter().filter(|&&q| q > 0.0).map(|&q| -q * q.ln()).sum());
            p_teacher.push(Tensor::new(p.as_slice(), &dev)?);
            teacher_answer.push(a);
            if i + 1 < answer_tokens {
                tlogits = self.step(a, &greedy)?.logits;
            }
        }

        // --- Gist init: mean-pool the full doc KV into k buckets, per layer. ---
        self.model.clear_kv_cache();
        self.prefill(doc, &greedy)?;
        let full = self.model.export_kv();
        let seq = full
            .first()
            .and_then(|o| o.as_ref())
            .map(|(kk, _)| kk.dims()[2])
            .context("no KV after prefill")?;
        let k = k.min(seq);
        let meanpool = |t: &Tensor| -> Result<Tensor> {
            let chunk = seq / k;
            let t = t.to_dtype(DType::F32)?.narrow(2, 0, chunk * k)?;
            Ok(t.reshape((1, kvh, k, chunk, d))?.mean(3)?)
        };
        let mut kvars: Vec<Var> = Vec::with_capacity(full.len());
        let mut vvars: Vec<Var> = Vec::with_capacity(full.len());
        for kv in &full {
            let (kf, vf) = kv.as_ref().context("empty layer KV")?;
            kvars.push(Var::from_tensor(&meanpool(kf)?)?);
            vvars.push(Var::from_tensor(&meanpool(vf)?)?);
        }
        let params: Vec<Var> = kvars.iter().chain(vvars.iter()).cloned().collect();
        let mut opt = AdamW::new(params, ParamsAdamW { lr, ..Default::default() })?;

        // Feed = question ++ answer[..N-1]; position (lq-1+i) predicts answer[i].
        let lq = question.len();
        let n = answer_tokens;
        let q_input = Tensor::new(question, &dev)?.unsqueeze(0)?; // [1, lq]
        // Identity-reshape each Var so the graph node references its source.
        let gist_nodes = |ks: &[Var], vs: &[Var]| -> Result<Vec<Option<(Tensor, Tensor)>>> {
            ks.iter()
                .zip(vs)
                .map(|(kv, vv)| -> Result<_> {
                    Ok(Some((
                        kv.as_tensor().reshape((1, kvh, k, d))?,
                        vv.as_tensor().reshape((1, kvh, k, d))?,
                    )))
                })
                .collect()
        };

        // Multi-position, teacher-forced. `forward` returns only the LAST
        // position's logits, so we roll the answer out autoregressively: import
        // the gist ONCE per step, then let the KV-cache grow across the answer
        // (each grown cache still references the gist, so backprop reaches it from
        // every answer position). Loss = mean cross-entropy over the answer.
        let mut losses = Vec::with_capacity(steps);
        let mut init_kl = 0.0f32;
        for step in 0..steps {
            self.model.import_kv(gist_nodes(&kvars, &vvars)?);
            let mut ce_sum: Option<Tensor> = None;
            let mut kl_sum = 0.0f32;
            let mut logits = self.model.forward(&q_input, k)?; // predicts answer[0]
            let mut offset = k + lq;
            for i in 0..n {
                let lg = logits.i((0, 0))?; // forward returns [1,1,vocab]
                let logp = candle_nn::ops::log_softmax(&lg, D::Minus1)?;
                let ce = p_teacher[i].mul(&logp)?.sum_all()?.neg()?;
                kl_sum += (ce.to_scalar::<f32>()? - h_teacher[i]).max(0.0);
                ce_sum = Some(match ce_sum {
                    None => ce,
                    Some(acc) => (acc + ce)?,
                });
                if i + 1 < n {
                    let tok = Tensor::new(&[teacher_answer[i]], &dev)?.unsqueeze(0)?;
                    logits = self.model.forward(&tok, offset)?;
                    offset += 1;
                }
            }
            let loss = (ce_sum.context("no answer positions")? / n as f64)?;
            losses.push(kl_sum / n as f32);
            if step == 0 {
                init_kl = kl_sum / n as f32;
                let g = loss.backward()?;
                anyhow::ensure!(
                    g.get(kvars[0].as_tensor()).is_some(),
                    "autograd did not reach the gist KV Vars"
                );
            }
            opt.backward_step(&loss)?;
        }

        // --- Measure (no grad): mean per-position KL + per-position argmax. ---
        let measure = |me: &mut Self, kv: Vec<Option<(Tensor, Tensor)>>| -> Result<(f32, Vec<u32>)> {
            me.model.import_kv(kv);
            let mut kl = 0.0f32;
            let mut ans = Vec::with_capacity(n);
            let mut logits = me.model.forward(&q_input, k)?;
            let mut offset = k + lq;
            for i in 0..n {
                let lg = logits.i((0, 0))?;
                let logp = candle_nn::ops::log_softmax(&lg, D::Minus1)?;
                let ce = p_teacher[i].mul(&logp)?.sum_all()?.neg()?.to_scalar::<f32>()?;
                kl += (ce - h_teacher[i]).max(0.0);
                ans.push(lg.argmax(D::Minus1)?.to_scalar::<u32>()?);
                if i + 1 < n {
                    let tok = Tensor::new(&[teacher_answer[i]], &dev)?.unsqueeze(0)?;
                    logits = me.model.forward(&tok, offset)?;
                    offset += 1;
                }
            }
            Ok((kl / n as f32, ans))
        };
        let (final_kl, gist_answer) = measure(self, gist_nodes(&kvars, &vvars)?)?;

        // --- Optional: int8-per-vector quantize the learned gist, re-measure. ---
        let (quant_kl, quant_answer) = if quantize {
            let kvq: Vec<Option<(Tensor, Tensor)>> = kvars
                .iter()
                .zip(&vvars)
                .map(|(kv, vv)| -> Result<_> {
                    Ok(Some((
                        self.quant_int8_pervec(kv.as_tensor(), d)?,
                        self.quant_int8_pervec(vv.as_tensor(), d)?,
                    )))
                })
                .collect::<Result<_>>()?;
            let (klq, ansq) = measure(self, kvq)?;
            (Some(klq), Some(ansq))
        } else {
            (None, None)
        };

        self.model.clear_kv_cache();
        Ok(GistReport {
            losses,
            init_kl,
            final_kl,
            quant_kl,
            k,
            doc_len: seq,
            teacher_answer,
            gist_answer,
            quant_answer,
        })
    }

    /// Per-(head_dim vector) symmetric int8 quantize→dequantize of a gist tensor.
    fn quant_int8_pervec(&self, t: &Tensor, group: usize) -> Result<Tensor> {
        let shape = t.dims().to_vec();
        let flat = t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let levels = 127.0f32;
        let group = group.max(1);
        let mut deq = vec![0f32; flat.len()];
        for (gi, chunk) in flat.chunks(group).enumerate() {
            let maxabs = chunk.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let scale = if maxabs > 0.0 { maxabs / levels } else { 1.0 };
            for (j, &x) in chunk.iter().enumerate() {
                deq[gi * group + j] = (x / scale).round().clamp(-levels, levels) * scale;
            }
        }
        Ok(Tensor::from_vec(deq, shape, &self.device)?)
    }

    /// Numerically-stable f32 softmax over a logit slice (host-side).
    fn softmax_f32(lg: &[f32]) -> Vec<f32> {
        let m = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut e: Vec<f32> = lg.iter().map(|x| (x - m).exp()).collect();
        let z: f32 = e.iter().sum();
        for x in e.iter_mut() {
            *x /= z;
        }
        e
    }

    /// Precompute a doc's teacher data ONCE: the full-KV run as the encoder's
    /// input (detached constants), plus the teacher-forced answer distributions
    /// the KL is later measured against. Mirrors the teacher block of
    /// [`Self::learn_kv_gist`] but keeps the full K/V for re-encoding each step.
    fn teacher_doc(
        &mut self,
        doc: &[u32],
        question: &[u32],
        answer_tokens: usize,
        expect: Option<String>,
    ) -> Result<TeacherDoc> {
        anyhow::ensure!(!question.is_empty(), "question must be non-empty");
        let greedy = SamplerConfig::greedy();
        let dev = self.device.clone();

        // Teacher distributions over the teacher-forced answer.
        self.model.clear_kv_cache();
        self.prefill(doc, &greedy)?;
        let mut dist = None;
        for &q in question {
            dist = Some(self.step(q, &greedy)?.logits);
        }
        let mut tlogits = dist.context("question produced no logits")?;
        let mut teacher_answer = Vec::with_capacity(answer_tokens);
        let mut p_teacher = Vec::with_capacity(answer_tokens);
        let mut h_teacher = Vec::with_capacity(answer_tokens);
        for i in 0..answer_tokens {
            let p = Self::softmax_f32(&tlogits);
            let a = p
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (j, &x)| {
                    if x > bv {
                        (j, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0 as u32;
            h_teacher.push(p.iter().filter(|&&q| q > 0.0).map(|&q| -q * q.ln()).sum());
            p_teacher.push(Tensor::new(p.as_slice(), &dev)?);
            teacher_answer.push(a);
            if i + 1 < answer_tokens {
                tlogits = self.step(a, &greedy)?.logits;
            }
        }

        // Full KV = the encoder's input. Detach: it is a constant to the encoder
        // (model weights are not Vars, so no grad tracks it) and detaching also
        // frees the prefill graph.
        self.model.clear_kv_cache();
        self.prefill(doc, &greedy)?;
        let full = self.model.export_kv();
        let doc_len = full
            .first()
            .and_then(|o| o.as_ref())
            .map(|(kk, _)| kk.dims()[2])
            .context("no KV after prefill")?;
        let mut full_k = Vec::with_capacity(full.len());
        let mut full_v = Vec::with_capacity(full.len());
        for kv in &full {
            let (kf, vf) = kv.as_ref().context("empty layer KV")?;
            full_k.push(kf.to_dtype(DType::F32)?.detach());
            full_v.push(vf.to_dtype(DType::F32)?.detach());
        }
        let q_input = Tensor::new(question, &dev)?.unsqueeze(0)?;
        Ok(TeacherDoc {
            full_k,
            full_v,
            q_input,
            p_teacher,
            h_teacher,
            teacher_answer,
            lq: question.len(),
            doc_len,
            expect,
        })
    }

    /// The amortized encoder: `k` learnable query slots per layer address the
    /// doc's full K/V by scaled dot-product attention (softmax over positions),
    /// pooling each into `k` gist K/V tokens. The SAME attention weights pool both
    /// K and V. Pure function of the query Vars → shared across all docs (amortized),
    /// differentiable, and reduces to mean-pooling when the queries are uniform.
    fn encode_gist(
        queries: &[Var],
        full_k: &[Tensor],
        full_v: &[Tensor],
        d: usize,
    ) -> Result<Vec<Option<(Tensor, Tensor)>>> {
        let scale = 1.0 / (d as f64).sqrt();
        queries
            .iter()
            .zip(full_k)
            .zip(full_v)
            .map(|((q, kf), vf)| -> Result<_> {
                let q = q.as_tensor().contiguous()?; // [1,kvh,k,d]
                let kt = kf.transpose(D::Minus2, D::Minus1)?.contiguous()?; // [1,kvh,d,seq]
                let scores = q.matmul(&kt)?.affine(scale, 0.0)?; // [1,kvh,k,seq]
                let a = candle_nn::ops::softmax(&scores, D::Minus1)?;
                let gk = a.matmul(&kf.contiguous()?)?; // [1,kvh,k,d]
                let gv = a.matmul(&vf.contiguous()?)?;
                Ok(Some((gk, gv)))
            })
            .collect()
    }

    /// Import a gist KV and roll the teacher-forced answer out autoregressively,
    /// returning (summed answer cross-entropy graph node if `want_loss`, mean
    /// per-position KL, per-position argmax). Shared by train and eval.
    fn rollout(
        me: &mut Self,
        gist: Vec<Option<(Tensor, Tensor)>>,
        doc: &TeacherDoc,
        k: usize,
        want_loss: bool,
    ) -> Result<(Option<Tensor>, f32, Vec<u32>)> {
        me.model.import_kv(gist);
        let n = doc.p_teacher.len();
        let mut ce_sum: Option<Tensor> = None;
        let mut kl = 0.0f32;
        let mut ans = Vec::with_capacity(n);
        let mut logits = me.model.forward(&doc.q_input, k)?;
        let mut offset = k + doc.lq;
        for i in 0..n {
            let lg = logits.i((0, 0))?;
            let logp = candle_nn::ops::log_softmax(&lg, D::Minus1)?;
            let ce = doc.p_teacher[i].mul(&logp)?.sum_all()?.neg()?;
            kl += (ce.to_scalar::<f32>()? - doc.h_teacher[i]).max(0.0);
            ans.push(lg.argmax(D::Minus1)?.to_scalar::<u32>()?);
            if want_loss {
                ce_sum = Some(match ce_sum {
                    None => ce,
                    Some(acc) => (acc + ce)?,
                });
            }
            if i + 1 < n {
                let tok = Tensor::new(&[doc.teacher_answer[i]], &me.device)?.unsqueeze(0)?;
                logits = me.model.forward(&tok, offset)?;
                offset += 1;
            }
        }
        Ok((ce_sum, kl / n as f32, ans))
    }

    /// Amortized KV-encoder (Roadmap 4.1, the open frontier past L3b/#18). Trains
    /// ONE small cross-attention encoder over `train` docs (loss = mean answer KL
    /// against each doc's full-KV teacher), then applies it with a single forward
    /// pass to held-out `eval` docs. If `trans_steps` is set, also runs the
    /// transductive [`Self::learn_kv_gist`] on each eval doc for the same `k` as a
    /// reference (the "amortization gap"). CPU/F32 recommended.
    #[allow(clippy::too_many_arguments)] // a research harness knob-set
    pub fn learn_kv_encoder(
        &mut self,
        train: &[(Vec<u32>, Vec<u32>, Option<String>)],
        eval: &[(Vec<u32>, Vec<u32>, Option<String>)],
        answer_tokens: usize,
        k: usize,
        steps: usize,
        batch: usize,
        lr: f64,
        trans_steps: Option<usize>,
    ) -> Result<EncoderReport> {
        use candle_nn::optim::{AdamW, ParamsAdamW};
        use candle_nn::Optimizer;
        anyhow::ensure!(
            k >= 1 && answer_tokens >= 1 && steps >= 1 && batch >= 1,
            "k, answer_tokens, steps, batch must be >= 1"
        );
        anyhow::ensure!(
            !train.is_empty() && !eval.is_empty(),
            "need at least one train and one eval doc"
        );
        let kvh = self.cfg.num_key_value_heads;
        let d = self.cfg.hidden_size / self.cfg.num_attention_heads;
        let dev = self.device.clone();

        // Precompute teacher data (full KV as encoder input) for every doc, once.
        let mut train_docs = Vec::with_capacity(train.len());
        for (doc, q, exp) in train {
            train_docs.push(self.teacher_doc(doc, q, answer_tokens, exp.clone())?);
        }
        let mut eval_docs = Vec::with_capacity(eval.len());
        for (doc, q, exp) in eval {
            eval_docs.push(self.teacher_doc(doc, q, answer_tokens, exp.clone())?);
        }
        // k may not exceed the shortest doc (attention pools ≤ seq positions).
        let min_seq = train_docs
            .iter()
            .chain(&eval_docs)
            .map(|t| t.doc_len)
            .min()
            .context("no docs")?;
        let k = k.min(min_seq);

        // Encoder params: one query set [1,kvh,k,d] per layer, small uniform init
        // (breaks the k-slot symmetry so training differentiates the slots).
        let n_layers = train_docs[0].full_k.len();
        let mut rng = StdRng::seed_from_u64(0xE7C0DE);
        let mut queries: Vec<Var> = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let init: Vec<f32> = (0..kvh * k * d).map(|_| rng.gen_range(-0.02f32..0.02)).collect();
            queries.push(Var::from_tensor(&Tensor::from_vec(init, (1, kvh, k, d), &dev)?)?);
        }
        let n_params = n_layers * kvh * k * d;
        let mut opt = AdamW::new(queries.clone(), ParamsAdamW { lr, ..Default::default() })?;

        // --- Train: minibatch-cycle over train docs; loss = mean answer CE. ---
        let mut losses = Vec::with_capacity(steps);
        for step in 0..steps {
            let mut ce_total: Option<Tensor> = None;
            let mut kl_sum = 0.0f32;
            for b in 0..batch {
                let doc = &train_docs[(step * batch + b) % train_docs.len()];
                let gist = Self::encode_gist(&queries, &doc.full_k, &doc.full_v, d)?;
                let (ce, kl, _) = Self::rollout(self, gist, doc, k, true)?;
                kl_sum += kl;
                if let Some(ce) = ce {
                    ce_total = Some(match ce_total {
                        None => ce,
                        Some(acc) => (acc + ce)?,
                    });
                }
            }
            let loss = (ce_total.context("no answer positions")? / (batch * answer_tokens) as f64)?;
            losses.push(kl_sum / batch as f32);
            if step == 0 {
                let g = loss.backward()?;
                anyhow::ensure!(
                    g.get(queries[0].as_tensor()).is_some(),
                    "autograd did not reach the encoder query Vars"
                );
            }
            opt.backward_step(&loss)?;
        }

        // --- Measure train KL (encoder forward, no grad) over all train docs. ---
        let mut train_kl = 0.0f32;
        for doc in &train_docs {
            let gist = Self::encode_gist(&queries, &doc.full_k, &doc.full_v, d)?;
            train_kl += Self::rollout(self, gist, doc, k, false)?.1;
        }
        train_kl /= train_docs.len() as f32;

        // --- Eval on HELD-OUT docs: encoder forward only, no per-doc opt. ---
        let (mut eval_kl, mut eval_exact, mut eval_fact_hits, mut eval_fact_total) =
            (0.0f32, 0usize, 0usize, 0usize);
        let (mut teacher_fact_hits, mut pct_sum) = (0usize, 0.0f64);
        for doc in &eval_docs {
            let gist = Self::encode_gist(&queries, &doc.full_k, &doc.full_v, d)?;
            let (_, kl, ans) = Self::rollout(self, gist, doc, k, false)?;
            eval_kl += kl;
            eval_exact += (ans == doc.teacher_answer) as usize;
            pct_sum += k as f64 / doc.doc_len.max(1) as f64;
            if let Some(exp) = doc.expect.as_deref().filter(|s| !s.is_empty()) {
                eval_fact_total += 1;
                eval_fact_hits += self.detokenize(&ans)?.contains(exp) as usize;
                teacher_fact_hits += self.detokenize(&doc.teacher_answer)?.contains(exp) as usize;
            }
        }
        let eval_n = eval_docs.len();
        eval_kl /= eval_n as f32;
        let mean_pct = pct_sum / eval_n as f64;

        // --- Optional reference: transductive gist per eval doc (amortization gap). ---
        let (trans_kl, trans_fact_hits) = if let Some(ts) = trans_steps {
            let (mut sum, mut fh) = (0.0f32, 0usize);
            for (doc_tok, q_tok, exp) in eval {
                let rep = self.learn_kv_gist(doc_tok, q_tok, answer_tokens, k, ts, lr, false)?;
                sum += rep.final_kl;
                if let Some(e) = exp.as_deref().filter(|s| !s.is_empty()) {
                    fh += self.detokenize(&rep.gist_answer)?.contains(e) as usize;
                }
            }
            (Some(sum / eval.len() as f32), Some(fh))
        } else {
            (None, None)
        };

        self.model.clear_kv_cache();
        Ok(EncoderReport {
            losses,
            train_kl,
            eval_kl,
            eval_exact,
            eval_n,
            eval_fact_hits,
            eval_fact_total,
            teacher_fact_hits,
            trans_kl,
            trans_fact_hits,
            k,
            mean_pct,
            n_params,
        })
    }

    /// Forced-choice accuracy over `(prompt, correct_id, wrong_id)` test triples:
    /// counts a hit when the next-token logit of `correct_id` exceeds `wrong_id`.
    /// `steer = Some((layer, vec))` injects a gist vector; `None` = plain model.
    pub fn eval_choice_acc(
        &mut self,
        test: &[(Vec<u32>, usize, usize)],
        steer: Option<(usize, &[f32])>,
    ) -> Result<f32> {
        match steer {
            Some((layer, v)) => self.set_steering_vec(layer, v, 1.0)?,
            None => self.clear_steering()?,
        }
        let greedy = SamplerConfig::greedy();
        let mut correct = 0usize;
        for (prompt, good, bad) in test {
            let logits = self.prefill(prompt, &greedy)?.logits;
            if logits[*good] > logits[*bad] {
                correct += 1;
            }
        }
        self.clear_steering()?;
        Ok(correct as f32 / test.len().max(1) as f32)
    }

    /// Cosine similarity between two equal-length vectors.
    pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na * nb)
        }
    }

    /// State algebra: element-wise interpolate two same-shape KV states,
    /// `(1-t)·A + t·B`. The result is a state reachable by *no* single text —
    /// text is sequential, a blend is not. Metadata is taken from `a`.
    pub fn blend_states(&self, a: &RuntimeState, b: &RuntimeState, t: f64) -> Result<RuntimeState> {
        use std::collections::HashMap;
        let ma: HashMap<String, Tensor> =
            candle_core::safetensors::load_buffer(&a.kv_blob, &self.device)?;
        let mb: HashMap<String, Tensor> =
            candle_core::safetensors::load_buffer(&b.kv_blob, &self.device)?;
        let n = self.cfg.num_hidden_layers;
        let mut out: HashMap<String, Tensor> = HashMap::new();
        for i in 0..n {
            for which in ["k", "v"] {
                let key = format!("{i}.{which}");
                match (ma.get(&key), mb.get(&key)) {
                    (Some(ta), Some(tb)) => {
                        anyhow::ensure!(
                            ta.dims() == tb.dims(),
                            "blend shape mismatch at {key}: {:?} vs {:?}",
                            ta.dims(),
                            tb.dims()
                        );
                        let blended = (ta.affine(1.0 - t, 0.0)? + tb.affine(t, 0.0)?)?;
                        out.insert(key, blended.contiguous()?);
                    }
                    (None, None) => {}
                    _ => bail!("blend: KV for layer {i} half-present"),
                }
            }
        }
        if out.is_empty() {
            bail!("no KV to blend");
        }
        let kv_blob = safetensors::tensor::serialize(&out, None)
            .map_err(|e| anyhow!("serialize blended kv: {e}"))?;
        Ok(RuntimeState {
            schema_version: a.schema_version,
            token_ids: a.token_ids.clone(),
            position: a.position,
            rng_seed: a.rng_seed,
            rng_draws: a.rng_draws,
            kv_blob,
        })
    }

    /// Apply a lossy [`Compression`] to a frozen state's KV-cache, returning the
    /// degraded state (same format, restorable via `set_state`) plus the storage
    /// stats for the compression curve. `position` is deliberately preserved:
    /// for eviction the KV shrinks but the next query still rotates (RoPE) at the
    /// original absolute position, so the retained recent tokens keep correct
    /// relative distances.
    pub fn degrade_state(
        &self,
        state: &RuntimeState,
        pipeline: &[Compression],
        layers: Option<(usize, usize)>,
    ) -> Result<(RuntimeState, CompressionStats)> {
        use std::collections::HashMap;
        anyhow::ensure!(!pipeline.is_empty(), "compression pipeline must have >= 1 transform");
        if pipeline.iter().any(|c| matches!(c, Compression::Text { .. } | Compression::TextSmart { .. })) {
            bail!("text baseline is not a KV transform — handle it before degrade_state");
        }
        let full_bytes = state.kv_blob.len();
        let map: HashMap<String, Tensor> =
            candle_core::safetensors::load_buffer(&state.kv_blob, &self.device)?;
        // KV layout is [batch, kv_heads, seq, head_dim]; seq (dim 2) = positions.
        let orig_seq = map.get("0.k").map(|t| t.dims()[2]).unwrap_or(0);
        // `--layers A:B` restricts compression to a depth band; other layers stay
        // full. Lets us ask *where* in the stack the understanding tolerates loss.
        let in_band = |i: usize| layers.is_none_or(|(a, b)| i >= a && i < b);
        // Per-layer attention mass from the doc prefill — only needed for H2O.
        let importance: Vec<Vec<f32>> =
            if pipeline.iter().any(|c| matches!(c, Compression::Evict { importance: true, .. })) {
                self.model.kv_importance()
            } else {
                Vec::new()
            };

        let mut out: HashMap<String, Tensor> = HashMap::new();
        let mut eff_bytes = 0usize;
        let mut kept_tokens = orig_seq;
        let n = self.cfg.num_hidden_layers;
        for i in 0..n {
            for which in ["k", "v"] {
                let key = format!("{i}.{which}");
                let Some(t) = map.get(&key) else { continue };
                // Apply the pipeline in canonical order (the CLI parser sorts it:
                // evict → quant → noise), threading the working tensor through each
                // transform. `bits`/`scale_bytes` track the *stored* form so the
                // effective byte cost composes: an evict shrinks the token count,
                // a later quant then counts its scale overhead on the survivors.
                let mut nt = t.clone();
                let mut bits: usize = 32;
                let mut scale_bytes = 0usize;
                if in_band(i) {
                    for c in pipeline {
                        match *c {
                            Compression::None => {}
                            Compression::Quant { bits: qbits, per_vector } => {
                                // Symmetric quant: q = round(x/scale), scale = max|x|/levels.
                                // per_vector scopes the scale to each head_dim vector.
                                let levels = if qbits == 4 { 7.0f32 } else { 127.0 };
                                let shape = nt.dims().to_vec();
                                let hd = *shape.last().unwrap_or(&1);
                                let flat = nt.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                                let mut deq = vec![0f32; flat.len()];
                                let mut nscales = 0usize;
                                let group = if per_vector { hd.max(1) } else { flat.len().max(1) };
                                for (gi, chunk) in flat.chunks(group).enumerate() {
                                    let maxabs = chunk.iter().fold(0f32, |m, &x| m.max(x.abs()));
                                    let scale = if maxabs > 0.0 { maxabs / levels } else { 1.0 };
                                    for (j, &x) in chunk.iter().enumerate() {
                                        deq[gi * group + j] =
                                            ((x / scale).round().clamp(-levels, levels)) * scale;
                                    }
                                    nscales += 1;
                                }
                                nt = Tensor::from_vec(deq, shape, &self.device)?
                                    .to_dtype(t.dtype())?;
                                bits = qbits as usize;
                                scale_bytes = nscales * 4;
                            }
                            Compression::Evict { keep, sink, importance: use_imp } => {
                                let seq = nt.dims()[2];
                                let kept = keep.min(seq);
                                kept_tokens = kept;
                                if kept < seq {
                                    let scores = importance.get(i).filter(|s| s.len() == seq);
                                    nt = if let (true, Some(scores)) = (use_imp, scores) {
                                        // H2O: keep `sink` front tokens + the top (kept-sink)
                                        // key positions by accumulated attention mass.
                                        let s = sink.min(kept - 1);
                                        let mut idx: Vec<u32> = (0..s.min(seq) as u32).collect();
                                        let mut rest: Vec<usize> = (s..seq).collect();
                                        rest.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                                        for &j in rest.iter().take(kept - s) {
                                            idx.push(j as u32);
                                        }
                                        idx.sort_unstable();
                                        let idx_t = Tensor::new(idx.as_slice(), &self.device)?;
                                        nt.index_select(&idx_t, 2)?
                                    } else if sink == 0 {
                                        nt.narrow(2, seq - kept, kept)?
                                    } else {
                                        // First `s` sink tokens + last `recent` (recent >= 1).
                                        let s = sink.min(kept - 1);
                                        let recent = kept - s;
                                        let head = nt.narrow(2, 0, s)?;
                                        let tail = nt.narrow(2, seq - recent, recent)?;
                                        Tensor::cat(&[&head, &tail], 2)?
                                    };
                                }
                            }
                            Compression::Noise { pct } => {
                                // Multiplicative uniform perturbation x·(1 ± pct%).
                                let shape = nt.dims().to_vec();
                                let flat = nt.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                                let sigma = pct as f32 / 100.0;
                                let mut rng = StdRng::seed_from_u64(0xE700 + i as u64);
                                let noisy: Vec<f32> = flat
                                    .iter()
                                    .map(|&x| x * (1.0 + sigma * (rng.gen::<f32>() * 2.0 - 1.0)))
                                    .collect();
                                nt = Tensor::from_vec(noisy, shape, &self.device)?
                                    .to_dtype(t.dtype())?;
                            }
                            // Text baselines are rejected up front; never reach this loop.
                            Compression::Text { .. } | Compression::TextSmart { .. } => {
                                unreachable!("text baseline handled before degrade")
                            }
                        }
                    }
                }
                // Stored cost: elem_count already reflects eviction; `bits` reflects
                // quant (32 = uncompressed f32); plus any per-vector scale overhead.
                let tbytes = nt.elem_count() * bits / 8 + scale_bytes;
                eff_bytes += tbytes;
                out.insert(key, nt.contiguous()?);
            }
        }
        if out.is_empty() {
            bail!("no KV-cache to compress — generate at least one token first");
        }

        // A lossless pipeline (only `none`) reports the honest on-disk blob size.
        let lossless = pipeline.iter().all(|c| matches!(c, Compression::None));
        let effective_bytes = if lossless { full_bytes } else { eff_bytes };

        let kv_blob = safetensors::tensor::serialize(&out, None)
            .map_err(|e| anyhow!("serialize compressed kv-cache: {e}"))?;
        let new_state = RuntimeState {
            schema_version: state.schema_version,
            token_ids: state.token_ids.clone(),
            position: state.position,
            rng_seed: state.rng_seed,
            rng_draws: state.rng_draws,
            kv_blob,
        };
        Ok((new_state, CompressionStats { full_bytes, effective_bytes, kept_tokens }))
    }
}

impl Backend for CandleBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn device(&self) -> Device {
        self.eng_device
    }
    fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode(text, true).map_err(anyhow::Error::msg)?;
        Ok(enc.get_ids().to_vec())
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(anyhow::Error::msg)
    }

    fn prefill(&mut self, tokens: &[u32], sampler: &SamplerConfig) -> Result<StepResult> {
        if tokens.is_empty() {
            return Err(anyhow!("prefill requires at least one prompt token"));
        }
        anyhow::ensure!(
            tokens.len() <= self.cfg.max_position_embeddings,
            "prompt length {} exceeds model max_position_embeddings {}",
            tokens.len(),
            self.cfg.max_position_embeddings
        );
        self.model.clear_kv_cache();
        self.position = 0;
        self.token_ids = tokens.to_vec();
        self.rng = StdRng::seed_from_u64(sampler.seed);
        self.rng_seed = sampler.seed;
        self.rng_draws = 0;

        let input = Tensor::new(tokens, &self.device)?.unsqueeze(0)?; // [1, seq]
        let logits = self.model.forward(&input, 0)?; // [1, 1, vocab]
        self.position += tokens.len();

        let activations = self.collect_activations()?;
        let last = logits.i((0, 0))?.to_dtype(DType::F32)?;
        let logits_vec = last.to_vec1::<f32>()?;
        let token = self.sample(&last, sampler)?;
        self.token_ids.push(token);
        Ok(StepResult { token, activations, logits: logits_vec })
    }

    fn step(&mut self, input_token: u32, sampler: &SamplerConfig) -> Result<StepResult> {
        anyhow::ensure!(
            self.position < self.cfg.max_position_embeddings,
            "context length {} reached model max_position_embeddings {}",
            self.position,
            self.cfg.max_position_embeddings
        );
        let input = Tensor::new(&[input_token], &self.device)?.unsqueeze(0)?; // [1, 1]
        let logits = self.model.forward(&input, self.position)?;
        self.position += 1;

        let activations = self.collect_activations()?;
        let last = logits.i((0, 0))?.to_dtype(DType::F32)?;
        let logits_vec = last.to_vec1::<f32>()?;
        let token = self.sample(&last, sampler)?;
        self.token_ids.push(token);
        Ok(StepResult { token, activations, logits: logits_vec })
    }

    fn get_state(&self) -> Result<RuntimeState> {
        use std::collections::HashMap;
        let kvs = self.model.export_kv();
        let mut map: HashMap<String, Tensor> = HashMap::new();
        for (i, kv) in kvs.iter().enumerate() {
            if let Some((k, v)) = kv {
                // contiguous() so the safetensors serializer sees a dense layout.
                map.insert(format!("{i}.k"), k.contiguous()?);
                map.insert(format!("{i}.v"), v.contiguous()?);
            }
        }
        if map.is_empty() {
            bail!("no KV-cache to snapshot — generate at least one token first");
        }
        let kv_blob = safetensors::tensor::serialize(&map, None)
            .map_err(|e| anyhow!("serialize kv-cache: {e}"))?;
        Ok(RuntimeState {
            schema_version: engram_core::SNAPSHOT_SCHEMA_VERSION,
            token_ids: self.token_ids.clone(),
            position: self.position,
            rng_seed: self.rng_seed,
            rng_draws: self.rng_draws,
            kv_blob,
        })
    }

    fn set_state(&mut self, state: &RuntimeState) -> Result<()> {
        use std::collections::HashMap;
        if state.schema_version != engram_core::SNAPSHOT_SCHEMA_VERSION {
            bail!(
                "snapshot schema {} != supported {}",
                state.schema_version,
                engram_core::SNAPSHOT_SCHEMA_VERSION
            );
        }
        let map: HashMap<String, Tensor> =
            candle_core::safetensors::load_buffer(&state.kv_blob, &self.device)?;
        let n = self.cfg.num_hidden_layers;
        let mut kvs: Vec<Option<(Tensor, Tensor)>> = Vec::with_capacity(n);
        for i in 0..n {
            match (map.get(&format!("{i}.k")), map.get(&format!("{i}.v"))) {
                (Some(k), Some(v)) => kvs.push(Some((k.clone(), v.clone()))),
                (None, None) => kvs.push(None),
                _ => bail!("snapshot KV for layer {i} is half-present (k/v mismatch)"),
            }
        }
        self.model.import_kv(kvs);
        self.position = state.position;
        self.token_ids = state.token_ids.clone();
        // Re-seed, then fast-forward the RNG to the exact draw count at snapshot
        // time, so temperature>0 continuation is bit-exact (greedy draws nothing).
        self.rng = StdRng::seed_from_u64(state.rng_seed);
        for _ in 0..state.rng_draws {
            let _: f32 = self.rng.gen::<f32>();
        }
        self.rng_seed = state.rng_seed;
        self.rng_draws = state.rng_draws;
        Ok(())
    }
}
