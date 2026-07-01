//! engram-backend-candle — the first inference adapter, built on `candle`.
//!
//! A vendored + instrumented Qwen2 forward pass ([`model_qwen2`]) that exposes
//! per-layer hidden states, wrapped by [`CandleBackend`] behind
//! `engram_core::Backend`.

pub mod adapter;
pub mod model_qwen2;

pub use adapter::CandleBackend;

/// Minimal candle autograd self-check: run a trainable `Var` through single ops
/// and report, per op, whether a gradient reaches it. Locates where the graph
/// breaks (why L3 learned-steering saw no gradient) without loading the model.
pub fn autograd_selfcheck() -> anyhow::Result<String> {
    use candle_core::{DType, Device, IndexOp, Tensor, Var, D};
    let dev = Device::Cpu;
    let mut out = String::new();
    let mut check = |name: &str, v: &Var, loss: Tensor| -> anyhow::Result<()> {
        let grads = loss.backward()?;
        match grads.get(v.as_tensor()) {
            Some(g) => {
                let n = g.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
                out.push_str(&format!("  {name:26} grad OK   |g|={n:.5}\n"));
            }
            None => out.push_str(&format!("  {name:26} NO GRAD\n")),
        }
        Ok(())
    };

    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let loss = (v.as_tensor() * 2.0)?.sum_all()?;
        check("affine (v*2)", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let loss = v.reshape((1, 4))?.sum_all()?;
        check("reshape", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let base = Tensor::ones((2, 4), DType::F32, &dev)?;
        let loss = base.broadcast_add(&v.reshape((1, 4))?)?.sum_all()?;
        check("broadcast_add(rhs=v)", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let base = Tensor::ones((2, 4), DType::F32, &dev)?;
        let add = v.reshape((1, 4))?.broadcast_as((2, 4))?;
        let loss = (base + add)?.sum_all()?;
        check("broadcast_as+add", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let w = Tensor::ones((4, 3), DType::F32, &dev)?;
        let loss = v.reshape((1, 4))?.matmul(&w)?.sum_all()?;
        check("matmul", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let loss = Tensor::cat(&[v.as_tensor(), v.as_tensor()], 0)?.sum_all()?;
        check("cat", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let lp = candle_nn::ops::log_softmax(v.as_tensor(), D::Minus1)?;
        let loss = lp.i(0)?.neg()?;
        check("log_softmax+index", &v, loss)?;
    }
    // Suspect model ops around the injection point.
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let loss = candle_nn::ops::softmax_last_dim(v.as_tensor())?.sum_all()?;
        check("softmax_last_dim", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let loss = candle_nn::ops::silu(v.as_tensor())?.sum_all()?;
        check("silu (fused)", &v, loss)?;
    }
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let w = Tensor::ones(4, DType::F32, &dev)?;
        let loss = candle_nn::ops::rms_norm(&v.reshape((1, 4))?, &w, 1e-6)?.sum_all()?;
        check("rms_norm (fused)", &v, loss)?;
    }
    {
        // manual RMSNorm building blocks: sqr, mean_keepdim, sqrt, broadcast_div
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let ms = v.sqr()?.mean_keepdim(D::Minus1)?;
        let denom = (ms + 1e-6)?.sqrt()?;
        let normed = v.broadcast_div(&denom)?;
        check("rmsnorm blocks", &v, normed.sum_all()?)?;
    }
    {
        // narrow + cat (rotary/kv-cache pattern)
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let a = v.narrow(0, 0, 2)?;
        let b = v.narrow(0, 2, 2)?;
        let loss = Tensor::cat(&[&b, &a], 0)?.sum_all()?; // rotate_half-like
        check("narrow+cat (rope-ish)", &v, loss)?;
    }
    // Combined non-degenerate chain: inject → matmul(randn) → log_softmax → index.
    {
        let v = Var::from_tensor(&Tensor::randn(0f32, 1f32, 4, &dev)?)?;
        let base = Tensor::ones((2, 4), DType::F32, &dev)?;
        let xs = base.broadcast_add(&v.reshape((1, 4))?)?; // [2,4]
        let w = Tensor::randn(0f32, 1f32, (4, 5), &dev)?;
        let logits = xs.matmul(&w)?; // [2,5]
        let lp = candle_nn::ops::log_softmax(&logits.i(0)?, D::Minus1)?;
        let loss = lp.i(0)?.neg()?;
        check("chain inject→mm→lsm", &v, loss)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn autograd_report() {
        let report = super::autograd_selfcheck().expect("selfcheck ran");
        eprintln!("\ncandle autograd self-check:\n{report}");
    }

    // #3 gist generalization: does a learned gist vector generalize to held-out
    // queries better than / as well as showing the k examples in context?
    #[allow(clippy::too_many_arguments)]
    fn run_gist_task<Fq: Fn(&str) -> String, Fe: Fn(&str, &str) -> String>(
        b: &mut crate::CandleBackend,
        name: &str,
        fmt_q: Fq,
        fmt_ex: Fe,
        pos_label: &str,
        neg_label: &str,
        train: &[(&str, bool)],
        test: &[(&str, bool)],
        layer: usize,
        steps: usize,
        lr: f64,
    ) {
        use engram_core::backend::Backend;
        let tid = |b: &crate::CandleBackend, s: &str| b.tokenize(s).unwrap()[0] as usize;
        let (pid, nid) = (tid(b, pos_label), tid(b, neg_label));
        let train_pairs: Vec<(Vec<u32>, usize)> = train
            .iter()
            .map(|(t, p)| (b.tokenize(&fmt_q(t)).unwrap(), if *p { pid } else { nid }))
            .collect();
        let triple = |b: &crate::CandleBackend, prompt: &str, p: bool| {
            let (g, w) = if p { (pid, nid) } else { (nid, pid) };
            (b.tokenize(prompt).unwrap(), g, w)
        };
        let test_bare: Vec<_> = test.iter().map(|(t, p)| triple(b, &fmt_q(t), *p)).collect();
        let ctx: String = train
            .iter()
            .map(|(t, p)| fmt_ex(t, if *p { pos_label } else { neg_label }))
            .collect::<Vec<_>>()
            .join("");
        let test_ctx: Vec<_> =
            test.iter().map(|(t, p)| triple(b, &format!("{ctx}{}", fmt_q(t)), *p)).collect();

        let zs = b.eval_choice_acc(&test_bare, None).unwrap();
        let fc = b.eval_choice_acc(&test_ctx, None).unwrap();
        let gist = b.learn_gist(&train_pairs, layer, steps, lr).unwrap();
        let ga = b.eval_choice_acc(&test_bare, Some((layer, &gist))).unwrap();
        eprintln!("{name:10}  zero-shot={zs:.2}  full-context={fc:.2}  GIST={ga:.2}  (n={})", test.len());
    }

    #[test]
    #[ignore = "loads model + trains gist vectors; run with --ignored --nocapture"]
    fn gist_generalization() {
        use crate::CandleBackend;
        use engram_core::backend::Device;
        let mut b = CandleBackend::load("Qwen/Qwen2.5-1.5B-Instruct", Device::Cpu).unwrap();
        let (layer, steps, lr) = (14usize, 15usize, 0.1);

        // Task 1 — sentiment (semantic).
        let s_train = [
            ("The film was a masterpiece, I loved it.", true),
            ("Absolutely terrible, a total waste of time.", false),
            ("A delightful, heartwarming story.", true),
            ("Boring, predictable and painfully dull.", false),
            ("Brilliant acting and a gripping plot.", true),
            ("I hated it; awful from start to finish.", false),
        ];
        let s_test = [
            ("What a wonderful, uplifting experience.", true),
            ("Dreadful and disappointing throughout.", false),
            ("An excellent, moving triumph.", true),
            ("A dull, lifeless bore.", false),
            ("Charming and thoroughly enjoyable.", true),
            ("Cheap, forgettable and bad.", false),
        ];
        run_gist_task(
            &mut b, "sentiment",
            |t| format!("Review: {t}\nSentiment:"),
            |t, l| format!("Review: {t}\nSentiment:{l}\n\n"),
            " positive", " negative", &s_train, &s_test, layer, steps, lr,
        );

        // Task 2 — hidden rule: label A iff the word contains the letter 'e'
        // (opaque A/B labels, so it is genuine induction, not prior knowledge).
        let r_train = [
            ("tree", true), ("cat", false), ("green", true),
            ("sun", false), ("seven", true), ("corn", false),
        ];
        let r_test = [
            ("bee", true), ("map", false), ("three", true),
            ("dog", false), ("queen", true), ("pot", false),
        ];
        run_gist_task(
            &mut b, "rule(e→A)",
            |t| format!("Word: {t}\nLabel:"),
            |t, l| format!("Word: {t}\nLabel:{l}\n\n"),
            " A", " B", &r_train, &r_test, layer, steps, lr,
        );
    }

    #[test]
    #[ignore = "loads the 1.5B model; run with --ignored --nocapture"]
    fn learn_exact_smoke() {
        use crate::CandleBackend;
        use engram_core::backend::{Backend, Device};
        let mut b = CandleBackend::load("Qwen/Qwen2.5-1.5B-Instruct", Device::Cpu).unwrap();
        let probe = b.tokenize("All in all, the movie was").unwrap();
        let target = b.tokenize(" great").unwrap()[0] as usize;
        let (losses, learned) = b.learn_steering_exact(&probe, target, 20, 12, 0.1).unwrap();
        let norm: f32 = learned.iter().map(|x| x * x).sum::<f32>().sqrt();
        eprintln!(
            "\nexact-autograd learn: loss {:.3} -> {:.3}, |v|={:.3}",
            losses[0],
            losses.last().unwrap(),
            norm
        );
        assert!(losses.last().unwrap() < &losses[0], "loss should fall with exact gradients");
        assert!(norm > 0.0, "vector should move off zero");
    }
}
