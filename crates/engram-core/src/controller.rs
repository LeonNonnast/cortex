//! Runtime Controller: orchestrates a generation run over a [`Backend`] and
//! emits telemetry on the [`Bus`].

use crate::backend::{Backend, LayerActivations, SamplerConfig, StepResult};
use crate::inspector;
use crate::protocol::Event;
use crate::telemetry::Bus;
use anyhow::{ensure, Result};

pub struct GenerateOutput {
    pub prompt_tokens: Vec<u32>,
    pub tokens: Vec<u32>,
    pub text: String,
    /// Activations captured at the final generated token.
    pub final_activations: LayerActivations,
}

pub struct Controller<B: Backend> {
    pub backend: B,
    pub bus: Bus,
}

impl<B: Backend> Controller<B> {
    pub fn new(backend: B) -> Self {
        Self { backend, bus: Bus::new() }
    }

    /// Announce the loaded model on the bus.
    pub fn announce(&mut self) {
        self.bus.emit(Event::ModelLoaded {
            model_id: self.backend.model_id().to_string(),
            device: self.backend.device(),
            num_layers: self.backend.num_layers(),
        });
    }

    /// Generate `n` tokens from `prompt`, emitting an event per step.
    pub fn generate(
        &mut self,
        prompt: &str,
        n: usize,
        sampler: &SamplerConfig,
    ) -> Result<GenerateOutput> {
        ensure!(n >= 1, "n must be >= 1");
        let prompt_tokens = self.backend.tokenize(prompt)?;

        let mut tokens: Vec<u32> = Vec::with_capacity(n);
        let mut position = prompt_tokens.len();

        let mut sr = self.backend.prefill(&prompt_tokens, sampler)?;
        tokens.push(sr.token);
        self.emit_step(position, &sr);

        for _ in 1..n {
            let input = sr.token;
            sr = self.backend.step(input, sampler)?;
            position += 1;
            tokens.push(sr.token);
            self.emit_step(position, &sr);
        }

        let text = self.backend.detokenize(&tokens)?;
        Ok(GenerateOutput {
            prompt_tokens,
            tokens,
            text,
            final_activations: sr.activations,
        })
    }

    fn emit_step(&mut self, position: usize, sr: &StepResult) {
        let text = self.backend.detokenize(&[sr.token]).unwrap_or_default();
        self.bus.emit(Event::TokenGenerated { position, token: sr.token, text });
        let l2 = inspector::l2_norm_per_layer(&sr.activations);
        self.bus.emit(Event::ActivationCaptured { position, l2_per_layer: l2 });
    }
}
