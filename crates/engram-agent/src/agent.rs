use std::sync::Arc;

use anyhow::Result;
use engram_soma::{ChatRequest, Message, Reasoner};
use serde_json::json;

use crate::router::MemoryRouter;
use crate::tool::ToolRegistry;

/// Drives a [`Reasoner`] through reason → tool-call → dispatch → feedback until
/// it produces a final text answer or hits `max_iters`.
///
/// Memory injection is layered (see `docs/research-brief-memory-injection.md`):
/// an optional pre-loop [`MemoryRouter`] primes the loop with recalled memory
/// (Strategy C / the SeaKR-style uncertainty trigger), while the memory tools in
/// the [`ToolRegistry`] give the model on-demand, self-directed recall
/// (Strategy A / MemGPT-style). Both can be active at once.
pub struct AgentLoop<R: Reasoner> {
    reasoner: R,
    tools: ToolRegistry,
    router: Option<Arc<dyn MemoryRouter>>,
    system: Option<String>,
    max_iters: usize,
    verbose: bool,
}

impl<R: Reasoner> AgentLoop<R> {
    pub fn new(reasoner: R, tools: ToolRegistry) -> Self {
        Self {
            reasoner,
            tools,
            router: None,
            system: None,
            max_iters: 8,
            verbose: false,
        }
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    /// Attach a pre-loop memory router (Strategy C / uncertainty trigger). On a
    /// fresh conversation it runs once before the first reasoning turn and, if it
    /// decides to inject, primes the loop with a system message carrying the
    /// recalled memory. Layers with the on-demand memory tools, if registered.
    pub fn with_router(mut self, router: Arc<dyn MemoryRouter>) -> Self {
        self.router = Some(router);
        self
    }

    pub fn with_max_iters(mut self, n: usize) -> Self {
        self.max_iters = n.max(1);
        self
    }

    /// Log each tool call and result to stderr.
    pub fn verbose(mut self, v: bool) -> Self {
        self.verbose = v;
        self
    }

    /// Run one user turn to completion. `history` carries prior messages so the
    /// caller can maintain a conversation across turns; pass `&mut Vec::new()`
    /// for a fresh conversation.
    pub async fn run_with_history(
        &self,
        history: &mut Vec<Message>,
        user: impl Into<String>,
    ) -> Result<String> {
        let is_fresh = history.is_empty();
        if is_fresh {
            if let Some(s) = &self.system {
                history.push(Message::system(s.clone()));
            }
        }
        let user = user.into();

        // Pre-loop priming (Strategy C / SeaKR-style uncertainty trigger): run the
        // router once per conversation (on the first turn), and if it decides to
        // inject, seed the loop with a system message carrying recalled memory so
        // it starts "warm". Best-effort — a routing error never fails the turn.
        if is_fresh {
            if let Some(router) = &self.router {
                match router.route(&user).await {
                    Ok(d) if d.should_inject => {
                        if self.verbose {
                            eprintln!(
                                "[router] inject — {} (uncertainty={:?})",
                                d.reason, d.uncertainty
                            );
                        }
                        if let Some(ctx) = d.context {
                            history.push(Message::system(format!(
                                "Relevant information recalled from long-term memory:\n{ctx}"
                            )));
                        }
                    }
                    Ok(d) => {
                        if self.verbose {
                            eprintln!("[router] skip — {}", d.reason);
                        }
                    }
                    Err(e) => {
                        if self.verbose {
                            eprintln!("[router] error (continuing without priming): {e}");
                        }
                    }
                }
            }
        }

        history.push(Message::user(user));

        for iter in 0..self.max_iters {
            // On the final allowed turn, withhold tools so the model must answer
            // in text rather than issuing another (unresolvable) tool call.
            let final_turn = iter + 1 == self.max_iters;
            let mut req = ChatRequest::new(history.clone());
            if !final_turn && !self.tools.is_empty() {
                req = req.with_tools(self.tools.specs());
            }

            let resp = self.reasoner.generate(req).await?;

            if resp.tool_calls.is_empty() {
                let answer = resp.content.unwrap_or_default();
                history.push(Message::assistant(answer.clone()));
                return Ok(answer);
            }

            history.push(Message::assistant_tool_calls(resp.tool_calls.clone()));
            for tc in &resp.tool_calls {
                if self.verbose {
                    eprintln!("[agent] → {}({})", tc.name, tc.arguments);
                }
                let content = match self.tools.dispatch(&tc.name, tc.arguments.clone()).await {
                    Ok(v) => v.to_string(),
                    Err(e) => json!({ "error": e.to_string() }).to_string(),
                };
                if self.verbose {
                    eprintln!("[agent] ← {content}");
                }
                history.push(Message::tool(tc.id.clone(), content));
            }
        }

        Ok(String::from(
            "[agent] reached max_iters without a final answer",
        ))
    }

    /// Convenience: run a single user turn in a fresh conversation.
    pub async fn run(&self, user: impl Into<String>) -> Result<String> {
        let mut history = Vec::new();
        self.run_with_history(&mut history, user).await
    }
}
