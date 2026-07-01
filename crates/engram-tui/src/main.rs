//! engram-tui — the second Flight Deck: an interactive terminal UI over the same
//! `engram-backend-candle` library the CLI uses. No new model code; it drives the
//! public steering API (`steering_vector` / `set_steering_vec`) to turn the L1
//! steering sweep into a *live dial* — the project's north star, made tactile.
//!
//! Controls: ←/→ change α · ↑/↓ change the α step · `[`/`]` change the injection
//! layer (rebuilds the vector) · `0` reset α · `r` refresh · `q`/Esc quit.

use anyhow::{Context, Result};
use clap::Parser;
use engram_backend_candle::CandleBackend;
use engram_core::backend::Device;
use engram_core::{inspector, Backend, SamplerConfig};
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Wrap};
use ratatui::Frame;
use std::time::Duration;

/// Largest |α| the dial can reach (residual magnitude added after the layer).
const ALPHA_MAX: f64 = 64.0;

#[derive(Parser)]
#[command(name = "engram-tui", about = "Interactive latent-steering dial (Flight Deck TUI)")]
struct Args {
    #[arg(long, default_value = "Qwen/Qwen2.5-1.5B-Instruct")]
    model: String,
    /// Inference device: `cpu`, `cuda` (= cuda:0), or `cuda:N`.
    #[arg(long, default_value = "cpu")]
    device: String,
    /// Decoder layer after which to inject the steering vector.
    #[arg(long, default_value_t = 14)]
    layer: usize,
    /// Neutral probe prompt; the dial reads the next-token distribution after it.
    #[arg(long, default_value = "All in all, the movie was")]
    probe: String,
    /// Positive / negative readout tokens (first sub-token is used).
    #[arg(long, default_value = " great")]
    pos_token: String,
    #[arg(long, default_value = " terrible")]
    neg_token: String,
    /// Tokens of steered continuation to show (coherence eyeball).
    #[arg(long, default_value_t = 14)]
    gen: usize,
    /// Initial α (residual magnitude added after the layer). Accepts negatives,
    /// e.g. `--alpha -16` (steer toward the negative token).
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    alpha: f64,
    /// Compute one readout at the initial α, print it, and exit — no TUI. Useful
    /// for a headless smoke test or scripting a single dial position.
    #[arg(long)]
    once: bool,
}

fn parse_device(s: &str) -> Result<Device> {
    match s {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "gpu" => Ok(Device::Cuda(0)),
        other => other
            .strip_prefix("cuda:")
            .context("device must be cpu | cuda | cuda:N")?
            .parse()
            .map(Device::Cuda)
            .context("invalid cuda index"),
    }
}

/// The contrastive example sets the steering vector is built from (same as the
/// CLI `steer` command, so the dial and the sweep agree).
fn example_sets() -> (Vec<String>, Vec<String>) {
    let to_vec = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let pos = to_vec(&[
        "I love this so much, it's absolutely wonderful and delightful!",
        "What a fantastic, joyful, brilliant experience.",
        "This is amazing, superb, and truly excellent.",
        "Everything here is great, happy, and beautiful.",
        "An outstanding, marvelous, and lovely day.",
    ]);
    let neg = to_vec(&[
        "I hate this so much, it's absolutely awful and dreadful.",
        "What a terrible, miserable, gloomy experience.",
        "This is horrible, dreadful, and truly appalling.",
        "Everything here is bad, sad, and ugly.",
        "A disgusting, dismal, and lousy day.",
    ]);
    (pos, neg)
}

struct App {
    backend: CandleBackend,
    layer: usize,
    vector: Vec<f32>,
    pos: Vec<String>,
    neg: Vec<String>,
    probe_tok: Vec<u32>,
    probe_text: String,
    pos_token: String,
    neg_token: String,
    pos_id: usize,
    neg_id: usize,
    gen: usize,
    alpha: f64,
    step: f64,
    // Live readout of the last recompute.
    p_pos: f32,
    p_neg: f32,
    top1: f32,
    entropy: f32,
    logodds: f32,
    continuation: String,
}

impl App {
    /// Inject `alpha · vector` at `layer`, prefill the probe, and read the steered
    /// next-token distribution plus a short greedy continuation.
    fn recompute(&mut self) -> Result<()> {
        let greedy = SamplerConfig::greedy();
        self.backend.set_steering_vec(self.layer, &self.vector, self.alpha)?;
        let sr = self.backend.prefill(&self.probe_tok, &greedy)?;
        let probs = inspector::softmax(&sr.logits);
        self.p_pos = probs.get(self.pos_id).copied().unwrap_or(0.0);
        self.p_neg = probs.get(self.neg_id).copied().unwrap_or(0.0);
        self.top1 = probs.iter().cloned().fold(0.0f32, f32::max);
        self.entropy = probs.iter().filter(|&&p| p > 0.0).map(|&p| -p * p.ln()).sum();
        self.logodds = (self.p_pos.max(1e-9) / self.p_neg.max(1e-9)).ln();

        let mut cont = vec![sr.token];
        let mut feed = sr.token;
        for _ in 0..self.gen.saturating_sub(1) {
            let s = self.backend.step(feed, &greedy)?;
            cont.push(s.token);
            feed = s.token;
        }
        self.continuation = self.backend.detokenize(&cont)?.replace('\n', " ");
        Ok(())
    }

    /// Rebuild the contrastive vector at the current layer (after `[`/`]`).
    fn rebuild_vector(&mut self) -> Result<()> {
        self.vector = self.backend.steering_vector(&self.pos, &self.neg, self.layer)?;
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = parse_device(&args.device)?;

    // Load + build outside the alternate screen so any error prints normally.
    eprintln!("Loading {} …", args.model);
    let mut backend = CandleBackend::load(&args.model, device)?;
    let (pos, neg) = example_sets();
    eprintln!("Building steering vector at layer {} …", args.layer);
    let vector = backend.steering_vector(&pos, &neg, args.layer)?;
    let probe_tok = backend.tokenize(&args.probe)?;
    let pos_id = *backend.tokenize(&args.pos_token)?.first().context("empty --pos-token")? as usize;
    let neg_id = *backend.tokenize(&args.neg_token)?.first().context("empty --neg-token")? as usize;

    let mut app = App {
        backend,
        layer: args.layer,
        vector,
        pos,
        neg,
        probe_tok,
        probe_text: args.probe,
        pos_token: args.pos_token,
        neg_token: args.neg_token,
        pos_id,
        neg_id,
        gen: args.gen,
        alpha: args.alpha,
        step: 2.0,
        p_pos: 0.0,
        p_neg: 0.0,
        top1: 0.0,
        entropy: 0.0,
        logodds: 0.0,
        continuation: String::new(),
    };
    app.recompute()?;

    if args.once {
        println!("layer {}  α {:+.1}", app.layer, app.alpha);
        println!("P(pos)={:.3}  P(neg)={:.3}  log-odds={:+.2}", app.p_pos, app.p_neg, app.logodds);
        println!("entropy={:.3}  top1={:.3}", app.entropy, app.top1);
        println!("continuation: {}", app.continuation);
        return Ok(());
    }

    let mut terminal = ratatui::init();
    let res = run(&mut terminal, &mut app);
    ratatui::restore();
    res
}

fn run(terminal: &mut ratatui::DefaultTerminal, app: &mut App) -> Result<()> {
    // Highest layer whose injection point (layer+1) is a valid activation index.
    let max_layer = app.backend.num_layers().saturating_sub(2);
    loop {
        terminal.draw(|f| ui(f, app))?;
        if !event::poll(Duration::from_millis(250))? {
            continue;
        }
        let Event::Key(key) = event::read()? else { continue };
        if key.kind != KeyEventKind::Press {
            continue;
        }
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => break,
            KeyCode::Left => {
                app.alpha = (app.alpha - app.step).max(-ALPHA_MAX);
                app.recompute()?;
            }
            KeyCode::Right => {
                app.alpha = (app.alpha + app.step).min(ALPHA_MAX);
                app.recompute()?;
            }
            KeyCode::Up => app.step = (app.step * 2.0).min(16.0),
            KeyCode::Down => app.step = (app.step / 2.0).max(0.5),
            KeyCode::Char('0') => {
                app.alpha = 0.0;
                app.recompute()?;
            }
            KeyCode::Char('r') => app.recompute()?,
            KeyCode::Char('[') if app.layer > 0 => {
                app.layer -= 1;
                app.rebuild_vector()?;
                app.recompute()?;
            }
            KeyCode::Char(']') if app.layer < max_layer => {
                app.layer += 1;
                app.rebuild_vector()?;
                app.recompute()?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn ui(f: &mut Frame, app: &App) {
    let chunks = Layout::vertical([
        Constraint::Length(4), // header
        Constraint::Length(3), // alpha
        Constraint::Length(3), // P(pos)
        Constraint::Length(3), // P(neg)
        Constraint::Length(4), // readout
        Constraint::Min(4),    // continuation
        Constraint::Length(3), // footer
    ])
    .split(f.area());

    let header = Paragraph::new(vec![
        Line::from(Span::styled(
            "engram — latent steering dial",
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "layer {}  ·  probe: {:?}  ·  readout P({:?}) vs P({:?})",
            app.layer,
            app.probe_text,
            app.pos_token.trim(),
            app.neg_token.trim(),
        )),
    ])
    .block(Block::default().borders(Borders::ALL).title(" Flight Deck #2 (TUI) "));
    f.render_widget(header, chunks[0]);

    let alpha_ratio = ((app.alpha + ALPHA_MAX) / (2.0 * ALPHA_MAX)).clamp(0.0, 1.0);
    let alpha_gauge = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" α (residual magnitude) "))
        .gauge_style(Style::default().fg(Color::Blue))
        .ratio(alpha_ratio)
        .label(format!("α = {:+.1}   (step {:.1})", app.alpha, app.step));
    f.render_widget(alpha_gauge, chunks[1]);

    let pos_gauge = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(format!(" P({}) ", app.pos_token.trim())))
        .gauge_style(Style::default().fg(Color::Green))
        .ratio((app.p_pos as f64).clamp(0.0, 1.0))
        .label(format!("{:.3}", app.p_pos));
    f.render_widget(pos_gauge, chunks[2]);

    let neg_gauge = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(format!(" P({}) ", app.neg_token.trim())))
        .gauge_style(Style::default().fg(Color::Red))
        .ratio((app.p_neg as f64).clamp(0.0, 1.0))
        .label(format!("{:.3}", app.p_neg));
    f.render_widget(neg_gauge, chunks[3]);

    let readout = Paragraph::new(vec![
        Line::from(format!("log-odds  P(pos)/P(neg) : {:+.2} nats", app.logodds)),
        Line::from(format!(
            "coherence  entropy : {:.3} nats   ·   top-1 prob : {:.3}",
            app.entropy, app.top1
        )),
    ])
    .block(Block::default().borders(Borders::ALL).title(" Readout "));
    f.render_widget(readout, chunks[4]);

    let cont = Paragraph::new(app.continuation.as_str())
        .wrap(Wrap { trim: true })
        .block(Block::default().borders(Borders::ALL).title(" Steered continuation "));
    f.render_widget(cont, chunks[5]);

    let footer = Paragraph::new(
        "←/→ α    ↑/↓ step    [ ] layer    0 reset    r refresh    q quit",
    )
    .style(Style::default().fg(Color::DarkGray))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(footer, chunks[6]);
}
