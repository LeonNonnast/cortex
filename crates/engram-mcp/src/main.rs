//! engram-mcp — the MCP Flight Deck (Roadmap 5.1).
//!
//! A second, non-CLI frontend that speaks ONLY the engram Tap protocol: an MCP
//! server (JSON-RPC 2.0 over stdio) exposing snapshot / branch / resume / tree /
//! diff / probe / run as tools. It builds entirely on `engram-core` +
//! `engram-backend-candle` — no model code of its own — proving the Flight
//! Deck / core layer split a second time (SPEC §4). The model is loaded once and
//! reused across tool calls: the compute-amortization thesis of Phase 5, made
//! usable as a service.
//!
//! Config (argv overrides env overrides default):
//!   --model <id>   / ENGRAM_MODEL          (default Qwen/Qwen2.5-1.5B-Instruct)
//!   --device <dev> / ENGRAM_DEVICE         (cpu | cuda | cuda:N; default cpu)
//!   --dir <path>   / ENGRAM_SNAPSHOT_DIR   (default data/snapshots)

mod jsonrpc;
mod mcp;

use engram_core::backend::Device;
use engram_deck::Engine;
use std::io::{self, BufReader};

fn parse_device(s: &str) -> Result<Device, String> {
    match s {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "gpu" => Ok(Device::Cuda(0)),
        other => other
            .strip_prefix("cuda:")
            .and_then(|n| n.parse().ok())
            .map(Device::Cuda)
            .ok_or_else(|| format!("invalid device '{other}' (expected cpu | cuda | cuda:N)")),
    }
}

struct Config {
    model: String,
    device: Device,
    dir: String,
}

fn parse_config() -> Result<Config, String> {
    let mut model = std::env::var("ENGRAM_MODEL").unwrap_or_else(|_| "Qwen/Qwen2.5-1.5B-Instruct".to_string());
    let mut device_str = std::env::var("ENGRAM_DEVICE").unwrap_or_else(|_| "cpu".to_string());
    let mut dir = std::env::var("ENGRAM_SNAPSHOT_DIR").unwrap_or_else(|_| "data/snapshots".to_string());

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut val = || args.next().ok_or_else(|| format!("flag {flag} needs a value"));
        match flag.as_str() {
            "--model" => model = val()?,
            "--device" => device_str = val()?,
            "--dir" => dir = val()?,
            "-h" | "--help" => {
                return Err("usage: engram-mcp [--model <id>] [--device cpu|cuda|cuda:N] [--dir <path>]".to_string())
            }
            other => return Err(format!("unknown flag '{other}' (try --help)")),
        }
    }
    Ok(Config { model, device: parse_device(&device_str)?, dir })
}

fn main() -> io::Result<()> {
    let cfg = match parse_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[engram-mcp] {e}");
            std::process::exit(2);
        }
    };
    eprintln!(
        "[engram-mcp] ready — model={} device={} dir={} (model loads lazily on first inference tool)",
        cfg.model, cfg.device, cfg.dir
    );

    let engine = Engine::new(cfg.model, cfg.device, cfg.dir);
    let server = mcp::Server::new(engine, "engram-mcp", env!("CARGO_PKG_VERSION"));

    let stdin = io::stdin();
    let stdout = io::stdout();
    jsonrpc::serve(server, BufReader::new(stdin.lock()), stdout.lock())
}
