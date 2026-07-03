//! engram-web — the Web Flight Deck.
//!
//! A fourth frontend that speaks only the engram Tap surface, over HTTP instead
//! of stdio. It shares the exact same `engram_deck::Engine` as the MCP deck — the
//! two differ only in transport — and serves a self-contained browser UI plus a
//! tiny JSON API (`GET /tools`, `POST /call`). Like every deck it builds on
//! `engram-core` + the backend with no model code of its own (SPEC §4), loads the
//! model once, and reads the same on-disk snapshots the CLI and MCP deck write.
//!
//! Config (argv overrides env overrides default):
//!   --model <id>   / ENGRAM_MODEL          (default Qwen/Qwen2.5-1.5B-Instruct)
//!   --device <dev> / ENGRAM_DEVICE         (cpu | cuda | cuda:N; default cpu)
//!   --dir <path>   / ENGRAM_SNAPSHOT_DIR   (default data/snapshots)
//!   --host <ip>    / ENGRAM_HOST           (default 127.0.0.1 — local only)
//!   --port <n>     / ENGRAM_PORT           (default 8777)

mod http;

use engram_core::backend::Device;
use engram_deck::Engine;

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
    device_str: String,
    dir: String,
    host: String,
    port: u16,
}

fn parse_config() -> Result<Config, String> {
    let mut model = std::env::var("ENGRAM_MODEL").unwrap_or_else(|_| "Qwen/Qwen2.5-1.5B-Instruct".to_string());
    let mut device_str = std::env::var("ENGRAM_DEVICE").unwrap_or_else(|_| "cpu".to_string());
    let mut dir = std::env::var("ENGRAM_SNAPSHOT_DIR").unwrap_or_else(|_| "data/snapshots".to_string());
    let mut host = std::env::var("ENGRAM_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port: u16 = std::env::var("ENGRAM_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8777);

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut val = || args.next().ok_or_else(|| format!("flag {flag} needs a value"));
        match flag.as_str() {
            "--model" => model = val()?,
            "--device" => device_str = val()?,
            "--dir" => dir = val()?,
            "--host" => host = val()?,
            "--port" => port = val()?.parse().map_err(|_| "--port must be a number".to_string())?,
            "-h" | "--help" => {
                return Err("usage: engram-web [--model <id>] [--device cpu|cuda|cuda:N] [--dir <path>] [--host <ip>] [--port <n>]".to_string())
            }
            other => return Err(format!("unknown flag '{other}' (try --help)")),
        }
    }
    let device = parse_device(&device_str)?;
    Ok(Config { model, device, device_str, dir, host, port })
}

fn main() -> std::io::Result<()> {
    let cfg = match parse_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[engram-web] {e}");
            std::process::exit(2);
        }
    };
    eprintln!(
        "[engram-web] model={} device={} dir={}",
        cfg.model, cfg.device_str, cfg.dir
    );
    let engine = Engine::new(cfg.model.clone(), cfg.device, cfg.dir.clone());
    let server = http::Server::new(engine, cfg.model, cfg.device_str, cfg.dir);
    server.serve(&cfg.host, cfg.port)
}
