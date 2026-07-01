#!/usr/bin/env python3
"""Build the engram Cockpit — a self-contained HTML view over the analytics log.

Reads an append-only analytics log (JSONL, one measurement run per line, written
by `engram bench|probe-set|geom`) and emits a browser cockpit that shows:
  - Tempo / break-even / extrapolation  (from `bench` runs)
  - Quality vs. space, with the best trade-offs highlighted (from `probe-set`)
  - A run history with a regression flag (worse-than-previous, same config)

Usage:  python3 tools/build_cockpit.py [analytics.jsonl] [out_dir]
Writes: <out_dir>/cockpit.body.html  (body-only, for the Artifact publisher)
        <out_dir>/cockpit.html       (standalone, double-clickable locally)

Re-run it after new measurement runs to refresh the cockpit.
"""
import json
import sys
from pathlib import Path

LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/analytics.jsonl")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")


def load_runs(path: Path):
    runs = []
    if not path.exists():
        return runs
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # skip malformed lines rather than fail the whole build
    runs.sort(key=lambda r: r.get("ts_unix", 0))
    return runs


def main():
    runs = load_runs(LOG)
    data_json = json.dumps(runs, ensure_ascii=False)

    body = TEMPLATE.replace("/*__DATA__*/", data_json)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cockpit.body.html").write_text(body, encoding="utf-8")
    standalone = (
        "<!doctype html><html lang=\"de\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>engram Cockpit</title></head><body>" + body + "</body></html>"
    )
    (OUT / "cockpit.html").write_text(standalone, encoding="utf-8")
    print(f"{len(runs)} runs → {OUT/'cockpit.body.html'} and {OUT/'cockpit.html'}")


# The body-only page (inline <style> + content + inline <script>). All rendering
# is client-side from the injected DATA array, so the file is fully static.
TEMPLATE = r"""
<title>engram Cockpit</title>
<style>
  :root{
    --paper:#EDF1F5; --panel:#FFFFFF; --panel-2:#F7F9FB;
    --ink:#1B2530; --slate:#5A6B7B; --line:#D7DEE6;
    --accent:#2456C8; --accent-soft:#E7EDFB;
    --good:#1F9D57; --bad:#D64545; --warnbg:#FBEAEA; --goodbg:#E7F4EC;
    --mono:ui-monospace,"SF Mono","Cascadia Code",Menlo,Consolas,monospace;
    --sans:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  }
  *{box-sizing:border-box}
  .wrap{
    background:var(--paper); color:var(--ink); font-family:var(--sans);
    line-height:1.5; padding:28px 20px 64px; min-height:100%;
  }
  .col{max-width:1060px;margin:0 auto;display:flex;flex-direction:column;gap:22px}
  h1{font-size:26px;font-weight:700;letter-spacing:-.02em;margin:0;text-wrap:balance}
  h2{font-size:17px;font-weight:650;letter-spacing:-.01em;margin:0 0 2px}
  .sub{color:var(--slate);font-size:14px;margin:2px 0 0}
  .eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.14em;
    text-transform:uppercase;color:var(--accent);font-weight:600}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
    padding:20px 22px}
  .panel-note{color:var(--slate);font-size:13.5px;margin:6px 0 16px;max-width:64ch}
  .num{font-family:var(--mono);font-variant-numeric:tabular-nums}
  /* header readouts */
  .head{display:flex;flex-wrap:wrap;gap:20px;align-items:flex-end;
    justify-content:space-between}
  .readouts{display:flex;gap:14px;flex-wrap:wrap}
  .stat{background:var(--panel);border:1px solid var(--line);border-radius:10px;
    padding:12px 16px;min-width:132px}
  .stat .k{font-size:11.5px;color:var(--slate);letter-spacing:.02em}
  .stat .v{font-family:var(--mono);font-variant-numeric:tabular-nums;
    font-size:24px;font-weight:600;margin-top:3px}
  .stat .v.accent{color:var(--accent)}
  .stat small{font-family:var(--sans);font-size:13px;color:var(--slate);font-weight:400}
  /* extrapolator */
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:26px}
  @media(max-width:720px){.grid2{grid-template-columns:1fr}}
  .ctrl{margin-bottom:16px}
  .ctrl label{display:flex;justify-content:space-between;font-size:13.5px;
    margin-bottom:6px}
  .ctrl label b{font-family:var(--mono);font-weight:600}
  input[type=range]{width:100%;accent-color:var(--accent)}
  .bars{display:flex;flex-direction:column;gap:10px;margin-top:6px}
  .bar-row{display:grid;grid-template-columns:96px 1fr;align-items:center;gap:10px}
  .bar-row .lab{font-size:13px;color:var(--slate)}
  .bar-track{background:var(--panel-2);border:1px solid var(--line);border-radius:6px;
    height:30px;position:relative;overflow:hidden}
  .bar-fill{height:100%;display:flex;align-items:center;padding:0 8px;color:#fff;
    font-family:var(--mono);font-size:12.5px;white-space:nowrap;border-radius:5px 0 0 5px}
  .verdict{margin-top:16px;font-size:15px}
  .verdict b{font-family:var(--mono);color:var(--accent);font-size:17px}
  /* scatter */
  .scatter-wrap{overflow-x:auto}
  svg{display:block;max-width:100%}
  .legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--slate);
    margin-top:10px}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;
    vertical-align:middle;margin-right:5px}
  /* tables */
  .tbl-wrap{overflow-x:auto}
  table{border-collapse:collapse;width:100%;font-size:13px}
  th,td{text-align:right;padding:8px 12px;border-bottom:1px solid var(--line);
    white-space:nowrap}
  th:first-child,td:first-child{text-align:left}
  th{font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:var(--slate);
    font-weight:600}
  td.mono{font-family:var(--mono);font-variant-numeric:tabular-nums}
  tr:last-child td{border-bottom:none}
  .pill{display:inline-block;font-family:var(--mono);font-size:11px;padding:2px 8px;
    border-radius:999px;font-weight:600}
  .pill.good{background:var(--goodbg);color:var(--good)}
  .pill.bad{background:var(--warnbg);color:var(--bad)}
  .pill.flat{background:#EEF1F4;color:var(--slate)}
  .pill.win{background:var(--accent-soft);color:var(--accent)}
  .empty{color:var(--slate);font-size:14px;font-style:italic}
  .foot{color:var(--slate);font-size:12px;text-align:center;margin-top:8px}
  code{font-family:var(--mono);background:var(--panel-2);border:1px solid var(--line);
    padding:1px 5px;border-radius:5px;font-size:12.5px}
</style>

<div class="wrap"><div class="col">

  <header class="head">
    <div>
      <div class="eyebrow">engram · flight deck</div>
      <h1>Cockpit</h1>
      <p class="sub">Was das Speichern des „Denk-Lesezeichens" praktisch bringt — aus dem Labortagebuch <code>analytics.jsonl</code>.</p>
    </div>
    <div class="readouts" id="readouts"></div>
  </header>

  <section class="panel">
    <div class="eyebrow">Instrument 1</div>
    <h2>Tempo &amp; Break-even</h2>
    <p class="panel-note">Ein Dokument einmal lesen ist teuer; das gespeicherte Lesezeichen zurückzuladen ist quasi gratis. Stell hier deinen eigenen Fall ein — wie lang das Dokument ist und wie viele Fragen du stellst.</p>
    <div class="grid2">
      <div id="controls"></div>
      <div>
        <div class="bars" id="bars"></div>
        <div class="verdict" id="verdict"></div>
      </div>
    </div>
  </section>

  <section class="panel">
    <div class="eyebrow">Instrument 2</div>
    <h2>Qualität vs. Platz</h2>
    <p class="panel-note">Jeder Punkt ist eine Spar-Einstellung. Rechts = braucht viel Platz, oben = behält viel Qualität (Fakten-Treffer). <b style="color:var(--accent)">Blau umrandete</b> Punkte sind die besten Deals — keine andere Einstellung ist zugleich kleiner <em>und</em> besser.</p>
    <div class="scatter-wrap"><svg id="scatter" width="1000" height="440" role="img" aria-label="Qualität gegen Platz"></svg></div>
    <div class="legend">
      <span><span class="dot" style="background:var(--accent)"></span>bester Deal (Pareto)</span>
      <span><span class="dot" style="background:var(--slate)"></span>übrige Einstellung</span>
    </div>
    <div class="tbl-wrap" style="margin-top:16px"><table id="qtable"></table></div>
  </section>

  <section class="panel">
    <div class="eyebrow">Instrument 3</div>
    <h2>Historie &amp; Regression</h2>
    <p class="panel-note">Jede Messung in zeitlicher Reihenfolge. Die Ampel vergleicht einen Lauf mit dem vorigen <em>derselben</em> Einstellung — der Rauchmelder für Qualitätsverlust.</p>
    <div class="tbl-wrap"><table id="history"></table></div>
  </section>

  <p class="foot" id="foot"></p>

</div></div>

<script>
const DATA = /*__DATA__*/;
const bench = DATA.filter(r => r.cmd === "bench");
const probes = DATA.filter(r => r.cmd === "probe-set");

const fmt = (x, d=0) => x.toLocaleString("de-DE",{minimumFractionDigits:d,maximumFractionDigits:d});
const pct = x => fmt(x*100,0)+" %";
const ms2s = ms => ms/1000;
// Human duration from milliseconds.
function dur(ms){
  const s = ms/1000;
  if (s < 90) return fmt(s,1)+" s";
  const m = s/60;
  if (m < 90) return fmt(m,1)+" min";
  return fmt(m/60,1)+" h";
}
function tsHuman(ts){
  const d = new Date(ts*1000);
  return d.toLocaleString("de-DE",{day:"2-digit",month:"2-digit",hour:"2-digit",minute:"2-digit"});
}

/* ---------- header readouts ---------- */
(function(){
  const el = document.getElementById("readouts");
  if (!bench.length){ el.innerHTML = '<div class="empty">Noch keine Tempo-Messung.</div>'; return; }
  // Use the deepest-context bench: more tokens = a cleaner per-token estimate.
  const b = bench.reduce((a,c)=>(c.doc_tokens||0)>(a.doc_tokens||0)?c:a);
  el.innerHTML = `
    <div class="stat"><div class="k">Bestfall-Tempo</div><div class="v accent">${fmt(b.asymptote_speedup,1)}×</div></div>
    <div class="stat"><div class="k">Lesen (einmal)</div><div class="v">${fmt(ms2s(b.prefill_ms),1)}<small> s</small></div></div>
    <div class="stat"><div class="k">Lesezeichen laden</div><div class="v">${fmt(b.restore_ms,1)}<small> ms</small></div></div>
    <div class="stat"><div class="k">Messläufe</div><div class="v">${DATA.length}</div></div>`;
})();

/* ---------- Instrument 1: extrapolator ---------- */
(function(){
  const ctrls = document.getElementById("controls");
  const bars = document.getElementById("bars");
  const verdict = document.getElementById("verdict");
  if (!bench.length){ ctrls.innerHTML = '<div class="empty">Noch keine Tempo-Messung (führe <code>engram bench</code> aus).</div>'; return; }
  const b = bench.reduce((a,c)=>(c.doc_tokens||0)>(a.doc_tokens||0)?c:a);
  const WORDS_PER_TOK = 0.75;               // rough English/German average
  const prefillPerTok = b.prefill_ms / Math.max(1,b.doc_tokens);
  const genPerTok = b.generate_ms / Math.max(1,b.gen);
  const restore = b.restore_ms;

  const state = {words:2000, questions:20, answer:8};
  const defs = [
    {key:"words",     label:"Dokument-Länge",  unit:"Wörter",  min:50,  max:6000, step:50},
    {key:"questions", label:"Anzahl Fragen",   unit:"Fragen",  min:1,   max:200,  step:1},
    {key:"answer",    label:"Antwort-Länge",   unit:"Wörter",  min:1,   max:80,   step:1},
  ];
  ctrls.innerHTML = defs.map(d=>`
    <div class="ctrl">
      <label>${d.label} <b><span id="v_${d.key}"></span> ${d.unit}</b></label>
      <input type="range" id="s_${d.key}" min="${d.min}" max="${d.max}" step="${d.step}" value="${state[d.key]}">
    </div>`).join("");

  function render(){
    const docTok = state.words / WORDS_PER_TOK;
    const ansTok = state.answer / WORDS_PER_TOK;
    const Q = state.questions;
    const readOnce = docTok * prefillPerTok;
    const answerOnce = ansTok * genPerTok;
    const textMs   = Q * (readOnce + answerOnce);            // re-read every time
    const branchMs = readOnce + Q * (restore + answerOnce);  // read once, reuse
    const speed = textMs / branchMs;
    const saved = textMs - branchMs;
    const max = Math.max(textMs, branchMs);
    defs.forEach(d=>document.getElementById("v_"+d.key).textContent = fmt(state[d.key],0));
    bars.innerHTML = `
      <div class="bar-row"><span class="lab">jedes Mal<br>neu lesen</span>
        <div class="bar-track"><div class="bar-fill" style="width:${100*textMs/max}%;background:var(--slate)">${dur(textMs)}</div></div></div>
      <div class="bar-row"><span class="lab">mit<br>Lesezeichen</span>
        <div class="bar-track"><div class="bar-fill" style="width:${100*branchMs/max}%;background:var(--accent)">${dur(branchMs)}</div></div></div>`;
    verdict.innerHTML = speed >= 1.05
      ? `Bei ${fmt(Q,0)} Fragen: <b>${fmt(speed,1)}× schneller</b> — rund <b>${dur(saved)}</b> gespart.`
      : `Bei ${fmt(Q,0)} Fragen lohnt sich das Lesezeichen hier kaum (${fmt(speed,2)}×). Es zahlt sich bei <em>mehr</em> Fragen und <em>längeren</em> Dokumenten aus.`;
  }
  defs.forEach(d=>document.getElementById("s_"+d.key).addEventListener("input",e=>{
    state[d.key] = +e.target.value; render();
  }));
  render();
})();

/* ---------- Instrument 2: quality vs space ---------- */
(function(){
  const svg = document.getElementById("scatter");
  const tbl = document.getElementById("qtable");
  if (!probes.length){
    svg.style.display="none";
    tbl.innerHTML = '<tr><td class="empty">Noch keine Qualitäts-Messung (führe <code>engram probe-set</code> mit verschiedenen <code>--compress</code> aus).</td></tr>';
    return;
  }
  // one point per compress setting = its latest run; quality = fact-hit rate
  const byC = {};
  probes.forEach(p=>byC[p.compress]=p);
  const pts = Object.values(byC).map(p=>({
    name:p.compress,
    space:(p.pct_of_full ?? 1)*100,
    quality:(p.fact_total ? p.fact_hits/p.fact_total : 0)*100,
    kl:p.mean_kl, exact:p.exact_rate,
  }));
  // Pareto winners: some quality, and no other point both smaller AND better.
  // (A 0-quality point can be the cheapest but is never a sensible "deal".)
  pts.forEach(a=>{
    a.win = a.quality>0 && !pts.some(b=>b!==a && b.space<=a.space && b.quality>=a.quality && (b.space<a.space||b.quality>a.quality));
  });

  const W=1000,H=440,m={l:64,r:20,t:20,b:52};
  const x=v=>m.l+(v/100)*(W-m.l-m.r);
  const y=v=>H-m.b-(v/100)*(H-m.t-m.b);
  let s=`<rect x="0" y="0" width="${W}" height="${H}" fill="#F7F9FB" rx="8"/>`;
  for(let g=0;g<=100;g+=25){
    s+=`<line x1="${x(g)}" y1="${m.t}" x2="${x(g)}" y2="${H-m.b}" stroke="#E3E9F0"/>`;
    s+=`<line x1="${m.l}" y1="${y(g)}" x2="${W-m.r}" y2="${y(g)}" stroke="#E3E9F0"/>`;
    s+=`<text x="${x(g)}" y="${H-m.b+20}" fill="#5A6B7B" font-size="11" text-anchor="middle" font-family="var(--mono)">${g}%</text>`;
    s+=`<text x="${m.l-10}" y="${y(g)+4}" fill="#5A6B7B" font-size="11" text-anchor="end" font-family="var(--mono)">${g}%</text>`;
  }
  s+=`<text x="${(m.l+W-m.r)/2}" y="${H-8}" fill="#1B2530" font-size="12.5" text-anchor="middle">Platz &rarr; (% des vollen Zustands, kleiner ist besser)</text>`;
  s+=`<text transform="translate(16 ${(m.t+H-m.b)/2}) rotate(-90)" fill="#1B2530" font-size="12.5" text-anchor="middle">Qualität &rarr; (Fakten-Treffer)</text>`;
  pts.forEach(p=>{
    const c = p.win ? "#2456C8" : "#8797A8";
    const r = p.win ? 8 : 6;
    s+=`<circle cx="${x(p.space)}" cy="${y(p.quality)}" r="${r}" fill="${p.win?'#2456C8':'#C4CFDB'}" stroke="${c}" stroke-width="${p.win?2.5:1.5}"><title>${p.name}: ${fmt(p.quality,0)}% Treffer bei ${fmt(p.space,0)}% Platz</title></circle>`;
    s+=`<text x="${x(p.space)+11}" y="${y(p.quality)+4}" fill="#1B2530" font-size="12" font-family="var(--mono)">${p.name}</text>`;
  });
  svg.innerHTML=s;

  pts.sort((a,b)=>a.space-b.space);
  tbl.innerHTML = `<thead><tr><th>Einstellung</th><th>Platz</th><th>Fakten-Treffer</th><th>exakt</th><th>mittl. KL</th><th></th></tr></thead><tbody>`+
    pts.map(p=>`<tr><td class="mono">${p.name}</td><td class="mono">${fmt(p.space,0)}%</td><td class="mono">${fmt(p.quality,0)}%</td><td class="mono">${fmt(p.exact*100,0)}%</td><td class="mono">${p.kl.toExponential(1)}</td><td>${p.win?'<span class="pill win">bester Deal</span>':''}</td></tr>`).join("")+`</tbody>`;
})();

/* ---------- Instrument 3: history + regression ---------- */
(function(){
  const tbl = document.getElementById("history");
  if (!DATA.length){ tbl.innerHTML='<tr><td class="empty">Labortagebuch ist leer.</td></tr>'; return; }
  const prevByKey = {};
  const rows = DATA.map(r=>{
    let metric="", flag="";
    if (r.cmd==="bench"){
      metric = `${fmt(r.asymptote_speedup,1)}× · ${r.doc_tokens} Tok`;
      const key="bench:"+r.doc_tokens+":"+r.gen, prev=prevByKey[key];
      if (prev){
        const d=r.asymptote_speedup-prev;
        flag = Math.abs(d)<0.05*prev ? '<span class="pill flat">stabil</span>'
             : d>0 ? '<span class="pill good">schneller</span>' : '<span class="pill bad">langsamer</span>';
      } else flag='<span class="pill flat">erster</span>';
      prevByKey[key]=r.asymptote_speedup;
    } else if (r.cmd==="probe-set"){
      const fh = r.fact_total? r.fact_hits/r.fact_total : 0;
      metric = `${r.compress} · ${pct(fh)} Treffer · KL ${r.mean_kl.toExponential(1)}`;
      const key="probe:"+r.compress, prev=prevByKey[key];
      if (prev!==undefined){
        const d=prev-r.mean_kl; // KL down = better
        flag = Math.abs(r.mean_kl-prev)<1e-3 ? '<span class="pill flat">stabil</span>'
             : d>0 ? '<span class="pill good">besser</span>' : '<span class="pill bad">schlechter</span>';
      } else flag='<span class="pill flat">erster</span>';
      prevByKey[key]=r.mean_kl;
    } else if (r.cmd==="geom"){
      metric = `r=${fmt(r.pearson_mean_div_vs_kl,2)} · Layer ${r.best_layer}`;
      flag='<span class="pill flat">—</span>';
    }
    return `<tr><td class="mono">${tsHuman(r.ts_unix)}</td><td>${r.cmd}</td><td class="mono">${metric}</td><td>${flag}</td></tr>`;
  }).reverse();
  tbl.innerHTML = `<thead><tr><th>Zeit</th><th>Messung</th><th>Ergebnis</th><th>ggü. vorigem</th></tr></thead><tbody>${rows.join("")}</tbody>`;
})();

document.getElementById("foot").textContent =
  `${DATA.length} Messläufe · erzeugt aus analytics.jsonl · neu bauen mit: python3 tools/build_cockpit.py`;
</script>
"""

if __name__ == "__main__":
    main()
