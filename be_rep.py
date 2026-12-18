"""
Self-contained HTML report for RelativeRiskEngine.run() results joined to a portfolio master.

    from relative_risk_report import write_report
    write_report(results, portfolio_master, "relative_risk_report.html", periods_per_year=12)

The page has no external dependencies (data and JS are inlined). It shows:
  * headline counts of strategies outside their expected alpha / TE bands and with |z| over a threshold
  * a table grouped by any master field (vehicle, PM, benchmark, ...), with band checks for
    port_vs_bench and buyrange_vs_bench
  * per-strategy drill-down charts in a dock frozen at the bottom of the Monitor tab (the table scrolls
    above it): annualised relative return vs alpha band, TE vs TE band, z vs +/-threshold
  * a Deep dive tab for one strategy: every TE method on one chart per pair, plus a TE / z table at the
    as-of date (open it directly with #deep on the URL)

Band checks
-----------
alpha_low/alpha_high and te_low/te_high are taken as ANNUALISED figures (decimals by default;
pass band_units="percent" if the master stores 2.0 for 2%). Annualised relative return is the
h-period relative return x periods_per_year / h (simple scaling). TE is te_ann from the results.
The same bands are applied to port_vs_bench and buyrange_vs_bench; port_vs_buyrange is shown
without a band.
"""
from __future__ import annotations

import html
import json
import math
import warnings
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

DEFAULT_FIELDS: dict[str, str | None] = {
    "vehicle": "VehicleTypes",
    "strategy_name": "StrategyName",
    "marketing": "Marketing Name",
    "benchmark": "Benchmark Name",
    "mashup": None,          # column holding the marketing+benchmark mashup; None -> built as "Marketing | Benchmark"
    "pm": "PMName",
    "alpha_low": "alpha_low",
    "alpha_high": "alpha_high",
    "te_low": "te_low",
    "te_high": "te_high",
}
GROUP_LABELS = {
    "vehicle>strategy_name": "Vehicle type → strategy name",
    "vehicle": "Vehicle type",
    "pm": "PM",
    "benchmark": "Benchmark",
    "strategy_name": "Strategy name",
    "marketing": "Marketing name",
    "mashup": "Marketing × benchmark",
}
BAND_PAIRS = ("port_vs_bench", "buyrange_vs_bench")


def _clean(a) -> list:
    out = []
    for v in np.asarray(a, dtype=float):
        out.append(None if not math.isfinite(v) else round(float(v), 6))
    return out


def _resolve_master(master: pd.DataFrame, strategies: pd.Index, key_col: str | None) -> tuple[pd.DataFrame, set]:
    if key_col is not None:
        m = master.set_index(key_col)
    elif "strategy" in master.columns:
        m = master.set_index("strategy")
    else:
        m = master
    if not m.index.is_unique:
        raise ValueError("portfolio_master has duplicate strategy keys")
    missing = strategies.difference(m.index)
    if len(missing):
        unused = m.index.difference(strategies)
        warnings.warn(f"{len(missing)} of {len(strategies)} strategies in results have no portfolio_master row "
                      f"(shown as '(no master row)'). Examples: {list(missing[:5])}. "
                      f"Master keys not in results: {list(unused[:5])}. "
                      f"Index dtypes: results={strategies.dtype}, master={m.index.dtype}")
    return m.reindex(strategies), set(missing)


def build_payload(results: pd.DataFrame, portfolio_master: pd.DataFrame, *, periods_per_year: int = 12,
                  fields: Mapping[str, str | None] | None = None, key_col: str | None = None,
                  band_units: str = "decimal", z_threshold: float = 2.0) -> dict:
    f = {**DEFAULT_FIELDS, **(fields or {})}
    r = results.reset_index()
    dates = pd.Index(sorted(r["date"].unique()))
    strategies = pd.Index(sorted(r["strategy"].unique()))
    pairs = [p for p in ("port_vs_bench", "buyrange_vs_bench", "port_vs_buyrange") if p in set(r["pair"])]
    pairs += sorted(set(r["pair"]) - set(pairs))
    zr = r[r["method"].notna()]
    z_horizons = sorted(int(h) for h in zr["horizon"].unique())
    methods = list(dict.fromkeys(zr["method"]))

    # ---- relative return, annualised: one series per (strategy, pair, horizon)
    rel = (r.drop_duplicates(["date", "strategy", "pair", "horizon"])
            .pivot_table(index=["strategy", "pair", "horizon"], columns="date",
                         values="rel_return", dropna=False)
            .reindex(columns=dates))
    rel_out: dict = {}
    for (s, p, h), row in rel.iterrows():
        rel_out.setdefault(s, {}).setdefault(p, {})[str(int(h))] = _clean(row.to_numpy() * periods_per_year / h)

    # ---- TE (annualised) and z per (strategy, pair, horizon, method)
    risk_out: dict = {}
    for col in ("te_ann", "z"):
        wide = (zr.pivot_table(index=["strategy", "pair", "horizon", "method"], columns="date",
                               values=col, dropna=False).reindex(columns=dates))
        for (s, p, h, m), row in wide.iterrows():
            (risk_out.setdefault(s, {}).setdefault(p, {}).setdefault(str(int(h)), {})
             .setdefault(m, {}))[col] = _clean(row.to_numpy())

    # ---- master
    m, missing = _resolve_master(portfolio_master, strategies, key_col)
    scale = 0.01 if band_units == "percent" else 1.0

    def col(name):
        c = f.get(name)
        return m[c] if c and c in m.columns else pd.Series(np.nan, index=m.index)

    for name in ("vehicle", "strategy_name", "marketing", "benchmark", "pm",
                 "alpha_low", "alpha_high", "te_low", "te_high"):
        if not f.get(name) or f[name] not in m.columns:
            warnings.warn(f"portfolio_master is missing column for '{name}' ({f.get(name)!r})")

    mash = col("mashup") if f.get("mashup") else None
    strat_rows = []
    blank_marketing = 0
    for k in strategies:
        in_master = k not in missing
        def txt(name):
            v = col(name).get(k)
            if not in_master:
                return "(no master row)"
            return "(blank)" if pd.isna(v) or str(v).strip() == "" else str(v)
        def num(name):
            v = pd.to_numeric(col(name).get(k), errors="coerce")
            return None if pd.isna(v) else float(v) * scale
        marketing, bench = txt("marketing"), txt("benchmark")
        label = marketing
        if marketing.startswith("("):        # missing row or blank -> fall back to the strategy key
            label = str(k)
            blank_marketing += in_master
        mv = mash.get(k) if mash is not None else None
        strat_rows.append({
            "key": str(k), "in_master": in_master, "label": label,
            "vehicle": txt("vehicle"), "strategy_name": txt("strategy_name"),
            "marketing": marketing, "benchmark": bench, "pm": txt("pm"),
            "mashup": (str(mv) if mv is not None and not pd.isna(mv) else
                       f"{label} | {bench}" if in_master else "(no master row)"),
            "alpha_low": num("alpha_low"), "alpha_high": num("alpha_high"),
            "te_low": num("te_low"), "te_high": num("te_high"),
        })

    return {
        "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates],
        "pairs": pairs, "band_pairs": [p for p in BAND_PAIRS if p in pairs],
        "z_horizons": z_horizons, "methods": methods,
        "periods_per_year": periods_per_year, "z_threshold": z_threshold,
        "group_labels": GROUP_LABELS,
        "n_missing": len(missing), "missing_examples": [str(x) for x in sorted(missing, key=str)[:8]],
        "n_blank_marketing": blank_marketing,
        "strategies": strat_rows, "rel": {str(k): v for k, v in rel_out.items()},
        "risk": {str(k): v for k, v in risk_out.items()},
    }


def write_report(results: pd.DataFrame, portfolio_master: pd.DataFrame, path: str | Path = "relative_risk_report.html",
                 *, title: str = "Relative risk monitor", note: str | None = None, **payload_kw) -> Path:
    payload = build_payload(results, portfolio_master, **payload_kw)
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = (_TEMPLATE.replace("__TITLE__", html.escape(title))
                     .replace("__NOTE__", f'<div class="note">{html.escape(note)}</div>' if note else "")
                     .replace("__DATA__", data))
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    return path


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
.viz-root {
  color-scheme: light;
  --surface: #ffffff; --plane: #f9f9f9; --ink: #191919; --ink2: #666666; --grid: #e7e7e7; --line: #e2e2e2;
  --band: rgba(37,125,224,.09); --hover: #f1f5fb; --sel: #e6effa;
  --s1: #257de0; --s2: #f47230; --s3: #00b894;
  --good: #0aac23; --warn: #b77a00; --crit: #dc3c3d; --good-bg: #e8f7ea; --warn-bg: #fff4dc; --crit-bg: #fde9e9;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface: #191919; --plane: #0b0b0b; --ink: #efefef; --ink2: #9c9c9c; --grid: #303030; --line: #2c2c2c;
    --band: rgba(51,140,237,.16); --hover: #222a35; --sel: #1d2a3b;
    --s1: #338ced; --s2: #e76624; --s3: #00a888;
    --good: #0aac23; --warn: #fbb315; --crit: #eb6263; --good-bg: #14301a; --warn-bg: #3a2d0c; --crit-bg: #3d1b1b;
  }
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; color: var(--ink);
  background: var(--plane); height: 100vh; font-size: 13px; display: flex; flex-direction: column; overflow: hidden; }
header { padding: 18px 24px 10px; flex: none; }
/* app layout: header + tabs fixed; the table scrolls; the chart dock is frozen at the bottom */
main { flex: 1; min-height: 0; display: flex; flex-direction: column; width: 100%; }
.view { flex: 1; min-height: 0; display: flex; flex-direction: column; }
.view[hidden] { display: none; }
.tabs { display: flex; gap: 2px; padding: 0 24px; border-bottom: 1px solid var(--line); flex: none; }
.tab { font: inherit; background: none; border: 0; border-bottom: 2px solid transparent; color: var(--ink2);
  padding: 8px 14px; cursor: pointer; margin-bottom: -1px; }
.tab:hover { color: var(--ink); }
.tab[aria-selected="true"] { color: var(--ink); border-bottom-color: var(--ink); font-weight: 600; }
.tablewrap { flex: 1 1 auto; min-height: 140px; }
.tablewrap footer { padding: 0 12px 12px; }
.dock { flex: none; max-height: 52vh; overflow: auto; margin-top: 10px; margin-bottom: 14px; }
.dock.collapsed .charts, .dock.collapsed .legend, .dock.collapsed .sub { display: none; }
.dockbar { display: flex; gap: 10px; align-items: baseline; }
.dockbar h2 { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.btn { font: inherit; font-size: 12px; color: var(--ink); background: var(--surface); border: 1px solid var(--line);
  border-radius: 6px; padding: 3px 10px; cursor: pointer; white-space: nowrap; }
.btn:hover { background: var(--hover); }
.deep { overflow: auto; padding-bottom: 24px; }
.deep .charts { grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); }
.deep table { width: auto; min-width: 50%; }
.deep .panel { margin-top: 14px; }
h1 { font-size: 20px; margin: 0 0 2px; }
.sub { color: var(--ink2); }
.note { display: inline-block; margin-top: 6px; padding: 2px 8px; border-radius: 4px; background: var(--warn-bg);
  color: var(--ink); font-size: 12px; }
.view { padding: 0 24px; max-width: 1548px; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: end; padding: 12px 0; }
.controls label { display: flex; flex-direction: column; gap: 3px; color: var(--ink2); font-size: 12px; }
select, input[type=search] { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--line);
  border-radius: 6px; padding: 5px 8px; min-width: 120px; }
/* exception filters: one boxed group for TE, one for z, on their own row */
.filters { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; padding: 0 0 10px; }
.fgroup { display: flex; align-items: center; gap: 2px 14px; flex-wrap: wrap; background: var(--surface);
  border: 1px solid var(--line); border-radius: 8px; padding: 5px 12px; }
.fgroup .fl { font-size: 12px; font-weight: 600; color: var(--ink2); padding-right: 12px; border-right: 1px solid var(--line); }
.fgroup .chk { display: flex; padding-bottom: 0; font-size: 12px; }
.fgroup .chk.all { padding-left: 12px; border-left: 1px solid var(--line); }
.chk { flex-direction: row !important; align-items: center; gap: 6px !important; color: var(--ink) !important; padding-bottom: 6px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 4px 0 14px; }
.tile { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 6px 12px;
  display: flex; align-items: baseline; gap: 10px; }
.tile .v { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile .l { color: var(--ink2); font-size: 12px; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; overflow: auto; }
table { border-collapse: separate; border-spacing: 0; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 7px; text-align: right; white-space: nowrap; border-bottom: 1px solid var(--line); }
th { position: sticky; top: 0; background: var(--surface); color: var(--ink2); font-weight: 600; font-size: 12px; z-index: 1; }
th.c { text-align: center; }
th.grp { text-align: center; border-bottom: 2px solid var(--line); }
th.sortable { cursor: pointer; } th.sortable:hover { color: var(--ink); }
td.t, th.t { text-align: left; }
/* long benchmark names wrap to at most two smaller lines (full name on hover), so the row height
   stays that of the two-line strategy cell and the table needs no horizontal scrolling */
td.bench { white-space: normal; width: 210px; min-width: 210px; max-width: 210px; font-size: 12px; line-height: 1.25; }
td.bench > div { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; line-clamp: 2; overflow: hidden; }
thead tr:nth-child(2) th { top: var(--h1top, 0px); }
td.sep, th.sep { border-left: 1px solid var(--line); }
tr.row { cursor: pointer; } tr.row:hover { background: var(--hover); } tr.row.sel { background: var(--sel); }
tr.ghead td { background: var(--plane); font-weight: 600; text-align: left; }
tr.ghead.l2 td { background: var(--surface); font-weight: 600; padding-left: 20px; color: var(--ink); }
#warn .note { display: block; width: fit-content; background: var(--crit-bg); }
.muted { color: var(--ink2); }
.small { font-size: 11px; color: var(--ink2); }
.st { display: inline-flex; gap: 4px; align-items: center; padding: 1px 6px; border-radius: 4px; }
.st.ok { color: var(--ink); }
.st.ok .i { color: var(--good); }
.st.warn { background: var(--warn-bg); } .st.warn .i { color: var(--warn); }
.st.crit { background: var(--crit-bg); } .st.crit .i { color: var(--crit); }
.pill { display: inline-block; padding: 0 6px; border-radius: 8px; font-size: 11px; margin-left: 6px; font-weight: 500; }
.pill.crit { background: var(--crit-bg); } .pill.warn { background: var(--warn-bg); }
.detail { padding: 12px 16px; }
.detail h2 { font-size: 16px; margin: 0; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 8px 0 4px; color: var(--ink2); font-size: 12px; }
.legend .sw { display: inline-block; width: 16px; height: 0; border-top: 2px solid; vertical-align: middle; margin-right: 5px; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 14px; margin-top: 8px; }
.chart h3 { font-size: 13px; margin: 0 0 2px; } .chart .cs { font-size: 11px; color: var(--ink2); margin-bottom: 4px; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
svg text { fill: var(--ink2); font-size: 10.5px; }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--surface); padding: 7px 9px; border-radius: 6px;
  font-size: 12px; display: none; z-index: 10; font-variant-numeric: tabular-nums; }
#tip .d { opacity: .7; margin-bottom: 3px; } #tip .sw { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 5px; }
footer { color: var(--ink2); font-size: 12px; margin-top: 14px; line-height: 1.5; }
.empty { padding: 26px; text-align: center; color: var(--ink2); }
</style>
</head>
<body>
<div class="viz-root">
<header>
  <h1>__TITLE__</h1>
  <div class="sub" id="sub"></div>
  __NOTE__
  <div id="warn"></div>
</header>
<nav class="tabs" role="tablist">
  <button class="tab" role="tab" data-tab="monitor" aria-selected="true">Monitor</button>
  <button class="tab" role="tab" data-tab="deep" aria-selected="false">Deep dive</button>
</nav>
<main>
 <section class="view" id="view-monitor">
  <div class="controls">
    <label>As of <select id="asof"></select></label>
    <label>Horizon <select id="hz"></select></label>
    <label>TE method <select id="method"></select></label>
    <label>Group by <select id="grp"></select></label>
    <label>Search <input id="q" type="search" placeholder="Name, PM, benchmark…"></label>
  </div>
  <div class="filters" id="filters"></div>
  <div class="tiles" id="tiles"></div>
  <div class="panel tablewrap"><table id="tbl"></table><footer id="foot"></footer></div>
  <div class="panel detail dock" id="detail"><div class="empty">Select a strategy row to see its history.</div></div>
 </section>
 <section class="view deep" id="view-deep" hidden>
  <div class="controls">
    <label>Strategy <select id="dsel"></select></label>
    <label>As of <select id="asof2"></select></label>
    <label>Horizon <select id="hz2"></select></label>
  </div>
  <div id="deep"></div>
 </section>
</main>
<div id="tip"></div>
</div>
<script>
const D = __DATA__;
const PAIR_LABEL = {port_vs_bench: "Portfolio − Benchmark", buyrange_vs_bench: "Buy Range − Benchmark",
                    port_vs_buyrange: "Portfolio − Buy Range"};
const PAIR_SHORT = {port_vs_bench: "P − B", buyrange_vs_bench: "BR − B", port_vs_buyrange: "P − BR"};
const PAIR_VAR = {port_vs_bench: "--s1", buyrange_vs_bench: "--s2", port_vs_buyrange: "--s3"};
const css = v => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
const $ = id => document.getElementById(id);
const S = {asof: D.dates.length - 1, hz: D.z_horizons[D.z_horizons.length - 1], method: D.methods[0],
           grp: "vehicle>strategy_name", q: "", filt: new Set(), sort: null, dir: 1, sel: null,
           tab: "monitor", dock: true};
// Deep dive: colour = TE method (same in all three pair charts). The palette validates 3 slots;
// a 4th+ method reuses a hue with a dash pattern, so identity never rests on colour alone.
const METHOD_VAR = ["--s1", "--s2", "--s3"], METHOD_DASH = ["", "6 3", "2 3"];
const methodStyle = i => ({color: css(METHOD_VAR[i % 3]), dash: METHOD_DASH[Math.floor(i / 3) % 3]});

/* ---------- formatting ---------- */
const pct = (v, d = 2) => v == null ? "–" : (v * 100).toFixed(d) + "%";
const num = (v, d = 2) => v == null ? "–" : v.toFixed(d);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

/* ---------- data access ---------- */
const relA = (k, p, h) => (((D.rel[k] || {})[p] || {})[h]) || [];
const riskA = (k, p, h, m) => ((((D.risk[k] || {})[p] || {})[h] || {})[m]) || {te_ann: [], z: []};
function cell(k, p) {
  const i = S.asof, r = riskA(k, p, S.hz, S.method);
  return {alpha: relA(k, p, S.hz)[i] ?? null, te: r.te_ann[i] ?? null, z: r.z[i] ?? null};
}
// TE: above band = critical, below band = warning. |z| over threshold = warning. Alpha is shown, never flagged.
function band(v, lo, hi) {
  if (v == null || lo == null || hi == null) return {cls: "", txt: "", sev: 0};
  if (v < lo) return {cls: "warn", txt: "below", sev: 1};
  if (v > hi) return {cls: "crit", txt: "above", sev: 2};
  return {cls: "ok", txt: "in band", sev: 0};
}
function evaluate(s) {
  const out = {sev: 0, flags: {te: 0, br: 0, z: 0}, c: {}};
  for (const p of D.pairs) {
    const c = cell(s.key, p);
    c.za = c.z != null && Math.abs(c.z) > D.z_threshold;
    if (D.band_pairs.includes(p)) {
      c.tb = band(c.te, s.te_low, s.te_high);
      if (c.tb.sev > 0) { if (p === "port_vs_bench") out.flags.te = 1; else out.flags.br = 1; }
      out.sev = Math.max(out.sev, c.tb.sev);
    }
    if (c.za) { out.flags.z = 1; out.sev = Math.max(out.sev, 1); }
    out.c[p] = c;
  }
  return out;
}

/* ---------- controls ---------- */
function opts(sel, items, cur) {
  sel.innerHTML = items.map(([v, t]) => `<option value="${esc(v)}"${String(v) === String(cur) ? " selected" : ""}>${esc(t)}</option>`).join("");
}
function initControls() {
  opts($("asof"), D.dates.map((d, i) => [i, d]).reverse(), S.asof);
  opts($("hz"), D.z_horizons.map(h => [h, `${h} period${h > 1 ? "s" : ""}`]), S.hz);
  opts($("method"), D.methods.map(m => [m, m]), S.method);
  opts($("grp"), [["none", "No grouping"], ...Object.entries(D.group_labels)], S.grp);
  opts($("asof2"), D.dates.map((d, i) => [i, d]).reverse(), S.asof);
  opts($("hz2"), D.z_horizons.map(h => [h, `${h} period${h > 1 ? "s" : ""}`]), S.hz);
  // strategy picker grouped by vehicle, same ordering rule as the table groups
  const byVeh = groupBy(D.strategies.map(s => ({s})), "vehicle");
  $("dsel").innerHTML = byVeh.map(([v, rs]) => `<optgroup label="${esc(v)}">` + rs
      .sort((a, b) => a.s.label.localeCompare(b.s.label))
      .map(({s}) => `<option value="${esc(s.key)}">${esc(s.label)} (${esc(s.key)})</option>`).join("") + `</optgroup>`).join("");
  for (const id of ["asof", "asof2"]) $(id).onchange = e => { S.asof = +e.target.value; render(); };
  for (const id of ["hz", "hz2"]) $(id).onchange = e => { S.hz = +e.target.value; render(); };
  $("dsel").onchange = e => { S.sel = e.target.value; render(); };
  document.querySelectorAll(".tab").forEach(b => b.onclick = () => setTab(b.dataset.tab));
  $("method").onchange = e => { S.method = e.target.value; render(); };
  $("grp").onchange = e => { S.grp = e.target.value; render(); };
  $("q").oninput = e => { S.q = e.target.value.toLowerCase(); render(); };
  // filter boxes: "te:<pair>" / "z:<pair>" / "te:all" / "z:all"; a row is kept if it passes ANY ticked box
  const box = (k, txt, tip, cls = "") => `<label class="chk ${cls}" title="${esc(tip)}"><input type="checkbox" data-f="${k}"> ${esc(txt)}</label>`;
  const grp = (name, label, aria, pairs, tip) => `<div class="fgroup" role="group" aria-label="${esc(aria)}"><span class="fl">${esc(label)}</span>`
    + pairs.map(p => box(`${name}:${p}`, PAIR_SHORT[p] || p, tip(PAIR_LABEL[p] || p))).join("")
    + box(`${name}:all`, "All", tip("any pair"), "all") + `</div>`;
  $("filters").innerHTML =
      grp("te", "TE outside band", "Filter: TE outside band", D.band_pairs, w => `TE outside its band: ${w}`)
    + grp("z", `|z| > ${D.z_threshold}`, `Filter: |z| over ${D.z_threshold}`, D.pairs, w => `|z| over ${D.z_threshold}: ${w}`);
  document.querySelectorAll("#filters input").forEach(i => i.onchange = () => {
    i.checked ? S.filt.add(i.dataset.f) : S.filt.delete(i.dataset.f); render(); });
  const w = [];
  if (D.n_missing) w.push(`${D.n_missing} of ${D.strategies.length} strategies ${D.n_missing === 1 ? "has" : "have"} no portfolio_master row `
    + `(shown as “(no master row)” and labelled by strategy key), e.g. ${D.missing_examples.map(esc).join(", ")}. `
    + `Check the join key: type, spaces and case must match exactly.`);
  if (D.n_blank_marketing) w.push(`${D.n_blank_marketing} ${D.n_blank_marketing === 1 ? "strategy has" : "strategies have"} a blank marketing name (labelled by strategy key).`);
  $("warn").innerHTML = w.map(t => `<div class="note">⚠ ${t}</div>`).join("");
}

/* ---------- tiles + table ---------- */
function statusCell(v, b, fmt) {
  if (!b || !b.cls) return `<td>${fmt(v)}</td>`;
  const icon = b.cls === "ok" ? "✓" : b.txt === "below" ? "▼" : "▲";
  return `<td><span class="st ${b.cls}" title="${b.txt}"><span class="i">${icon}</span>${fmt(v)}</span></td>`;
}
function zCell(c) {
  if (c.z == null) return "<td>–</td>";
  return c.za ? `<td><span class="st warn" title="|z| above ${D.z_threshold}"><span class="i">!</span>${num(c.z)}</span></td>`
              : `<td>${num(c.z)}</td>`;
}
function pills(rs) {
  const crit = rs.filter(r => r.e.sev === 2).length, warn = rs.filter(r => r.e.sev === 1).length;
  return (crit ? `<span class="pill crit">${crit} critical</span>` : "") + (warn ? `<span class="pill warn">${warn} warning</span>` : "");
}
function groupBy(rows, field) {
  const g = new Map();
  for (const r of rows) { const k = r.s[field]; if (!g.has(k)) g.set(k, []); g.get(k).push(r); }
  // real values first (alphabetical), then "(blank)" / "(no master row)"
  return [...g.entries()].sort(([a], [b]) => (String(a).startsWith("(") - String(b).startsWith("(")) || String(a).localeCompare(String(b)));
}
const rng = (lo, hi) => lo == null && hi == null ? "–" : `${pct(lo, 1)} to ${pct(hi, 1)}`;
const COLS = [];  // [key, getter] for sorting
function render() {
  const ppy = D.periods_per_year;
  $("sub").textContent = `As of ${D.dates[S.asof]} · ${S.hz}-period horizon · TE method ${S.method} · `
    + `${D.strategies.length} strategies · |z| threshold ${D.z_threshold}`;
  let rows = D.strategies.map(s => ({s, e: evaluate(s)}));
  const total = rows.length;
  const t = {te: 0, br: 0, z: 0, any: 0};
  rows.forEach(r => { t.te += r.e.flags.te; t.br += r.e.flags.br; t.z += r.e.flags.z; t.any += r.e.sev > 0; });
  $("tiles").innerHTML = [
    [t.any, `of ${total} strategies with a TE or z exception`],
    [t.te, "P − B TE outside band"],
    [t.br, "BR − B TE outside band"],
    [t.z, `|z| > ${D.z_threshold} on any pair`],
  ].map(([v, l]) => `<div class="tile"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

  if (S.q) rows = rows.filter(({s}) => [s.key, s.label, s.strategy_name, s.pm, s.benchmark, s.vehicle, s.mashup]
                                        .join(" ").toLowerCase().includes(S.q));
  // exception filters: a row is kept if it passes ANY ticked box
  // exception filters: TE out of band / |z| over threshold, per pair or on any pair; ticked boxes combine with OR
  const hit = (r, kind, p) => { const c = r.e.c[p]; return !!c && (kind === "te" ? !!(c.tb && c.tb.sev > 0) : c.za); };
  const pass = (r, f) => { const [kind, p] = f.split(":");
    return p === "all" ? (kind === "te" ? D.band_pairs : D.pairs).some(q => hit(r, kind, q)) : hit(r, kind, p); };
  if (S.filt.size) rows = rows.filter(r => [...S.filt].some(f => pass(r, f)));

  COLS.length = 0;
  COLS.push(["name", r => r.s.label], ["bench", r => r.s.benchmark]);
  let h1 = `<tr><th class="t" colspan="2"></th><th class="grp sep" colspan="2">bands (ann.)</th>`;
  let h2 = `<tr><th class="t sortable" data-k="name">Strategy</th>`
         + `<th class="t sortable" data-k="bench">Benchmark</th><th class="sep c">alpha</th><th class="c">TE</th>`;
  for (const p of D.pairs) {
    h1 += `<th class="grp sep" colspan="3">${PAIR_LABEL[p] || p}</th>`;
    const a = p === "port_vs_buyrange" ? "rel (ann.)" : "alpha (ann.)";
    h2 += `<th class="sep sortable" data-k="${p}_a">${a}</th><th class="sortable" data-k="${p}_t">TE (ann.)</th><th class="sortable" data-k="${p}_z">z</th>`;
    COLS.push([`${p}_a`, r => r.e.c[p].alpha], [`${p}_t`, r => r.e.c[p].te], [`${p}_z`, r => r.e.c[p].z]);
  }
  h1 += "</tr>"; h2 += "</tr>";

  if (S.sort) {
    const g = (COLS.find(c => c[0] === S.sort) || [])[1];
    if (g) rows.sort((a, b) => { const x = g(a), y = g(b);
      if (x == null) return 1; if (y == null) return -1;
      return (x < y ? -1 : x > y ? 1 : 0) * S.dir; });
  }
  const ncol = 4 + 3 * D.pairs.length;
  const rowHtml = ({s, e}) => {
    let h = `<tr class="row${S.sel === s.key ? " sel" : ""}" data-key="${esc(s.key)}">`
      + `<td class="t">${esc(s.label)}<div class="small">${esc(s.key)}${s.in_master ? " · " + esc(s.vehicle) + " · PM " + esc(s.pm) : " · no master row"}</div></td>`
      + `<td class="t bench" title="${esc(s.benchmark)}"><div>${esc(s.benchmark)}</div></td>`
      + `<td class="sep muted">${rng(s.alpha_low, s.alpha_high)}</td><td class="muted">${rng(s.te_low, s.te_high)}</td>`;
    for (const p of D.pairs) {
      const c = e.c[p];
      h += `<td class="sep">${pct(c.alpha)}</td>` + statusCell(c.te, c.tb, pct) + zCell(c);
    }
    return h + "</tr>";
  };
  const head = (lvl, name, rs) => `<tr class="ghead l${lvl}"><td colspan="${ncol}">${esc(name)} <span class="muted">· ${rs.length}</span>${pills(rs)}</td></tr>`;
  let body = "";
  if (S.grp === "none") body = rows.map(rowHtml).join("");
  else {
    const levels = S.grp.split(">");
    for (const [g1, r1] of groupBy(rows, levels[0])) {
      body += head(1, g1, r1);
      if (levels.length === 1) { body += r1.map(rowHtml).join(""); continue; }
      for (const [g2, r2] of groupBy(r1, levels[1])) body += head(2, g2, r2) + r2.map(rowHtml).join("");
    }
  }
  if (!rows.length) body = `<tr><td colspan="${ncol}" class="empty">No strategies match.</td></tr>`;
  $("tbl").innerHTML = `<thead>${h1}${h2}</thead><tbody>${body}</tbody>`;
  fixHead();
  document.querySelectorAll("th.sortable").forEach(th => th.onclick = () => {
    const k = th.dataset.k; S.dir = S.sort === k ? -S.dir : (k.endsWith("_a") ? -1 : 1); S.sort = k; render(); });
  document.querySelectorAll("tr.row").forEach(tr => tr.onclick = () => { S.sel = tr.dataset.key; render(); });
  for (const id of ["asof", "asof2"]) $(id).value = S.asof;
  for (const id of ["hz", "hz2"]) $(id).value = S.hz;
  if (S.sel != null) $("dsel").value = S.sel;
  renderDetail();
  renderDeep();
  $("foot").innerHTML = `alpha (ann.) = h-period relative return × ${ppy}/h. TE (ann.) = estimator TE × √(${ppy}/h). `
    + `z = h-period relative return ÷ TE at horizon h (lagged by h in the engine by default). `
    + `TE bands are checked on P − B and BR − B: above band = critical, below band = warning. |z| over ${D.z_threshold} = warning. `
    + `alpha is shown against its band in the charts but not flagged.`;
}

/* ---------- charts ---------- */
const NS = "http://www.w3.org/2000/svg";
const el = (n, a = {}) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); return e; };
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || Math.abs(hi) || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(12)); return out;
}
function lineChart(host, {series, bandLo, bandHi, refs = [], fmt, title, subtitle, H = 210}) {
  const W = 420, m = {l: 48, r: 10, t: 8, b: 22}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const t = D.dates.map(d => Date.parse(d));
  const vals = series.flatMap(s => s.values).filter(v => v != null);
  if (bandLo != null) vals.push(bandLo, bandHi);
  refs.forEach(r => vals.push(r));
  const wrap = document.createElement("div"); wrap.className = "chart";
  wrap.innerHTML = `<h3>${title}</h3><div class="cs">${subtitle}</div>`;
  host.appendChild(wrap);
  if (!vals.length) { wrap.insertAdjacentHTML("beforeend", `<div class="empty">No data</div>`); return; }
  let lo = Math.min(...vals), hi = Math.max(...vals); const pad = (hi - lo || 1) * 0.08; lo -= pad; hi += pad;
  const x = v => m.l + (v - t[0]) / (t[t.length - 1] - t[0] || 1) * iw, y = v => m.t + (1 - (v - lo) / (hi - lo)) * ih;
  const svg = el("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title});
  const grid = css("--grid");
  for (const v of niceTicks(lo, hi)) {
    svg.appendChild(el("line", {x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: grid, "stroke-width": 1}));
    const tx = el("text", {x: m.l - 6, y: y(v) + 3.5, "text-anchor": "end"}); tx.textContent = fmt(v, 1); svg.appendChild(tx);
  }
  const y0 = new Date(t[0]).getFullYear(), y1 = new Date(t[t.length - 1]).getFullYear(), ystep = Math.max(1, Math.ceil((y1 - y0 + 1) / 6));
  for (let yr = y0 + 1; yr <= y1; yr += ystep) {
    const tx = el("text", {x: x(Date.UTC(yr, 0, 1)), y: H - 6, "text-anchor": "middle"}); tx.textContent = yr; svg.appendChild(tx);
  }
  if (bandLo != null && bandHi != null)
    svg.appendChild(el("rect", {x: m.l, width: iw, y: y(bandHi), height: Math.max(0, y(bandLo) - y(bandHi)), fill: css("--band")}));
  for (const r of refs) svg.appendChild(el("line", {x1: m.l, x2: W - m.r, y1: y(r), y2: y(r), stroke: css("--ink2"), "stroke-width": 1, "stroke-dasharray": "3 3"}));
  if (lo < 0 && hi > 0) svg.appendChild(el("line", {x1: m.l, x2: W - m.r, y1: y(0), y2: y(0), stroke: css("--ink2"), "stroke-width": 1}));
  svg.appendChild(el("line", {x1: x(t[S.asof]), x2: x(t[S.asof]), y1: m.t, y2: m.t + ih, stroke: css("--ink2"), "stroke-width": 1, opacity: .5}));
  for (const s of series) {
    let d = "", pen = false;
    s.values.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? "L" : "M") + x(t[i]).toFixed(1) + "," + y(v).toFixed(1); pen = true; });
    svg.appendChild(el("path", {d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-dasharray": s.dash || ""}));
  }
  // hover layer
  const cross = el("line", {y1: m.t, y2: m.t + ih, stroke: css("--ink2"), "stroke-width": 1, visibility: "hidden"}); svg.appendChild(cross);
  const dots = series.map(s => { const c = el("circle", {r: 4, fill: s.color, stroke: css("--surface"), "stroke-width": 2, visibility: "hidden"}); svg.appendChild(c); return c; });
  const hit = el("rect", {x: m.l, y: 0, width: iw, height: H, fill: "transparent"}); svg.appendChild(hit);
  const tip = $("tip");
  hit.addEventListener("mousemove", ev => {
    const b = svg.getBoundingClientRect(), px = (ev.clientX - b.left) * W / b.width;
    const tv = t[0] + (px - m.l) / iw * (t[t.length - 1] - t[0]);
    let i = 0, best = Infinity; t.forEach((v, j) => { const dd = Math.abs(v - tv); if (dd < best) { best = dd; i = j; } });
    cross.setAttribute("x1", x(t[i])); cross.setAttribute("x2", x(t[i])); cross.setAttribute("visibility", "visible");
    let rows = `<div class="d">${D.dates[i]}</div>`;
    series.forEach((s, k) => { const v = s.values[i];
      if (v == null) { dots[k].setAttribute("visibility", "hidden"); }
      else { dots[k].setAttribute("cx", x(t[i])); dots[k].setAttribute("cy", y(v)); dots[k].setAttribute("visibility", "visible"); }
      rows += `<div><span class="sw" style="background:${s.color}"></span>${s.name}: ${fmt(v)}</div>`; });
    if (bandLo != null) rows += `<div class="d">Band ${fmt(bandLo, 1)} to ${fmt(bandHi, 1)}</div>`;
    tip.innerHTML = rows; tip.style.display = "block";
    const tx = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const below = ev.clientY + 14, ty = below + tip.offsetHeight > window.innerHeight - 8 ? ev.clientY - tip.offsetHeight - 10 : below;
    tip.style.left = tx + "px"; tip.style.top = Math.max(8, ty) + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); });
  wrap.appendChild(svg);
}
function renderDetail() {
  const host = $("detail"), s = D.strategies.find(x => x.key === S.sel);
  if (!s) { host.innerHTML = `<div class="empty">Select a strategy row to see its history.</div>`; return; }
  host.classList.toggle("collapsed", !S.dock);
  host.innerHTML = `<div class="dockbar"><h2>${esc(s.label)} <span class="muted" style="font-weight:400">· ${esc(s.key)}</span></h2>`
    + `<button class="btn" id="todeep">Deep dive →</button>`
    + `<button class="btn" id="dockt" aria-expanded="${S.dock}">${S.dock ? "Hide charts ▾" : "Show charts ▴"}</button></div>`
    + `<div class="sub">${esc(s.strategy_name)} · ${esc(s.vehicle)} · PM ${esc(s.pm)} · ${esc(s.benchmark)} · `
    + `${S.hz}-period horizon · ${esc(S.method)}</div>`
    + `<div class="legend">` + D.pairs.map(p => `<span><span class="sw" style="border-color:${css(PAIR_VAR[p] || "--s3")};${p === "port_vs_buyrange" ? "border-top-style:dashed" : ""}"></span>${PAIR_LABEL[p] || p}</span>`).join("")
    + `<span><span class="sw" style="border-top:8px solid ${css("--band")};height:8px"></span>Expected band (P − B and BR − B)</span></div>`;
  $("todeep").onclick = () => setTab("deep");
  $("dockt").onclick = () => { S.dock = !S.dock; renderDetail(); };
  if (!S.dock) return;
  const charts = document.createElement("div"); charts.className = "charts"; host.appendChild(charts);
  const mk = get => D.pairs.map(p => ({name: PAIR_SHORT[p] || p, color: css(PAIR_VAR[p] || "--s3"), dash: p === "port_vs_buyrange" ? "5 3" : "", values: get(p)}));
  const H = 170;  // shorter than the deep-dive charts so the frozen dock leaves room for the table
  lineChart(charts, {title: "Annualised relative return", subtitle: `Trailing ${S.hz} periods, scaled to a year`,
    series: mk(p => relA(s.key, p, S.hz)), bandLo: s.alpha_low, bandHi: s.alpha_high, fmt: pct, H});
  lineChart(charts, {title: "Tracking error (annualised)", subtitle: S.method,
    series: mk(p => riskA(s.key, p, S.hz, S.method).te_ann), bandLo: s.te_low, bandHi: s.te_high, fmt: pct, H});
  lineChart(charts, {title: "z-score", subtitle: `Dashed lines at ±${D.z_threshold}`,
    series: mk(p => riskA(s.key, p, S.hz, S.method).z), refs: [D.z_threshold, -D.z_threshold], fmt: (v, d = 2) => num(v, d), H});
}

// second header row sticks just below the first; measured, since row 1 can wrap (0 while the tab is hidden)
function fixHead() { const h = $("tbl").tHead; if (h && h.rows[0].offsetHeight) $("tbl").style.setProperty("--h1top", h.rows[0].offsetHeight + "px"); }
addEventListener("resize", fixHead);

/* ---------- deep dive: every TE method on one chart per pair ---------- */
function setTab(t) {
  S.tab = t;
  document.querySelectorAll(".tab").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === t)));
  $("view-monitor").hidden = t !== "monitor"; $("view-deep").hidden = t !== "deep";
  $("tip").style.display = "none";
  if (t === "monitor") fixHead();
}
function renderDeep() {
  const host = $("deep"), s = D.strategies.find(x => x.key === S.sel);
  host.innerHTML = "";
  if (!s) { host.innerHTML = `<div class="empty">No strategy selected.</div>`; return; }
  host.innerHTML = `<div class="panel detail"><h2>${esc(s.label)} <span class="muted" style="font-weight:400">· ${esc(s.key)}</span></h2>`
    + `<div class="sub">${esc(s.strategy_name)} · ${esc(s.vehicle)} · PM ${esc(s.pm)} · ${esc(s.benchmark)} · `
    + `${S.hz}-period horizon · TE band ${rng(s.te_low, s.te_high)} (P − B and BR − B)</div>`
    + `<div class="legend">` + D.methods.map((m, i) => { const st = methodStyle(i);
        return `<span><span class="sw" style="border-color:${st.color};${st.dash ? "border-top-style:dashed" : ""}"></span>${esc(m)}</span>`; }).join("")
    + `<span><span class="sw" style="border-top:8px solid ${css("--band")};height:8px"></span>Expected TE band</span></div>`
    + `<div class="charts" id="dcharts"></div></div>`;
  const charts = $("dcharts");
  for (const p of D.pairs) {
    const banded = D.band_pairs.includes(p);
    lineChart(charts, {title: `${PAIR_LABEL[p] || p}: TE (annualised)`,
      subtitle: `All TE methods · ${S.hz}-period horizon` + (banded ? "" : " · no band for this pair"),
      series: D.methods.map((m, i) => ({name: m, ...methodStyle(i), values: riskA(s.key, p, S.hz, m).te_ann})),
      bandLo: banded ? s.te_low : null, bandHi: banded ? s.te_high : null, fmt: pct, H: 240});
  }
  // the same numbers as a table at the as-of date
  let t = `<thead><tr><th class="t">TE method</th>` + D.pairs.map(p => `<th class="grp sep" colspan="2">${PAIR_LABEL[p] || p}</th>`).join("")
    + `</tr><tr><th class="t"></th>` + D.pairs.map(() => `<th class="sep">TE (ann.)</th><th>z</th>`).join("") + `</tr></thead><tbody>`;
  for (const m of D.methods) {
    t += `<tr><td class="t">${esc(m)}</td>`;
    for (const p of D.pairs) {
      const r = riskA(s.key, p, S.hz, m), te = r.te_ann[S.asof] ?? null, z = r.z[S.asof] ?? null;
      const b = D.band_pairs.includes(p) ? band(te, s.te_low, s.te_high) : null;
      t += statusCell(te, b, pct).replace("<td>", `<td class="sep">`) + zCell({z, za: z != null && Math.abs(z) > D.z_threshold});
    }
    t += "</tr>";
  }
  host.insertAdjacentHTML("beforeend", `<div class="panel"><table>${t}</tbody></table></div>`
    + `<div class="small" style="margin-top:6px">Values as of ${D.dates[S.asof]}. Flags use the same rules as the monitor.</div>`);
}
initControls();
if (D.strategies.length) S.sel = D.strategies[0].key;
render();
if (location.hash === "#deep") setTab("deep");   // link straight to the deep-dive tab
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- demo
if __name__ == "__main__":
    from relative_risk import RelativeRiskEngine, Spec, RollingStd, EWMA, NeweyWest

    rng = np.random.default_rng(7)
    n = 120
    dates = pd.period_range("2015-01", periods=n, freq="M").to_timestamp("M")
    bench_ids = {"MSCI World": 0.042, "Russell 2000": 0.055, "S&P 500": 0.04, "MSCI EM": 0.05}
    bench = pd.DataFrame({b: rng.normal(0.006, v, n) for b, v in bench_ids.items()}, dates)
    specs = [  # key, vehicle, strategy, marketing, benchmark, pm, br_te, port_te, alpha
        ("GLB_CORE_MF", "Mutual Fund", "Global Core Equity", "Global Core Equity Portfolio", "MSCI World", "A. Rivera", .008, .006, .0006),
        ("GLB_CORE_ETF", "ETF", "Global Core Equity", "Global Core Equity ETF", "MSCI World", "A. Rivera", .008, .006, .0004),
        ("GLB_VAL_SMA", "SMA", "Global Value", "Global Value SMA", "MSCI World", "B. Chen", .012, .007, .0008),
        ("US_SC_MF", "Mutual Fund", "US Small Cap", "US Small Cap Portfolio", "Russell 2000", "C. Okafor", .010, .009, .0010),
        ("US_SC_ETF", "ETF", "US Small Cap", "US Small Cap ETF", "Russell 2000", "C. Okafor", .010, .015, -.0012),
        ("US_SCV_MF", "Mutual Fund", "US Small Cap Value", "US Small Cap Value Portfolio", "Russell 2000", "B. Chen", .016, .010, .0011),
        ("US_LC_MF", "Mutual Fund", "US Large Company", "US Large Company Portfolio", "S&P 500", "D. Patel", .003, .002, .0001),
        ("US_CORE_ETF", "ETF", "US Core Equity", "US Core Equity ETF", "S&P 500", "D. Patel", .007, .005, .0003),
        ("US_CORE_CIT", "CIT", "US Core Equity", "US Core Equity CIT", "S&P 500", "D. Patel", .007, .005, .0004),
        ("EM_CORE_MF", "Mutual Fund", "Emerging Markets Core", "Emerging Markets Core Portfolio", "MSCI EM", "E. Novak", .011, .008, .0005),
        ("EM_VAL_SMA", "SMA", "Emerging Markets Value", "Emerging Markets Value SMA", "MSCI EM", "E. Novak", .020, .009, .0002),
        ("EM_CORE_ETF", "ETF", "Emerging Markets Core", "Emerging Markets Core ETF", "MSCI EM", "E. Novak", .011, .003, .0005),
    ]
    BENCH_NAME = {"MSCI EM": "MSCI Emerging Markets Investable Market Index (Net Return USD)",  # 62 chars
                  "Russell 2000": "Russell 2000 Index (Total Return, USD)"}
    port, br, rows = {}, {}, []
    for k, veh, sn, mk, b, pm, br_te, p_te, a in specs:
        br[f"BR_{k}"] = bench[b] + rng.normal(a * 0.8, br_te, n)
        port[f"P_{k}"] = br[f"BR_{k}"] + rng.normal(a * 0.3, p_te, n)
        te_mid = (br_te ** 2 + p_te ** 2) ** 0.5 * 12 ** 0.5
        rows.append({"strategy": k, "VehicleTypes": veh, "StrategyName": sn, "Marketing Name": mk,
                     "Benchmark Name": BENCH_NAME.get(b, b), "PMName": pm,
                     "alpha_low": -0.005, "alpha_high": round(0.03 if sn.endswith("Value") else 0.02, 3),
                     "te_low": round(te_mid * 0.6, 3), "te_high": round(te_mid * 1.25, 3)})
    port, br = pd.DataFrame(port, dates), pd.DataFrame(br, dates)
    master = pd.DataFrame(rows)
    mapping = pd.DataFrame({"portfolio": [f"P_{k}" for k, *_ in specs], "benchmark": [s[4] for s in specs],
                            "buyrange": [f"BR_{k}" for k, *_ in specs]}, index=pd.Index([s[0] for s in specs], name="strategy"))
    spec = Spec(return_horizons=(1, 12, 36), z_horizons=(12, 36),
                te_methods=[RollingStd(36), EWMA(12), NeweyWest(60)], periods_per_year=12)
    results = RelativeRiskEngine(mapping, {"portfolio": port, "benchmark": bench, "buyrange": br}, spec).run()
    out = write_report(results, master, "relative_risk_report.html", periods_per_year=12,
                       note="Synthetic demo data — not real portfolios")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")