"""
Generate comprehensive interactive dashboard HTML.
Reads all reports and data files, embeds as JSON, renders with Chart.js + Tailwind.
Sections: Country Stats, Player Stats, Simulations, Future Rankings, Injury Projections.
"""
import json, csv, os, sys
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(r"C:\Users\Hp\OneDrive\Desktop\wc predcitor\fifa-world-cup-predictor-ai\fifa-world-cup-predictor-ai")
DATA = BASE / "data" / "worldcup"
REPORTS = BASE / "reports"
OUT = BASE / "dashboard.html"

# ── Load all data ──

# 1. Rankings
rankings = {}
for f in ["rankings_2026.json", "rankings_2030.json"]:
    p = REPORTS / f
    if p.exists():
        with open(p) as fh:
            rankings[f.replace(".json","")] = json.load(fh)

# 2. FFI
ffi_data = {}
for f in ["ffi_2026.json", "ffi_2030.json"]:
    p = REPORTS / f
    if p.exists():
        with open(p) as fh:
            ffi_data[f.replace(".json","")] = json.load(fh)

# 3. Awards
awards = {}
for f in ["awards_2026.json", "awards_2030.json"]:
    p = REPORTS / f
    if p.exists():
        with open(p) as fh:
            awards[f.replace(".json","")] = json.load(fh)

# 4. Ensemble predictions
ensemble_2026 = ensemble_2030 = None
for year in ["2026", "2030"]:
    p = REPORTS / f"ensemble_{year}.csv"
    if p.exists():
        df = pd.read_csv(p)
        ensemble_2030 if year == "2030" else ensemble_2026

ensemble_2030_path = REPORTS / "ensemble_2030.csv"
ensemble_2030_csv = []
if ensemble_2030_path.exists():
    with open(ensemble_2030_path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ensemble_2030_csv.append(row)

ensemble_2026_path = REPORTS / "ensemble_2026.csv"
ensemble_2026_csv = []
if ensemble_2026_path.exists():
    with open(ensemble_2026_path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ensemble_2026_csv.append(row)

# 5. 2030 matches
matches_2030 = []
p = DATA / "2030" / "matches.csv"
if p.exists():
    with open(p) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            matches_2030.append(row)

# 6. Player features
player_features = []
p = DATA / "player_features.csv"
if p.exists():
    df = pd.read_csv(p)
    player_features = df.to_dict("records")

# 7. Injury features
injury_features = []
p = DATA / "injury_features.csv"
if p.exists():
    df = pd.read_csv(p)
    injury_features = df.to_dict("records")

# 8. Injury events
injury_events = []
p = DATA / "injury_events.csv"
if p.exists():
    df = pd.read_csv(p)
    injury_events = df.to_dict("records")

# 9. Youth scores
youth_scores = []
p = DATA / "youth_scores.csv"
if p.exists():
    with open(p) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            youth_scores.append(row)

# 10. Future squad strength
future_squad = []
p = DATA / "future_squad_strength.csv"
if p.exists():
    with open(p) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            future_squad.append(row)

# 11. Replacement generation
replacement_gen = []
p = DATA / "replacement_generation.csv"
if p.exists():
    with open(p) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            replacement_gen.append(row)

# 12. Historical matches
all_matches = []
p = DATA / "matches.csv"
if p.exists():
    with open(p) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            all_matches.append(row)

# 13. Extratime 2030
extratime_2030 = []
p = REPORTS / "extratime_2030.json"
if p.exists():
    with open(p) as fh:
        et = json.load(fh)
        extratime_2030 = [{"match_id": k, **v} for k, v in et.items() if isinstance(v, dict)]

# 14. StartXI 2030 summary
startxi_2030 = []
p = REPORTS / "startxi_2030.json"
if p.exists():
    with open(p) as fh:
        xi = json.load(fh)
        for mid, v in xi.items():
            if isinstance(v, dict):
                startxi_2030.append({
                    "match_id": mid,
                    "home_team": v.get("home_team",""),
                    "away_team": v.get("away_team",""),
                    "stage": v.get("stage",""),
                    "home_xi_count": len(v.get("home_xi", [])),
                    "away_xi_count": len(v.get("away_xi", [])),
                })

# Helper: serialize types
def js_val(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.ndarray,)): return v.tolist()
    if isinstance(v, (np.bool_,)): return bool(v)
    if pd.isna(v) if isinstance(v, float) else False: return None
    return v

def to_json(obj):
    return json.dumps(obj, default=js_val)

# Build embedded data
data_bundle = {
    "rankings_2026": rankings.get("rankings_2026", {}),
    "rankings_2030": rankings.get("rankings_2030", {}),
    "ffi_2026": ffi_data.get("ffi_2026", {}),
    "ffi_2030": ffi_data.get("ffi_2030", {}),
    "awards_2026": awards.get("awards_2026", {}),
    "awards_2030": awards.get("awards_2030", {}),
    "ensemble_2026": ensemble_2026_csv,
    "ensemble_2030": ensemble_2030_csv,
    "matches_2030": matches_2030,
    "player_features": player_features[:2000],
    "injury_features": injury_features[:2000],
    "injury_events": injury_events,
    "youth_scores": youth_scores,
    "future_squad": future_squad,
    "replacement_gen": replacement_gen,
    "all_matches": all_matches,
    "extratime_2030": extratime_2030,
    "startxi_2030": startxi_2030,
}

HTML = f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FIFA World Cup Predictor — Dashboard</title>
<script src="https://cdn.tailwindcss.com"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<script>
tailwind.config={{ darkMode: 'class', theme: {{ extend: {{ colors: {{ primary: '#3b82f6', accent: '#8b5cf6', surface: '#1e293b', card: '#0f172a' }} }} }} }};
</script>
<style>
* {{ scroll-behavior: smooth; }}
body {{ font-family: 'Inter', system-ui, -apple-system, sans-serif; }}
.stat-card {{ @apply bg-card border border-slate-700/50 rounded-xl p-4 backdrop-blur-sm transition-all duration-200; }}
.stat-card:hover {{ @apply border-primary/40 shadow-lg shadow-primary/5; }}
.chart-container {{ position: relative; height: 300px; width: 100%; }}
@media (min-width: 768px) {{ .chart-container {{ height: 350px; }} }}
.nav-link {{ @apply px-4 py-2 text-sm text-slate-400 hover:text-white transition-colors duration-200 border-b-2 border-transparent hover:border-primary; }}
.nav-link.active {{ @apply text-white border-primary; }}
.table-wrap {{ @apply overflow-x-auto rounded-xl border border-slate-700/50; }}
.table-wrap table {{ @apply w-full text-sm; }}
.table-wrap th {{ @apply px-4 py-3 text-left text-xs font-medium text-slate-400 uppercase tracking-wider bg-slate-800/50; }}
.table-wrap td {{ @apply px-4 py-3 text-slate-300 border-t border-slate-700/30; }}
.btn-tab {{ @apply px-4 py-2 text-sm rounded-lg transition-all duration-200 cursor-pointer; }}
.btn-tab.active {{ @apply bg-primary text-white; }}
.btn-tab:not(.active) {{ @apply bg-slate-800 text-slate-400 hover:bg-slate-700; }}
</style>
</head>
<body class="bg-slate-900 text-slate-200 min-h-screen">

<!-- Nav -->
<nav class="sticky top-0 z-50 bg-slate-900/95 backdrop-blur-md border-b border-slate-700/50">
  <div class="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between flex-wrap gap-2">
    <span class="text-lg font-bold text-white tracking-tight">⚽ World Cup Predictor</span>
    <div class="flex gap-1 overflow-x-auto" id="nav-links">
      <a href="#country" class="nav-link active" data-section="country">Countries</a>
      <a href="#players" class="nav-link" data-section="players">Players</a>
      <a href="#sims" class="nav-link" data-section="sims">Simulations</a>
      <a href="#future" class="nav-link" data-section="future">Future</a>
      <a href="#injuries" class="nav-link" data-section="injuries">Injuries</a>
    </div>
  </div>
</nav>

<main class="max-w-7xl mx-auto px-4 py-6 space-y-12">

<!-- ═══════════════════════════════════════════ -->
<!-- SECTION 1: COUNTRY STATISTICS -->
<!-- ═══════════════════════════════════════════ -->
<section id="country">
  <h2 class="text-2xl font-bold text-white mb-6 flex items-center gap-3">
    <span class="w-1 h-8 bg-primary rounded-full"></span> Country Statistics
  </h2>

  <!-- KPI Row -->
  <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8" id="country-kpis"></div>

  <!-- Charts Row -->
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Top 15 — Team Strength</h3><div class="chart-container"><canvas id="chart-country-strength"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">FFI Dimension Breakdown (Top 5 Nations)</h3><div class="chart-container"><canvas id="chart-country-ffi-radar"></canvas></div></div>
  </div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Youth Score vs Senior Strength</h3><div class="chart-container"><canvas id="chart-country-youth-scatter"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Top 15 — Football Future Index</h3><div class="chart-container"><canvas id="chart-country-ffi-bar"></canvas></div></div>
  </div>
  <div class="stat-card">
    <h3 class="text-sm font-semibold text-slate-400 mb-3">Top 20 Nations — All Metrics</h3>
    <div class="table-wrap"><table id="table-country-stats"><thead><tr><th>Rank</th><th>Nation</th><th>Strength</th><th>FFI</th><th>Youth Score</th><th>Talent</th><th>Manager</th><th>Financial</th><th>League</th><th>Youth Prod</th></tr></thead><tbody></tbody></table></div>
  </div>
</section>

<!-- ═══════════════════════════════════════════ -->
<!-- SECTION 2: PLAYER STATISTICS -->
<!-- ═══════════════════════════════════════════ -->
<section id="players">
  <h2 class="text-2xl font-bold text-white mb-6 flex items-center gap-3">
    <span class="w-1 h-8 bg-green-500 rounded-full"></span> Player Statistics
  </h2>
  <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8" id="player-kpis"></div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Rating Distribution</h3><div class="chart-container"><canvas id="chart-player-rating-dist"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Avg Rating by Position</h3><div class="chart-container"><canvas id="chart-player-position-rating"></canvas></div></div>
  </div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Age vs Rating (by Position)</h3><div class="chart-container"><canvas id="chart-player-age-rating"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Goals + Assists Distribution</h3><div class="chart-container"><canvas id="chart-player-goals"></canvas></div></div>
  </div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Market Value by Position</h3><div class="chart-container"><canvas id="chart-player-market-val"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Award Probabilities (Top 10)</h3><div class="chart-container"><canvas id="chart-player-awards"></canvas></div></div>
  </div>
</section>

<!-- ═══════════════════════════════════════════ -->
<!-- SECTION 3: SIMULATIONS -->
<!-- ═══════════════════════════════════════════ -->
<section id="sims">
  <h2 class="text-2xl font-bold text-white mb-6 flex items-center gap-3">
    <span class="w-1 h-8 bg-yellow-500 rounded-full"></span> 2030 World Cup Simulations
  </h2>
  <!-- Tabs -->
  <div class="flex gap-2 mb-6 flex-wrap" id="sim-tabs">
    <button class="btn-tab active" data-tab="tab-ensemble">Match Probabilities</button>
    <button class="btn-tab" data-tab="tab-extratime">Extra Time</button>
    <button class="btn-tab" data-tab="tab-standing">Group Standings</button>
    <button class="btn-tab" data-tab="tab-results">Match Results</button>
  </div>

  <div id="tab-ensemble" class="tab-content">
    <div class="grid lg:grid-cols-2 gap-6 mb-6">
      <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Outcome Distribution</h3><div class="chart-container"><canvas id="chart-sim-outcome"></canvas></div></div>
      <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Win Probabilities Distribution</h3><div class="chart-container"><canvas id="chart-sim-win-dist"></canvas></div></div>
    </div>
    <div class="stat-card">
      <h3 class="text-sm font-semibold text-slate-400 mb-3">All 2030 Match Predictions</h3>
      <div class="table-wrap"><table id="table-sim-matches"><thead><tr><th>Match</th><th>Home</th><th>Away</th><th>H Win</th><th>Draw</th><th>A Win</th><th>Pred</th></tr></thead><tbody></tbody></table></div>
    </div>
  </div>

  <div id="tab-extratime" class="tab-content hidden">
    <div class="grid lg:grid-cols-2 gap-6">
      <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Extra Time Probability by Stage</h3><div class="chart-container"><canvas id="chart-sim-et-stage"></canvas></div></div>
      <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">ET Probability Distribution (All Knockout)</h3><div class="chart-container"><canvas id="chart-sim-et-dist"></canvas></div></div>
    </div>
  </div>

  <div id="tab-standing" class="tab-content hidden">
    <div class="grid lg:grid-cols-3 gap-4" id="group-standings"></div>
  </div>

  <div id="tab-results" class="tab-content hidden">
    <div class="stat-card">
      <h3 class="text-sm font-semibold text-slate-400 mb-3">2030 Tournament Match Results</h3>
      <div class="table-wrap"><table id="table-sim-results"><thead><tr><th>Stage</th><th>Home</th><th>Score</th><th>Away</th><th>ET</th><th>Pens</th></tr></thead><tbody></tbody></table></div>
    </div>
  </div>
</section>

<!-- ═══════════════════════════════════════════ -->
<!-- SECTION 4: FUTURE RANKINGS -->
<!-- ═══════════════════════════════════════════ -->
<section id="future">
  <h2 class="text-2xl font-bold text-white mb-6 flex items-center gap-3">
    <span class="w-1 h-8 bg-purple-500 rounded-full"></span> Future Rankings & Projections
  </h2>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Top 15 — 4-Year Squad Projection</h3><div class="chart-container"><canvas id="chart-future-squad"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Youth Pipeline Depth (Top 15)</h3><div class="chart-container"><canvas id="chart-future-youth-pipeline"></canvas></div></div>
  </div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Replacement Generation Gap</h3><div class="chart-container"><canvas id="chart-future-replacement"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Trend Analysis (Rising vs Declining)</h3><div class="chart-container"><canvas id="chart-future-trend"></canvas></div></div>
  </div>
  <div class="stat-card">
    <h3 class="text-sm font-semibold text-slate-400 mb-3">All Nations — Future Squad Strength</h3>
    <div class="table-wrap"><table id="table-future-squad"><thead><tr><th>Nation</th><th>Current</th><th>4yr</th><th>8yr</th><th>Δ4yr</th><th>Δ8yr</th><th>Trend</th><th>Avg Age</th><th>Youth Impact</th></tr></thead><tbody></tbody></table></div>
  </div>
</section>

<!-- ═══════════════════════════════════════════ -->
<!-- SECTION 5: INJURY PROJECTIONS -->
<!-- ═══════════════════════════════════════════ -->
<section id="injuries">
  <h2 class="text-2xl font-bold text-white mb-6 flex items-center gap-3">
    <span class="w-1 h-8 bg-red-500 rounded-full"></span> Injury Projections
  </h2>
  <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8" id="injury-kpis"></div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Injury Frequency by Type</h3><div class="chart-container"><canvas id="chart-injury-type"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Injuries by Position</h3><div class="chart-container"><canvas id="chart-injury-position"></canvas></div></div>
  </div>
  <div class="grid lg:grid-cols-2 gap-6 mb-6">
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Availability Probability Distribution</h3><div class="chart-container"><canvas id="chart-injury-availability"></canvas></div></div>
    <div class="stat-card"><h3 class="text-sm font-semibold text-slate-400 mb-3">Recovery Days by Severity</h3><div class="chart-container"><canvas id="chart-injury-recovery"></canvas></div></div>
  </div>
  <div class="stat-card">
    <h3 class="text-sm font-semibold text-slate-400 mb-3">Recent Injury Events</h3>
    <div class="table-wrap"><table id="table-injury-events"><thead><tr><th>Player</th><th>Type</th><th>Severity</th><th>Recovery Days</th><th>Nation</th><th>Match Day</th></tr></thead><tbody></tbody></table></div>
  </div>
</section>

</main>

<footer class="border-t border-slate-700/50 mt-12 py-6 text-center text-sm text-slate-500">
  FIFA World Cup Predictor AI — Generated {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}
</footer>

<script>
const DATA = {to_json(data_bundle)};

// ── Helpers ──
function randColor(i) {{ const colors = ['#3b82f6','#8b5cf6','#10b981','#f59e0b','#ef4444','#ec4899','#14b8a6','#f97316','#6366f1','#84cc16','#06b6d4','#d946ef','#0ea5e9','#eab308','#22c55e']; return colors[i % colors.length]; }}

function makeChart(id, cfg) {{ const ctx = document.getElementById(id); if(!ctx) return; new Chart(ctx, cfg); }}

// ────────────────────
// SECTION 1: COUNTRY
// ────────────────────
(function() {{
  const r = DATA.rankings_2026;
  const ffi = DATA.ffi_2026;
  const youth = DATA.youth_scores;
  const future = DATA.future_squad;

  // KPI
  const nTeams = Object.keys(r.current_rankings || {{}}).length || 48;
  const topNation = Object.entries(r.current_rankings || {{}}).sort((a,b)=>b[1]-a[1])[0];
  const ffiTop = (ffi.rankings||[]).length;
  const youthTop = youth.filter(y => parseFloat(y.youth_score||0) > 50).length;
  document.getElementById('country-kpis').innerHTML = `
    <div class="stat-card"><div class="text-2xl font-bold text-white">${{nTeams}}</div><div class="text-xs text-slate-400">Ranked Nations</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-primary">${{topNation?topNation[0]:'-'}}</div><div class="text-xs text-slate-400">Current #1 (${{topNation?topNation[1].toFixed(1):'-'}})</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-accent">${{ffiTop}}</div><div class="text-xs text-slate-400">FFI Rankings</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-green-400">${{youthTop}}</div><div class="text-xs text-slate-400">Nations Youth Score >50</div></div>
  `;

  // Strength bar chart (top 15)
  const strengths = Object.entries(r.current_rankings||{{}}).sort((a,b)=>b[1]-a[1]).slice(0,15);
  makeChart('chart-country-strength', {{
    type: 'bar',
    data: {{ labels: strengths.map(s=>s[0]), datasets: [{{ label: 'Strength', data: strengths.map(s=>s[1]), backgroundColor: strengths.map((_,i)=>randColor(i)), borderRadius: 4 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ beginAtZero: true, max: 100, grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // FFI Radar (top 5)
  const ffiRankings = (ffi.rankings||[]).slice(0,5);
  const dims = ['talent_pipeline','manager_quality','financial_strength','league_development','squad_age','youth_production'];
  makeChart('chart-country-ffi-radar', {{
    type: 'radar',
    data: {{ labels: dims.map(d=>d.replace(/_/g,' ')),
      datasets: ffiRankings.map((n,i)=>({{
        label: n.nation, data: dims.map(d=>parseFloat(n[d]||0)),
        borderColor: randColor(i), backgroundColor: randColor(i)+'20', tension: 0.2
      }}))
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#94a3b8' }} }} }}, scales: {{ r: {{ min: 0, max: 100, grid: {{ color: '#ffffff15' }}, ticks: {{ color: '#64748b' }} }} }} }}
  }});

  // Youth score vs senior scatter
  const youthScatter = youth.filter(y => y.senior_strength && y.youth_score).map(y => ({{ x: parseFloat(y.senior_strength), y: parseFloat(y.youth_score), nation: y.nation }}));
  makeChart('chart-country-youth-scatter', {{
    type: 'scatter',
    data: {{ datasets: [{{ label: 'Nations', data: youthScatter, backgroundColor: '#3b82f6', pointRadius: 5 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ label: ctx => ctx.raw.nation + ' (' + ctx.raw.x + ', ' + ctx.raw.y + ')' }} }} }}, scales: {{ x: {{ title: {{ display: true, text: 'Senior Strength', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }} }}, y: {{ title: {{ display: true, text: 'Youth Score', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }} }} }} }}
  }});

  // FFI bar
  const ffiTop15 = (ffi.rankings||[]).slice(0,15);
  makeChart('chart-country-ffi-bar', {{
    type: 'bar',
    data: {{ labels: ffiTop15.map(n=>n.nation), datasets: [{{ label: 'FFI', data: ffiTop15.map(n=>parseFloat(n.ffi)), backgroundColor: ffiTop15.map((_,i)=>randColor(i)), borderRadius: 4 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ beginAtZero: true, max: 100, grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Table
  const tableBody = document.querySelector('#table-country-stats tbody');
  const ffiMap = {{}}; (ffi.rankings||[]).forEach(n => {{ ffiMap[n.nation] = n; }});
  const youthMap = {{}}; youth.forEach(y => {{ youthMap[y.nation] = y; }});
  const sorted = Object.entries(r.current_rankings||{{}}).sort((a,b)=>b[1]-a[1]).slice(0,20);
  tableBody.innerHTML = sorted.map(([nation, str], i) => {{
    const f = ffiMap[nation] || {{}};
    const y = youthMap[nation] || {{}};
    return `<tr><td>${{i+1}}</td><td class="font-medium text-white">${{nation}}</td><td>${{str.toFixed(1)}}</td><td>${{f.ffi?parseFloat(f.ffi).toFixed(1):'-'}}</td><td>${{y.youth_score?parseFloat(y.youth_score).toFixed(1):'-'}}</td><td>${{f.talent_pipeline?parseFloat(f.talent_pipeline).toFixed(0):'-'}}</td><td>${{f.manager_quality?parseFloat(f.manager_quality).toFixed(0):'-'}}</td><td>${{f.financial_strength?parseFloat(f.financial_strength).toFixed(0):'-'}}</td><td>${{f.league_development?parseFloat(f.league_development).toFixed(0):'-'}}</td><td>${{f.youth_production?parseFloat(f.youth_production).toFixed(0):'-'}}</td></tr>`;
  }}).join('');
}})();

// ────────────────────
// SECTION 2: PLAYERS
// ────────────────────
(function() {{
  const pf = DATA.player_features;
  if (!pf.length) return;

  const nPlayers = pf.length;
  const avgRating = pf.reduce((s,p)=>s+parseFloat(p.avg_rating||0),0)/nPlayers;
  const totalGoals = pf.reduce((s,p)=>s+parseInt(p.goals||0),0);
  const totalAssists = pf.reduce((s,p)=>s+parseInt(p.assists||0),0);
  const totalMV = pf.reduce((s,p)=>s+parseFloat(p.market_value_eur||0),0);
  document.getElementById('player-kpis').innerHTML = `
    <div class="stat-card"><div class="text-2xl font-bold text-white">${{nPlayers.toLocaleString()}}</div><div class="text-xs text-slate-400">Players</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-green-400">${{avgRating.toFixed(2)}}</div><div class="text-xs text-slate-400">Avg Rating</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-yellow-400">${{totalGoals}}</div><div class="text-xs text-slate-400">Total Goals</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-accent">${{(totalMV/1e9).toFixed(1)}}B</div><div class="text-xs text-slate-400">Market Value (€)</div></div>
  `;

  // Rating distribution
  const bins = {{}};
  for (let i=0;i<=10;i++) bins[i] = 0;
  pf.forEach(p => {{ const r = Math.floor(parseFloat(p.avg_rating||0)); if (r>=0&&r<=10) bins[r]++; }});
  makeChart('chart-player-rating-dist', {{
    type: 'bar',
    data: {{ labels: Object.keys(bins).map(k=>k+'-'+ (+k+1)), datasets: [{{ label: 'Players', data: Object.values(bins), backgroundColor: '#3b82f6', borderRadius: 3 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Position ratings
  const posRatings = {{}};
  pf.forEach(p => {{ const pos = p.position||'MID'; if(!posRatings[pos]) posRatings[pos] = []; posRatings[pos].push(parseFloat(p.avg_rating||0)); }});
  const posLabels = Object.keys(posRatings);
  const posAvgs = posLabels.map(k => posRatings[k].reduce((a,b)=>a+b,0)/posRatings[k].length);
  makeChart('chart-player-position-rating', {{
    type: 'bar',
    data: {{ labels: posLabels, datasets: [{{ label: 'Avg Rating', data: posAvgs, backgroundColor: ['#3b82f6','#10b981','#f59e0b','#ef4444'], borderRadius: 4 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ min: 5, max: 8, grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Age vs rating scatter
  const ageScatter = pf.filter(p => p.age && p.avg_rating).map(p => ({{ x: parseInt(p.age), y: parseFloat(p.avg_rating), pos: p.position }}));
  const agePosColors = {{GK:'#3b82f6',DEF:'#10b981',MID:'#f59e0b',FWD:'#ef4444'}};
  const ageDatasets = Object.keys(agePosColors).map(pos => ({{
    label: pos, data: ageScatter.filter(p=>p.pos===pos), backgroundColor: agePosColors[pos], pointRadius: 3
  }}));
  makeChart('chart-player-age-rating', {{
    type: 'scatter',
    data: {{ datasets: ageDatasets }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#94a3b8' }} }} }}, scales: {{ x: {{ title: {{ display: true, text: 'Age', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }} }}, y: {{ title: {{ display: true, text: 'Rating', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }} }} }} }}
  }});

  // Goals distribution
  const goalBins = {{}};
  for (let i=0;i<=10;i++) goalBins[i] = 0;
  pf.forEach(p => {{ const g = Math.min(parseInt(p.goals||0),10); goalBins[g]++; }});
  makeChart('chart-player-goals', {{
    type: 'bar',
    data: {{ labels: Object.keys(goalBins).map(k=>k+'g'), datasets: [{{ label: 'Players', data: Object.values(goalBins), backgroundColor: '#10b981', borderRadius: 3 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Market value by position
  const posMV = {{}};
  pf.forEach(p => {{ const pos = p.position||'MID'; if(!posMV[pos]) posMV[pos] = []; posMV[pos].push(parseFloat(p.market_value_eur||0)/1e6); }});
  const mvLabels = Object.keys(posMV);
  const mvAvgs = mvLabels.map(k => posMV[k].reduce((a,b)=>a+b,0)/posMV[k].length);
  makeChart('chart-player-market-val', {{
    type: 'bar',
    data: {{ labels: mvLabels, datasets: [{{ label: 'Avg Market Value (M €)', data: mvAvgs, backgroundColor: ['#3b82f6','#10b981','#f59e0b','#ef4444'], borderRadius: 4 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Awards
  const awards = DATA.awards_2026;
  if (awards && awards.predictions) {{
    const allCandidates = [];
    ['golden_boot','golden_ball','golden_glove','best_young_player'].forEach(cat => {{
      (awards.predictions[cat]||[]).slice(0,5).forEach(c => {{
        const name = c.player_name || c.name || '?';
        const prob = parseFloat(c.prob||0);
        if (prob > 0.01) allCandidates.push({{ name, prob, cat }});
      }});
    }});
    const top10 = allCandidates.sort((a,b)=>b.prob-a.prob).slice(0,10);
    if (top10.length) {{
      makeChart('chart-player-awards', {{
        type: 'bar',
        data: {{ labels: top10.map(c=>c.name), datasets: [{{ label: 'Prob', data: top10.map(c=>+(c.prob*100).toFixed(1)), backgroundColor: top10.map((c,i)=>c.cat==='golden_boot'?'#f59e0b':c.cat==='golden_ball'?'#8b5cf6':c.cat==='golden_glove'?'#10b981':'#3b82f6'), borderRadius: 3 }}] }},
        options: {{ responsive: true, maintainAspectRatio: false, indexAxis: 'y', plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ label: ctx => ctx.raw + '%' }} }} }}, scales: {{ x: {{ title: {{ display: true, text: 'Probability (%)', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }} }}, y: {{ grid: {{ display: false }} }} }} }}
      }});
    }}
  }}
}})();

// ────────────────────
// SECTION 3: SIMULATIONS
// ────────────────────
(function() {{
  const ens = DATA.ensemble_2030;
  const matches = DATA.matches_2030;
  const et = DATA.extratime_2030;
  if (!ens.length) return;

  // Outcome distribution pie
  const outcomes = {{H:0, D:0, A:0}};
  ens.forEach(r => {{ outcomes[r.predicted_outcome||'D']++; }});
  makeChart('chart-sim-outcome', {{
    type: 'doughnut',
    data: {{ labels: ['Home Win','Draw','Away Win'], datasets: [{{ data: [outcomes.H, outcomes.D, outcomes.A], backgroundColor: ['#3b82f6','#94a3b8','#ef4444'] }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#94a3b8' }} }} }} }}
  }});

  // Win prob distribution
  const homeWins = ens.map(r=>+r.home_win).sort((a,b)=>a-b);
  const bins = {{}};
  for (let i=0;i<10;i++) bins[i] = 0;
  homeWins.forEach(v => {{ const b = Math.floor(v*10); if (b>=0&&b<10) bins[b]++; }});
  makeChart('chart-sim-win-dist', {{
    type: 'bar',
    data: {{ labels: Object.keys(bins).map(k=>(k/10).toFixed(1)+'-'+((+k+1)/10).toFixed(1)), datasets: [{{ label: 'Matches', data: Object.values(bins), backgroundColor: '#3b82f6', borderRadius: 3 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Table
  const tbody = document.querySelector('#table-sim-matches tbody');
  tbody.innerHTML = ens.slice(0, 104).map(r => {{
    const hw = (+r.home_win*100).toFixed(0), dr = (+r.draw*100).toFixed(0), aw = (+r.away_win*100).toFixed(0);
    const cls = r.predicted_outcome==='H'?'text-green-400':r.predicted_outcome==='A'?'text-red-400':'text-yellow-400';
    return `<tr><td class="text-slate-500">${{r.match_id}}</td><td class="font-medium text-white">${{r.home_team}}</td><td>${{r.away_team}}</td><td>${{hw}}%</td><td>${{dr}}%</td><td>${{aw}}%</td><td class="${{cls}} font-bold">${{r.predicted_outcome}}</td></tr>`;
  }}).join('');

  // Extra time
  if (et.length) {{
    const stageMap = {{}};
    et.forEach(e => {{ const s = e.stage || 'Unknown'; if(!stageMap[s]) stageMap[s]=[]; stageMap[s].push(+(e.extra_time_probability||0)); }});
    const stages = Object.keys(stageMap);
    const etAvgs = stages.map(s => stageMap[s].reduce((a,b)=>a+b,0)/stageMap[s].length);
    makeChart('chart-sim-et-stage', {{
      type: 'bar',
      data: {{ labels: stages, datasets: [{{ label: 'Avg ET Prob', data: etAvgs.map(v=>+(v*100).toFixed(1)), backgroundColor: '#f59e0b', borderRadius: 4 }}] }},
      options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ title: {{ display: true, text: 'ET Probability (%)', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }}, max: 100 }} }}, x: {{ grid: {{ display: false }} }} }}
    }});

    const etProbs = et.map(e=>+(e.extra_time_probability||0)).sort((a,b)=>a-b);
    const etBins = {{}};
    for (let i=0;i<10;i++) etBins[i]=0;
    etProbs.forEach(v => {{ const b=Math.floor(v*10); if(b>=0&&b<10) etBins[b]++; }});
    makeChart('chart-sim-et-dist', {{
      type: 'bar',
      data: {{ labels: Object.keys(etBins).map(k=>(k/10).toFixed(1)+'-'+((+k+1)/10).toFixed(1)), datasets: [{{ label: 'Matches', data: Object.values(etBins), backgroundColor: '#f59e0b', borderRadius: 3 }}] }},
      options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
    }});
  }}

  // Group standings
  if (matches.length) {{
    const groups = {{}};
    matches.filter(m => m.stage === 'Group Stage').forEach(m => {{
      const g = (m.home_team_id || 'A').toString().charCodeAt(0);
      const gl = 'ABCDEFGHIJKL'[((m.match_id||1)-1) % 12];
      if (!groups[gl]) groups[gl] = {{}};
      if (!groups[gl][m.home_team]) groups[gl][m.home_team] = {{ pts:0, gf:0, ga:0, gd:0, mp:0 }};
      if (!groups[gl][m.away_team]) groups[gl][m.away_team] = {{ pts:0, gf:0, ga:0, gd:0, mp:0 }};
      const hs = +m.home_score||0, as = +m.away_score||0;
      groups[gl][m.home_team].mp++; groups[gl][m.away_team].mp++;
      groups[gl][m.home_team].gf+=hs; groups[gl][m.home_team].ga+=as; groups[gl][m.home_team].gd+=hs-as;
      groups[gl][m.away_team].gf+=as; groups[gl][m.away_team].ga+=hs; groups[gl][m.away_team].gd+=as-hs;
      if (hs>as) {{ groups[gl][m.home_team].pts+=3; groups[gl][m.away_team].pts+=0; }}
      else if (hs<as) {{ groups[gl][m.home_team].pts+=0; groups[gl][m.away_team].pts+=3; }}
      else {{ groups[gl][m.home_team].pts+=1; groups[gl][m.away_team].pts+=1; }}
    }});
    const container = document.getElementById('group-standings');
    Object.keys(groups).sort().forEach(g => {{
      const teams = Object.entries(groups[g]).sort((a,b)=>b[1].pts-a[1].pts||b[1].gd-a[1].gd);
      container.innerHTML += `<div class="stat-card"><h4 class="text-xs font-bold text-slate-400 uppercase mb-2">Group ${{g}}</h4><table class="w-full text-xs"><thead><tr class="text-slate-500"><th class="text-left">Team</th><th>P</th><th>GD</th><th>Pts</th></tr></thead><tbody>${{teams.map(([t,s])=>`<tr class="border-t border-slate-700/30"><td class="font-medium text-white py-1">${{t}}</td><td class="text-center">${{s.mp}}</td><td class="text-center">${{s.gd>0?'+'+s.gd:s.gd}}</td><td class="text-center font-bold text-primary">${{s.pts}}</td></tr>`).join('')}}</tbody></table></div>`;
    }});
  }}

  // Results table
  const resultsBody = document.querySelector('#table-sim-results tbody');
  if (matches.length) {{
    resultsBody.innerHTML = matches.map(m => {{
      const etTag = m.extra_time==='1'||m.extra_time===true?'<span class="text-yellow-400">ET</span>':'';
      const penTag = m.penalty_shootout==='1'||m.penalty_shootout===true?'<span class="text-red-400">PEN</span>':'';
      return `<tr><td class="text-slate-500 text-xs">${{m.stage}}</td><td class="font-medium text-white">${{m.home_team}}</td><td class="text-center font-bold text-white">${{m.home_score}}-${{m.away_score}}</td><td>${{m.away_team}}</td><td>${{etTag}}</td><td>${{penTag}}</td></tr>`;
    }}).join('');
  }}
}})();

// ────────────────────
// SECTION 4: FUTURE
// ────────────────────
(function() {{
  const fs = DATA.future_squad;
  const youth = DATA.youth_scores;
  const repl = DATA.replacement_gen;
  if (!fs.length) return;

  // Squad projection
  const top15 = fs.sort((a,b)=>+b.current_strength - +a.current_strength).slice(0,15);
  makeChart('chart-future-squad', {{
    type: 'bar',
    data: {{ labels: top15.map(n=>n.nation),
      datasets: [
        {{ label: 'Current', data: top15.map(n=>+n.current_strength), backgroundColor: '#3b82f688', borderRadius: 3 }},
        {{ label: '4yr', data: top15.map(n=>+n.projected_4yr), backgroundColor: '#10b98188', borderRadius: 3 }},
        {{ label: '8yr', data: top15.map(n=>+n.projected_8yr), backgroundColor: '#f59e0b88', borderRadius: 3 }}
      ]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#94a3b8' }} }} }}, scales: {{ y: {{ beginAtZero: true, max: 100, grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Youth pipeline
  const youthTop15 = youth.filter(y=>y.youth_score).sort((a,b)=>+b.youth_score - +a.youth_score).slice(0,15);
  makeChart('chart-future-youth-pipeline', {{
    type: 'bar',
    data: {{ labels: youthTop15.map(n=>n.nation),
      datasets: [
        {{ label: 'U17 Score', data: youthTop15.map(n=>+n.u17_score), backgroundColor: '#3b82f688', borderRadius: 3 }},
        {{ label: 'U20 Score', data: youthTop15.map(n=>+n.u20_score), backgroundColor: '#10b98188', borderRadius: 3 }},
        {{ label: 'Senior Score', data: youthTop15.map(n=>+n.young_senior_score), backgroundColor: '#f59e0b88', borderRadius: 3 }}
      ]
    }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#94a3b8' }} }} }}, scales: {{ y: {{ beginAtZero: true, grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Replacement gap
  if (repl.length) {{
    const replTop15 = repl.sort((a,b)=>+b.generation_gap - +a.generation_gap).slice(0,15);
    makeChart('chart-future-replacement', {{
      type: 'bar',
      data: {{ labels: replTop15.map(n=>n.nation), datasets: [{{ label: 'Generation Gap', data: replTop15.map(n=>+n.generation_gap), backgroundColor: replTop15.map(n=>+n.generation_gap > 5 ? '#ef4444' : +n.generation_gap > 2 ? '#f59e0b' : '#10b981'), borderRadius: 4 }}] }},
      options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
    }});
  }}

  // Trend pie
  const rising = fs.filter(n=>n.trend?.toLowerCase().includes('rising')).length;
  const declining = fs.filter(n=>n.trend?.toLowerCase().includes('decline')).length;
  const stable = fs.length - rising - declining;
  makeChart('chart-future-trend', {{
    type: 'doughnut',
    data: {{ labels: ['Rising ('+rising+')','Declining ('+declining+')','Stable ('+stable+')'], datasets: [{{ data: [rising, declining, stable], backgroundColor: ['#10b981','#ef4444','#94a3b8'] }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ position: 'bottom', labels: {{ color: '#94a3b8' }} }} }} }}
  }});

  // Table
  const tbody = document.querySelector('#table-future-squad tbody');
  tbody.innerHTML = fs.sort((a,b)=>+b.current_strength - +a.current_strength).map(n => {{
    const trendCls = n.trend?.toLowerCase().includes('rising')?'text-green-400':n.trend?.toLowerCase().includes('decline')?'text-red-400':'text-slate-400';
    return `<tr><td class="font-medium text-white">${{n.nation}}</td><td>${{(+n.current_strength).toFixed(1)}}</td><td>${{(+n.projected_4yr).toFixed(1)}}</td><td>${{(+n.projected_8yr).toFixed(1)}}</td><td class="${{+n.change_4yr>0?'text-green-400':'text-red-400'}}">${{(+n.change_4yr).toFixed(1)}}</td><td class="${{+n.change_8yr>0?'text-green-400':'text-red-400'}}">${{(+n.change_8yr).toFixed(1)}}</td><td class="${{trendCls}}">${{n.trend}}</td><td>${{(+n.avg_age).toFixed(1)}}</td><td>${{(+n.youth_impact_4yr).toFixed(1)}}</td></tr>`;
  }}).join('');
}})();

// ────────────────────
// SECTION 5: INJURIES
// ────────────────────
(function() {{
  const ie = DATA.injury_events;
  const injf = DATA.injury_features;
  if (!ie.length && !injf.length) return;

  const nEvents = ie.length;
  const nPlayers = injf.length;
  const avgAvail = injf.length ? (injf.reduce((s,p)=>s+parseFloat(p.availability_probability||0),0)/injf.length) : 0;
  const severeCount = ie.filter(e=>e.severity==='severe').length;

  document.getElementById('injury-kpis').innerHTML = `
    <div class="stat-card"><div class="text-2xl font-bold text-red-400">${{nEvents.toLocaleString()}}</div><div class="text-xs text-slate-400">Injury Events</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-white">${{nPlayers.toLocaleString()}}</div><div class="text-xs text-slate-400">Players Tracked</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-green-400">${{(avgAvail*100).toFixed(0)}}%</div><div class="text-xs text-slate-400">Avg Availability</div></div>
    <div class="stat-card"><div class="text-2xl font-bold text-orange-400">${{severeCount}}</div><div class="text-xs text-slate-400">Severe Injuries</div></div>
  `;

  // Injury type
  const typeCounts = {{}};
  ie.forEach(e => {{ const t = e.injury_type||'other'; typeCounts[t] = (typeCounts[t]||0)+1; }});
  const typeLabels = Object.keys(typeCounts);
  const typeVals = Object.values(typeCounts);
  makeChart('chart-injury-type', {{
    type: 'bar',
    data: {{ labels: typeLabels, datasets: [{{ label: 'Count', data: typeVals, backgroundColor: typeLabels.map((_,i)=>randColor(i)), borderRadius: 4 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Injury by position
  const posInj = {{}};
  ie.forEach(e => {{ const p = e.position||'MID'; posInj[p] = (posInj[p]||0)+1; }});
  const posLabels2 = Object.keys(posInj);
  const posVals2 = Object.values(posInj);
  makeChart('chart-injury-position', {{
    type: 'bar',
    data: {{ labels: posLabels2, datasets: [{{ label: 'Injuries', data: posVals2, backgroundColor: ['#3b82f6','#10b981','#f59e0b','#ef4444'], borderRadius: 4 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Availability distribution
  const availBins = {{}};
  for (let i=0;i<10;i++) availBins[i]=0;
  injf.forEach(p => {{ const a=parseFloat(p.availability_probability||0); const b=Math.floor(a*10); if(b>=0&&b<10) availBins[b]++; }});
  makeChart('chart-injury-availability', {{
    type: 'bar',
    data: {{ labels: Object.keys(availBins).map(k=>(k/10).toFixed(1)+'-'+((+k+1)/10).toFixed(1)), datasets: [{{ label: 'Players', data: Object.values(availBins), backgroundColor: '#10b981', borderRadius: 3 }}] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }} }}
  }});

  // Recovery by severity
  const severityRec = {{}};
  ie.forEach(e => {{ const s = e.severity||'minor'; if(!severityRec[s]) severityRec[s]=[]; severityRec[s].push(parseInt(e.recovery_days||0)); }});
  const sevLabels = Object.keys(severityRec);
  const sevAvgs = sevLabels.map(k => severityRec[k].reduce((a,b)=>a+b,0)/severityRec[k].length);
  const sevMax = sevLabels.map(k => Math.max(...severityRec[k]));
  makeChart('chart-injury-recovery', {{
    type: 'bar',
    data: {{ labels: sevLabels, datasets: [
      {{ label: 'Avg Recovery (days)', data: sevAvgs.map(v=>+v.toFixed(1)), backgroundColor: ['#10b981','#f59e0b','#ef4444'], borderRadius: 4 }}
    ] }},
    options: {{ responsive: true, maintainAspectRatio: false, plugins: {{ legend: {{ display: false }} }}, scales: {{ y: {{ title: {{ display: true, text: 'Days', color: '#94a3b8' }}, grid: {{ color: '#ffffff10' }} }}, x: {{ grid: {{ display: false }} }} }}
  }});

  // Events table
  const tbody = document.querySelector('#table-injury-events tbody');
  tbody.innerHTML = ie.slice(0, 50).map(e => {{
    const sevCls = e.severity==='severe'?'text-red-400':e.severity==='moderate'?'text-yellow-400':'text-green-400';
    return `<tr><td class="font-medium text-white text-xs">#${{e.player_id}}</td><td>${{e.injury_type}}</td><td class="${{sevCls}}">${{e.severity}}</td><td>${{e.recovery_days}}</td><td>${{e.nation||'-'}}</td><td>${{e.match_day||'-'}}</td></tr>`;
  }}).join('');
}})();

// ── Tab switching ──
document.querySelectorAll('.btn-tab').forEach(btn => {{
  btn.addEventListener('click', function() {{
    document.querySelectorAll('.btn-tab').forEach(b => b.classList.remove('active'));
    this.classList.add('active');
    document.querySelectorAll('.tab-content').forEach(t => t.classList.add('hidden'));
    document.getElementById(this.dataset.tab)?.classList.remove('hidden');
  }});
}});

// ── Nav active tracking ──
const observer = new IntersectionObserver(entries => {{
  entries.forEach(e => {{
    if (e.isIntersecting) {{
      document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
      const link = document.querySelector(`.nav-link[data-section="${{e.target.id}}"]`);
      if (link) link.classList.add('active');
    }}
  }});
}}, {{ threshold: 0.3 }});
document.querySelectorAll('section').forEach(s => observer.observe(s));

// ── Responsive resize handler for charts ──
let resizeTimer;
window.addEventListener('resize', () => {{
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {{
    document.querySelectorAll('canvas').forEach(c => {{
      const chart = Chart.getChart(c);
      if (chart) chart.resize();
    }});
  }}, 200);
}});
</script>
</body>
</html>"""

with open(OUT, "w", encoding="utf-8") as f:
    f.write(HTML)

print(f"Dashboard generated: {OUT}")
print(f"Size: {os.path.getsize(OUT) / 1024:.0f} KB")
