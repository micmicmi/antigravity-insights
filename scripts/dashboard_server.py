"""Interactive Local Web Dashboard for Antigravity Insights (FastAPI + Chart.js).

Provides live RAG semantic search, project filtering, activity trends visualization,
file hotspots, work-style profiling, wasteful pattern diagnostics, and CSV/JSON export.

Run:
    python scripts/dashboard_server.py --port 8765
"""
from __future__ import annotations

import argparse
import csv
import io
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, PlainTextResponse

from analyze_insights import analyze_transcripts
from semantic_rag import LocalVectorRAG

app = FastAPI(title="Antigravity Insights Dashboard")
_rag = LocalVectorRAG()
_rag_loaded = False


def _ensure_rag() -> LocalVectorRAG:
    global _rag_loaded
    if not _rag_loaded:
        _rag.load()
        _rag_loaded = True
    return _rag


@app.get("/api/report")
def api_report(project: Optional[str] = Query(default=None), days: Optional[int] = Query(default=None)):
    return analyze_transcripts(days=days, project_filter=project)


@app.get("/api/semantic")
def api_semantic(
    q: str = Query(..., min_length=1),
    project: Optional[str] = Query(default=None),
    top_k: int = Query(default=10, ge=1, le=30),
    rebuild: bool = Query(default=False),
):
    rag = _ensure_rag()
    if rebuild:
        rag.load(rebuild=True)
    hits = rag.search(q, top_k=top_k, project_filter=project)
    return {"backend": rag.backend, "chunks": len(rag.chunks), "query": q, "hits": hits}


@app.get("/api/trends.csv", response_class=PlainTextResponse)
def api_trends_csv(project: Optional[str] = Query(default=None), days: Optional[int] = Query(default=None)):
    report = analyze_transcripts(days=days, project_filter=project)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["date", "prompts", "turns", "output_tokens"])
    writer.writeheader()
    writer.writerows(report.get("activity_trends", []))
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=antigravity_activity_trends.csv"},
    )


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Antigravity Insights — Interactive Dashboard</title>
<script src="https://cdn.tailwindcss.com"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
</head>
<body class="bg-[#07090f] text-slate-200 min-h-screen p-6 font-sans">
<div class="max-w-7xl mx-auto space-y-6">
  <header class="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
    <div>
      <h1 class="text-2xl font-bold text-white">Antigravity Insights Dashboard</h1>
      <p class="text-xs text-slate-400">RAG Semantic Search &bull; Per-Project Analytics &bull; File Hotspots &bull; Work-Style Profile</p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      <select id="projSelect" class="bg-slate-900 border border-white/15 rounded-lg px-3 py-1.5 text-sm text-white">
        <option value="">All Projects</option>
      </select>
      <select id="daysSelect" class="bg-slate-900 border border-white/15 rounded-lg px-3 py-1.5 text-sm text-white">
        <option value="">All History</option>
        <option value="7">Last 7 Days</option>
        <option value="30">Last 30 Days</option>
        <option value="90">Last 90 Days</option>
      </select>
      <a id="csvLink" href="/api/trends.csv" class="bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold px-3 py-2 rounded-lg">Export CSV</a>
    </div>
  </header>

  <!-- RAG Semantic Search -->
  <section class="bg-slate-900/80 border border-indigo-500/30 rounded-2xl p-5 space-y-3">
    <div class="flex items-center justify-between">
      <h2 class="text-sm font-bold text-indigo-300 uppercase tracking-wide">RAG Semantic Search (Find Past Solutions by Meaning)</h2>
      <span id="ragMeta" class="text-xs text-slate-400 font-mono"></span>
    </div>
    <div class="flex gap-2">
      <input id="semInput" type="text" placeholder="e.g. why did stop loss exit early or how we fixed TWS quote timeout..."
        class="flex-1 bg-slate-950 border border-white/15 rounded-xl px-4 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-400"/>
      <button id="semBtn" class="bg-indigo-600 hover:bg-indigo-500 text-white font-semibold px-5 py-2.5 rounded-xl text-sm">Search</button>
    </div>
    <div id="semResults" class="space-y-2 text-xs"></div>
  </section>

  <!-- KPI Cards -->
  <section id="kpiGrid" class="grid grid-cols-2 md:grid-cols-6 gap-3"></section>

  <!-- Activity Trends Chart -->
  <section class="bg-slate-900/70 border border-white/10 rounded-2xl p-5">
    <h2 class="text-sm font-bold text-white mb-3">Activity Trends (Model Turns &amp; Prompts per Day)</h2>
    <div class="h-64"><canvas id="trendsChart"></canvas></div>
  </section>

  <!-- Recommendations + File Hotspots -->
  <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
    <section class="bg-slate-900/70 border border-white/10 rounded-2xl p-5">
      <h2 class="text-sm font-bold text-emerald-400 mb-3">Actionable Efficiency Recommendations</h2>
      <ul id="recList" class="list-disc list-inside space-y-2 text-xs text-slate-300 leading-relaxed"></ul>
    </section>
    <section class="bg-slate-900/70 border border-white/10 rounded-2xl p-5 overflow-x-auto">
      <h2 class="text-sm font-bold text-amber-400 mb-3">File Hotspots (Churn = Reads + 2&times;Edits)</h2>
      <table class="w-full text-xs text-left">
        <thead><tr class="text-slate-400 border-b border-white/10"><th class="py-2">File</th><th>Project</th><th>Score</th><th>R/E</th><th>Sessions</th></tr></thead>
        <tbody id="hotspotBody"></tbody>
      </table>
    </section>
  </div>

  <!-- Per-Project Table -->
  <section class="bg-slate-900/70 border border-white/10 rounded-2xl p-5 overflow-x-auto">
    <h2 class="text-sm font-bold text-white mb-3">Per-Project Breakdown &amp; Work Style</h2>
    <table class="w-full text-xs text-left">
      <thead><tr class="text-slate-400 border-b border-white/10"><th class="py-2">Project</th><th>Sessions</th><th>Prompts</th><th>Turns</th><th>Autonomy</th><th>Cache Hit</th><th>Verified</th><th>Work Style</th></tr></thead>
      <tbody id="projBody"></tbody>
    </table>
  </section>
</div>

<script>
let chartInst = null;
let allProjectsLoaded = false;

async function loadReport() {
  const proj = document.getElementById('projSelect').value;
  const days = document.getElementById('daysSelect').value;
  const params = new URLSearchParams();
  if (proj) params.set('project', proj);
  if (days) params.set('days', days);
  document.getElementById('csvLink').href = '/api/trends.csv?' + params.toString();

  const res = await fetch('/api/report?' + params.toString());
  const data = await res.json();

  if (!allProjectsLoaded && !proj) {
    const sel = document.getElementById('projSelect');
    (data.projects || []).forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.project;
      opt.textContent = `${p.project} (${p.conversations})`;
      sel.appendChild(opt);
    });
    allProjectsLoaded = true;
  }

  const ws = data.work_style || {};
  const tok = data.tokens || {};
  const kpis = [
    ['Work Style', ws.archetype || '-', 'text-indigo-300 text-sm'],
    ['Conversations', data.conversations_count, 'text-sky-400 text-2xl'],
    ['Autonomy Ratio', (ws.autonomy_ratio || 0) + 'x', 'text-emerald-400 text-2xl'],
    ['Cache Hit Rate', (tok.cache_hit_pct || 0) + '%', 'text-cyan-400 text-2xl'],
    ['Read / Edit', ws.read_to_edit_ratio || 0, 'text-amber-400 text-2xl'],
    ['Verified Edits', (ws.verification_rate_pct || 0) + '%', 'text-purple-400 text-2xl'],
  ];
  document.getElementById('kpiGrid').innerHTML = kpis.map(([k, v, cls]) =>
    `<div class="bg-slate-900/80 border border-white/10 rounded-xl p-4"><div class="text-[11px] text-slate-400">${k}</div><div class="font-bold mt-1 ${cls}">${v}</div></div>`
  ).join('');

  document.getElementById('recList').innerHTML = (data.recommendations || []).map(r => `<li>${r}</li>`).join('');
  document.getElementById('hotspotBody').innerHTML = (data.file_hotspots || []).slice(0, 10).map(h =>
    `<tr class="border-b border-white/5"><td class="py-1.5 font-mono text-white">${h.name}</td><td class="text-slate-400">${h.project}</td><td class="text-amber-300 font-bold">${h.hotspot_score}</td><td>${h.reads}/${h.edits}</td><td>${h.sessions}</td></tr>`
  ).join('');
  document.getElementById('projBody').innerHTML = (data.projects || []).map(p =>
    `<tr class="border-b border-white/5"><td class="py-2 font-semibold text-white">${p.project}</td><td>${p.conversations}</td><td>${p.prompts}</td><td>${p.model_turns}</td><td>${p.autonomy_ratio}x</td><td>${p.cache_hit_pct}%</td><td>${p.verified_pct}%</td><td class="text-indigo-300">${p.work_style}</td></tr>`
  ).join('');

  const trends = data.activity_trends || [];
  const ctx = document.getElementById('trendsChart').getContext('2d');
  if (chartInst) chartInst.destroy();
  chartInst = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: trends.map(t => t.date),
      datasets: [
        { label: 'Model Turns', data: trends.map(t => t.turns), backgroundColor: 'rgba(99, 102, 241, 0.7)' },
        { label: 'Prompts', data: trends.map(t => t.prompts), backgroundColor: 'rgba(16, 185, 129, 0.85)' }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false, scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#94a3b8' } } }, plugins: { legend: { labels: { color: '#e2e8f0' } } } }
  });
}

async function runSemantic() {
  const q = document.getElementById('semInput').value.trim();
  if (!q) return;
  const proj = document.getElementById('projSelect').value;
  const params = new URLSearchParams({ q, top_k: '8' });
  if (proj) params.set('project', proj);
  document.getElementById('semResults').innerHTML = '<div class="text-slate-400">Searching vector index...</div>';
  const res = await fetch('/api/semantic?' + params.toString());
  const data = await res.json();
  document.getElementById('ragMeta').textContent = `${data.backend} · ${data.chunks} chunks`;
  if (!data.hits || !data.hits.length) {
    document.getElementById('semResults').innerHTML = '<div class="text-slate-500">No semantic matches found.</div>';
    return;
  }
  document.getElementById('semResults').innerHTML = data.hits.map(h =>
    `<div class="bg-slate-950/90 border border-white/10 rounded-lg p-3">
      <div class="flex justify-between text-[11px] text-indigo-300 font-mono mb-1">
        <span>[${h.project}] ${h.conversation_id.slice(0, 10)} #${h.step_index} (${h.role})</span>
        <span class="text-emerald-400 font-bold">cosine ${h.score.toFixed(3)}</span>
      </div>
      <div class="text-slate-300">${h.snippet}</div>
    </div>`
  ).join('');
}

document.getElementById('projSelect').addEventListener('change', loadReport);
document.getElementById('daysSelect').addEventListener('change', loadReport);
document.getElementById('semBtn').addEventListener('click', runSemantic);
document.getElementById('semInput').addEventListener('keydown', e => { if (e.key === 'Enter') runSemantic(); });
loadReport();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=DASHBOARD_HTML)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interactive Antigravity Insights dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
