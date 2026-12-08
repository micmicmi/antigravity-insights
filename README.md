# antigravity-insights

A powerful local-first utility designed to unlock the hidden value in your **Google Antigravity** development history by automatically processing full-history and project-specific conversation logs (`~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl`).

By leveraging **RAG-powered semantic search and dense vector embeddings** (`sentence-transformers` when available, with automatic local `scikit-learn` TF-IDF + TruncatedSVD LSA dense vectors in NumPy), it allows developers to find past solutions by meaning rather than just keywords, while generating automated reports on tool usage, **file hotspots**, **work-style profiles**, wasteful patterns, and **activity trends**. Whether you want to visualize your progress via the **interactive local web dashboard** (`FastAPI` + Chart.js) or export activity trends as CSV/JSON/HTML for reporting, this skill transforms raw conversation data into actionable intelligence for your workflow.

---

## Features

- **RAG Semantic Search & Vector Embeddings (`scripts/semantic_rag.py`):** Persists dense vector embeddings locally (`~/.gemini/antigravity/.insights_rag/`) for sub-second cosine-similarity retrieval across all past conversations and projects.
- **Full-History & Per-Project Breakdown (`scripts/analyze_insights.py`):** Scans all local conversations by default (no 7-day cap) and groups sessions, tokens, autonomy, cache hit rates, and verification discipline by project (`--project <name>`).
- **Work-Style Profiling:** Computes Autonomy Ratio (`turns/prompt`), Read/Edit Ratio, Implementation Verification Rate, Structured Planning Rate, Peak Local Hours, and Session Depth distribution.
- **File Hotspots & Wasteful Patterns:** Ranks high-churn files (`reads + 2*edits`), flags redundant file reads (`>=3x` without edits), heavy-model usage on trivial turns, consecutive error streaks, and low cache-hit sessions (`<75%`).
- **Interactive Local Dashboard (`scripts/dashboard_server.py`):** Live FastAPI + Chart.js dark-mode web app (`http://127.0.0.1:8765`) with real-time semantic RAG search, project/day filters, daily activity trend charts, file hotspots, and one-click CSV export.

---

## Installation

### Option 1: Skills CLI (`npx skills`)
```bash
npx skills add micmicmi/antigravity-insights -g -y
```

### Option 2: Manual Install
Copy this folder into your global Antigravity skills directory:
- **Windows:** `C:\Users\<USER>\.agents\skills\antigravity-insights\`
- **macOS / Linux:** `~/.agents/skills/antigravity-insights/`

### Requirements
- Python 3.10+ (`analyze_insights.py` core works with stdlib only)
- For RAG vector search: `numpy`, `scikit-learn` (optional: `sentence-transformers` for neural embeddings)
- For interactive web dashboard: `fastapi`, `uvicorn`

---

## Usage

```bash
# Full-history analytics, per-project breakdown, file hotspots & work-style profile
python scripts/analyze_insights.py

# RAG semantic search by meaning (auto-builds persistent vector index)
python scripts/semantic_rag.py "why did stop loss exit too early"

# Project-scoped report + CSV activity trends export + standalone HTML
python scripts/analyze_insights.py --project "Trading floor" --export-csv trends.csv --html insights.html

# Launch the interactive local Web Dashboard (http://127.0.0.1:8765)
python scripts/dashboard_server.py --port 8765
```

---

## Repository Structure

```text
antigravity-insights/
├── SKILL.md                      # Agent Skill definition (Agent Skills standard)
├── scripts/
│   ├── analyze_insights.py       # Full-history, per-project, hotspots & work-style analyzer
│   ├── semantic_rag.py           # Local RAG vector embeddings & cosine similarity search
│   └── dashboard_server.py       # Interactive FastAPI + Chart.js web dashboard
├── README.md
└── .gitignore
```

## License

MIT
