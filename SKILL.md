---
name: antigravity-insights
description: RAG-powered semantic search, vector embeddings, file hotspots, work-style profiling, per-project analytics, activity trends export, and an interactive local web dashboard for Google Antigravity conversation transcripts (`brain/*/.system_generated/logs/transcript.jsonl`). Use when the user asks for session insights, semantic search over past solutions, file hotspots, work-style analysis, or launching the insights dashboard.
---

# Antigravity Insights

A powerful local-first utility designed to unlock the hidden value in your **Google Antigravity** development history by automatically processing full-history and project-specific conversation logs (`~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl`).

By leveraging **RAG-powered semantic search and dense vector embeddings** (`sentence-transformers` when installed, or `scikit-learn` TF-IDF + TruncatedSVD LSA dense vectors in NumPy), it allows developers to find past solutions by meaning rather than just exact keywords, while generating automated reports on tool usage, **file hotspots**, **work-style profiles**, wasteful patterns, and **activity trends** — viewable in the **interactive local web dashboard** (`FastAPI` + Chart.js) or exported as JSON/CSV/HTML.

## Commands

```powershell
# 1. Full-history + per-project analytics, file hotspots & work-style profile
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py"

# 2. RAG Semantic Search by meaning (builds/uses persistent vector index)
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\semantic_rag.py" "how we fixed TWS quote timeout"

# 3. Project-scoped analysis + CSV activity trends export + standalone HTML
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py" --project "Trading floor" --export-csv .\trends.csv --html .\insights.html

# 4. Launch the interactive local Web Dashboard (live RAG search + charts)
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\dashboard_server.py" --port 8765
```
