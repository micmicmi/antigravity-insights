# antigravity-insights

An open **Agent Skill** and local Python CLI analyzer for **Google Antigravity** conversation transcripts (`~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl`).

Extracts session analytics, token & cache efficiency, model distribution, tool usage, recurring errors/friction patterns, cross-session keyword search, and an optional standalone HTML dashboard — with zero external dependencies (Python 3.10+ standard library only).

---

## Features

- **Activity Overview:** Total conversations, explicit user prompts, model turns, and friction/error events.
- **Token & Cache Efficiency:** Uncached input tokens, `cache_read_tokens`, cache hit rate (`%`), and output tokens.
- **Model Breakdown:** Turns and token volume per model (e.g., `gemini-4-hydrogen-high`, `medium`, `flash`).
- **Full-History & Per-Project Breakdown:** Scans all local conversations by default (no 7-day cap) and groups sessions, tokens, autonomy, and verification rates by detected project (`--project <name>`).
- **Work-Style Profiling:** Computes Autonomy Ratio (`turns/prompt`), Read/Edit Ratio, Implementation Verification Rate, Structured Planning Rate, Peak Hours, and Session Depth distribution.
- **Tool Usage & Friction Detection:** Top called tools, recurring error snippets, and consecutive error streaks.
- **Wasteful Practice Detection:** Flags redundant file reads (`>=3x` without edits), heavy-model usage on trivial turns, and low cache-hit sessions (`<75%`).
- **Efficiency Recommendations:** Concrete, data-driven action items in CLI, JSON, and HTML outputs.
- **Cross-Session Search (`--query`):** Search past prompts and outputs across all local Antigravity sessions.
- **HTML Dashboard Export (`--html`):** Self-contained dark-mode report.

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

Or into any project's `.agents/skills/antigravity-insights/`.

---

## Usage

```bash
# Full summary across ALL history + per-project breakdown & work-style profile
python scripts/analyze_insights.py

# Filter by project and export an HTML dashboard
python scripts/analyze_insights.py --project "Trading floor" --html ./antigravity_insights.html

# Optional time window (e.g. last 30 days)
python scripts/analyze_insights.py --days 30

# Inspect a single conversation as JSON
python scripts/analyze_insights.py --conversation "<conversation-id>" --json

# Search past conversations by keyword
python scripts/analyze_insights.py --query "orb-vwap-5m-v3"
```

---

## Repository Structure

```text
antigravity-insights/
├── SKILL.md                      # Agent Skill definition (Agent Skills standard)
├── scripts/
│   └── analyze_insights.py       # Zero-dependency Python transcript analyzer
├── README.md
└── .gitignore
```

## License

MIT
