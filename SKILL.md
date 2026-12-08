---
name: antigravity-insights
description: Analyze local Antigravity conversation transcripts (`brain/*/.system_generated/logs/transcript.jsonl`) for token/cache efficiency, model distribution, tool usage, recurring friction/errors, and cross-session keyword search, with optional HTML dashboard export. Use when the user asks for session insights, conversation analytics, friction analysis, or searching past Antigravity work.
---

# Antigravity Insights

A local-first utility designed to unlock the hidden value in your **Google Antigravity** development history by automatically processing full-history and project-specific conversation logs stored in:
`~/.gemini/antigravity/brain/<conversation-id>/.system_generated/logs/transcript.jsonl`

Using fast cross-session search (`--query`) and deterministic analytics, it helps retrieve past solutions while generating automated reports on tool usage, file hotspots (redundant reads), token & cache efficiency, work-style profiles, and recurring error patterns — with CLI, structured JSON (`--json`), and self-contained HTML dashboard (`--html`) outputs and zero external dependencies.

## When to Use This Skill

- User asks for **"insights"**, **"session summary"**, **"productivity / tool usage analytics"**, or **"friction / recurring errors"** across Antigravity conversations.
- User wants to **search past Antigravity conversations** for a topic, bug, or command (`--query`).
- User wants an **HTML report** summarizing token usage, cache hit rates, models used, and active conversations.

## How to Run

Run the bundled Python analyzer script (`scripts/analyze_insights.py` relative to this skill directory):

```powershell
# Full summary across ALL history + per-project & work-style profile
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py"

# Filter by project name and export an HTML dashboard
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py" --project "Trading floor" --html ".\antigravity_insights.html"

# Optional time window (e.g. last 30 days)
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py" --days 30

# Analyze a specific conversation ID as JSON
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py" --conversation "<conversation-id>" --json

# Search past conversations by keyword
python "C:\Users\מיכל\.agents\skills\antigravity-insights\scripts\analyze_insights.py" --query "orb-vwap-5m-v3"
```

## What It Reports

1. **Activity Overview:** Conversations count, explicit user prompts, model turns, and friction/error events.
2. **Token & Cache Efficiency:** Uncached input tokens, `cache_read_tokens`, cache hit percentage, and output tokens.
3. **Model Breakdown:** Turns and token volume per model (e.g., `gemini-4-hydrogen-high`, `medium`, `flash`).
4. **Tool Usage & Friction:** Most-called tools and recurring error/exit-code-1 snippets.
5. **Cross-Session Search (`--query`):** Matching conversation IDs, step indices, timestamps, and snippets (use `transcript_full.jsonl` when inspecting truncated fields).
