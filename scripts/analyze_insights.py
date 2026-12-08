"""Antigravity Insights Analyzer: parses local Antigravity `transcript.jsonl` logs
under `~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl`
to extract session analytics, token/cache efficiency, model usage, tool errors,
and semantic/keyword search across past conversations.
"""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_BRAIN_ROOT = Path.home() / ".gemini" / "antigravity" / "brain"


def parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def find_transcripts(brain_root: Path, conversation_id: Optional[str] = None) -> List[Path]:
    if not brain_root.exists():
        return []
    if conversation_id:
        candidate = brain_root / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"
        return [candidate] if candidate.exists() else []
    return sorted(brain_root.glob("*/.system_generated/logs/transcript.jsonl"))


def extract_tool_name(tc: Any) -> str:
    if isinstance(tc, dict):
        return str(
            tc.get("name")
            or tc.get("toolName")
            or tc.get("tool")
            or (tc.get("function") or {}).get("name")
            or "unknown_tool"
        )
    return str(tc or "unknown_tool")


def analyze_transcripts(
    brain_root: Path = DEFAULT_BRAIN_ROOT,
    days: Optional[int] = None,
    conversation_id: Optional[str] = None,
    query: Optional[str] = None,
) -> Dict[str, Any]:
    files = find_transcripts(brain_root, conversation_id=conversation_id)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    q_lower = query.strip().lower() if query else None

    conversations: List[Dict[str, Any]] = []
    model_counts: Counter[str] = Counter()
    model_tokens: defaultdict[str, Counter[str]] = defaultdict(Counter)
    tool_counts: Counter[str] = Counter()
    error_patterns: Counter[str] = Counter()
    query_hits: List[Dict[str, Any]] = []

    total_input = 0
    total_cache_read = 0
    total_output = 0
    total_prompts = 0
    total_model_turns = 0
    total_errors = 0

    for path in files:
        conv_id = path.parents[2].name
        conv_prompts = 0
        conv_turns = 0
        conv_errors = 0
        conv_in = 0
        conv_cache = 0
        conv_out = 0
        first_ts: Optional[datetime] = None
        last_ts: Optional[datetime] = None
        first_prompt = ""

        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue

                    dt = parse_iso(rec.get("created_at"))
                    if cutoff and dt and dt < cutoff:
                        continue
                    if dt:
                        if first_ts is None or dt < first_ts:
                            first_ts = dt
                        if last_ts is None or dt > last_ts:
                            last_ts = dt

                    rec_type = str(rec.get("type") or "")
                    source = str(rec.get("source") or "")
                    status = str(rec.get("status") or "")
                    content = str(rec.get("content") or "")

                    if rec_type == "USER_INPUT" and source == "USER_EXPLICIT":
                        conv_prompts += 1
                        total_prompts += 1
                        clean_q = content.replace("<USER_REQUEST>", "").replace("</USER_REQUEST>", "").strip()
                        if not first_prompt and clean_q:
                            first_prompt = clean_q.splitlines()[0][:100]

                    if rec_type == "PLANNER_RESPONSE":
                        conv_turns += 1
                        total_model_turns += 1
                        model = str(rec.get("model") or "unknown")
                        in_t = int(rec.get("input_tokens") or 0)
                        ca_t = int(rec.get("cache_read_tokens") or 0)
                        out_t = int(rec.get("output_tokens") or 0)
                        conv_in += in_t
                        conv_cache += ca_t
                        conv_out += out_t
                        total_input += in_t
                        total_cache_read += ca_t
                        total_output += out_t
                        model_counts[model] += 1
                        model_tokens[model]["input"] += in_t
                        model_tokens[model]["cache_read"] += ca_t
                        model_tokens[model]["output"] += out_t

                        for tc in rec.get("tool_calls") or []:
                            tool_counts[extract_tool_name(tc)] += 1

                    # Friction / Error detection
                    is_err = status not in ("DONE", "RUNNING", "") or (
                        rec_type == "GENERIC"
                        and (
                            "Command exited with code 1" in content
                            or "Traceback (most recent call last)" in content
                            or "Error:" in content
                        )
                    )
                    if is_err:
                        conv_errors += 1
                        total_errors += 1
                        snippet = content.splitlines()[0][:80] if content else status
                        error_patterns[snippet] += 1

                    if q_lower and q_lower in content.lower():
                        if len(query_hits) < 30:
                            query_hits.append(
                                {
                                    "conversation_id": conv_id,
                                    "step_index": rec.get("step_index"),
                                    "created_at": rec.get("created_at"),
                                    "type": rec_type,
                                    "snippet": content[:220].replace("\n", " "),
                                }
                            )
        except Exception:
            continue

        if conv_prompts == 0 and conv_turns == 0:
            continue

        conversations.append(
            {
                "conversation_id": conv_id,
                "first_at": first_ts.isoformat() if first_ts else None,
                "last_at": last_ts.isoformat() if last_ts else None,
                "prompts": conv_prompts,
                "model_turns": conv_turns,
                "errors": conv_errors,
                "input_tokens": conv_in,
                "cache_read_tokens": conv_cache,
                "output_tokens": conv_out,
                "first_prompt": first_prompt,
            }
        )

    conversations.sort(key=lambda c: c.get("last_at") or "", reverse=True)
    denom = total_input + total_cache_read
    cache_hit_pct = round((total_cache_read / denom) * 100.0, 2) if denom > 0 else 0.0

    return {
        "brain_root": str(brain_root),
        "days_filter": days,
        "conversations_count": len(conversations),
        "total_prompts": total_prompts,
        "total_model_turns": total_model_turns,
        "total_errors": total_errors,
        "tokens": {
            "uncached_input": total_input,
            "cache_read": total_cache_read,
            "output": total_output,
            "cache_hit_pct": cache_hit_pct,
        },
        "models": {
            m: {
                "turns": model_counts[m],
                "uncached_input": model_tokens[m]["input"],
                "cache_read": model_tokens[m]["cache_read"],
                "output": model_tokens[m]["output"],
            }
            for m, _ in model_counts.most_common()
        },
        "top_tools": tool_counts.most_common(15),
        "top_error_snippets": error_patterns.most_common(10),
        "conversations": conversations[:25],
        "query_hits": query_hits,
    }


def render_html(report: Dict[str, Any], out_path: Path) -> None:
    tok = report["tokens"]
    model_rows = "".join(
        f"<tr><td>{html.escape(m)}</td><td>{d['turns']}</td><td>{d['uncached_input']:,}</td><td>{d['cache_read']:,}</td><td>{d['output']:,}</td></tr>"
        for m, d in report["models"].items()
    )
    tool_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{cnt}</td></tr>" for name, cnt in report["top_tools"]
    )
    conv_rows = "".join(
        f"<tr><td><code>{html.escape(c['conversation_id'][:12])}</code></td><td>{c['prompts']}</td><td>{c['model_turns']}</td><td>{c['errors']}</td><td>{c['output_tokens']:,}</td><td>{html.escape(c['first_prompt'])}</td></tr>"
        for c in report["conversations"]
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Antigravity Insights Report</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#0b0f17;color:#e2e8f0;margin:24px;}}
h1,h2{{color:#fff;}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:24px;}}
.card{{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:14px;}}
.val{{font-size:1.5rem;font-weight:700;color:#60a5fa;}}
table{{width:100%;border-collapse:collapse;margin-bottom:24px;background:#111827;border-radius:10px;overflow:hidden;}}
th,td{{padding:10px 12px;border-bottom:1px solid #1f2937;text-align:left;font-size:0.9rem;}}
th{{background:#1e293b;color:#cbd5e1;}}
</style>
</head>
<body>
<h1>Antigravity Insights</h1>
<div class="grid">
  <div class="card"><div>Conversations</div><div class="val">{report['conversations_count']}</div></div>
  <div class="card"><div>User Prompts</div><div class="val">{report['total_prompts']}</div></div>
  <div class="card"><div>Model Turns</div><div class="val">{report['total_model_turns']}</div></div>
  <div class="card"><div>Cache Hit Rate</div><div class="val">{tok['cache_hit_pct']}%</div></div>
  <div class="card"><div>Output Tokens</div><div class="val">{tok['output']:,}</div></div>
  <div class="card"><div>Friction / Errors</div><div class="val">{report['total_errors']}</div></div>
</div>
<h2>Model Distribution</h2>
<table><tr><th>Model</th><th>Turns</th><th>Uncached Input</th><th>Cache Read</th><th>Output</th></tr>{model_rows}</table>
<h2>Top Tools</h2>
<table><tr><th>Tool</th><th>Calls</th></tr>{tool_rows}</table>
<h2>Recent Conversations</h2>
<table><tr><th>ID</th><th>Prompts</th><th>Turns</th><th>Errors</th><th>Output Tokens</th><th>First Prompt</th></tr>{conv_rows}</table>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze local Antigravity conversation transcripts.")
    parser.add_argument("--brain-root", type=Path, default=DEFAULT_BRAIN_ROOT)
    parser.add_argument("--days", type=int, default=None, help="Only include steps from the last N days.")
    parser.add_argument("--conversation", type=str, default=None, help="Filter to a single conversation ID.")
    parser.add_argument("--query", type=str, default=None, help="Search transcript contents by keyword.")
    parser.add_argument("--html", type=Path, default=None, help="Optional HTML dashboard output path.")
    parser.add_argument("--json", action="store_true", help="Print full JSON output.")
    args = parser.parse_args()

    report = analyze_transcripts(
        brain_root=args.brain_root,
        days=args.days,
        conversation_id=args.conversation,
        query=args.query,
    )
    if args.html:
        render_html(report, args.html)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    tok = report["tokens"]
    print(f"Antigravity Insights ({report['brain_root']})")
    print(
        f"Conversations: {report['conversations_count']} | Prompts: {report['total_prompts']} | "
        f"Model Turns: {report['total_model_turns']} | Friction/Errors: {report['total_errors']}"
    )
    print(
        f"Tokens -> Uncached Input: {tok['uncached_input']:,} | Cache Read: {tok['cache_read']:,} "
        f"({tok['cache_hit_pct']}% hit) | Output: {tok['output']:,}"
    )
    if report["models"]:
        print("\nModels:")
        for m, d in report["models"].items():
            print(f"  - {m}: {d['turns']} turns, out={d['output']:,}, cache_hit_in={d['cache_read']:,}")
    if report["top_tools"]:
        print("\nTop Tools:")
        for name, cnt in report["top_tools"][:8]:
            print(f"  - {name}: {cnt}")
    if report["query_hits"]:
        print(f"\nQuery Matches for {args.query!r}: {len(report['query_hits'])}")
        for hit in report["query_hits"][:10]:
            print(f"  - [{hit['conversation_id'][:8]} #{hit['step_index']}] {hit['snippet']}")


if __name__ == "__main__":
    main()
