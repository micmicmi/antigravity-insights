"""Antigravity Insights Analyzer: parses local Antigravity `transcript.jsonl` logs
under `~/.gemini/antigravity/brain/*/.system_generated/logs/transcript.jsonl`
to extract full-history & per-project analytics, work-style profiling,
token/cache efficiency, model usage, tool usage, wasteful anti-patterns,
and actionable efficiency recommendations.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_BRAIN_ROOT = Path.home() / ".gemini" / "antigravity" / "brain"

CONTAINER_DIRS = {"development", "projects", "repos", "workspace", "workspaces", "src", "code", "ai engineering course"}
NON_PROJECT_DIRS = {".gemini", ".agents", "appdata", "users", "windows", "program files", "temp", "tmp"}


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


def _clean_arg_str(val: Any) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s


def infer_project_from_paths(paths: List[str], fallback_text: str = "") -> str:
    """Infer a clean project name from file paths touched in the conversation."""
    candidates: Counter[str] = Counter()
    all_texts = list(paths)
    if fallback_text:
        all_texts.append(fallback_text[:12000])

    for text in all_texts:
        norm = text.replace("\\", "/")
        # Match Windows drive or Unix home project roots
        for m in re.finditer(r"(?:[a-zA-Z]:/|~/|/(?:Users|home)/[^/]+/)([^\r\n\"'<>|`]+)", norm):
            parts = [p.strip() for p in m.group(1).split("/") if p.strip()]
            if not parts:
                continue
            # Skip system/internal Antigravity directories
            if any(p.lower() in NON_PROJECT_DIRS for p in parts[:2]):
                continue
            # Walk past generic root folders (e.g., `michal hardisk/development/AI Engineering Course/Trading floor`)
            idx = 0
            while idx < len(parts) - 1 and (
                "hardisk" in parts[idx].lower() or parts[idx].lower() in CONTAINER_DIRS
            ):
                idx += 1
            proj = parts[idx]
            # Clean trailing PowerShell/arg fragments or literal escape artifacts
            proj = re.split(r"[;,\s]{2,}|\\", proj)[0].strip()
            if (
                proj
                and len(proj) >= 3
                and not proj.startswith(".")
                and "%" not in proj
                and "." not in proj[-5:]
            ):
                candidates[proj] += 1

    if candidates:
        return candidates.most_common(1)[0][0]
    return "Global / General"


def classify_work_style(
    prompts: int,
    turns: int,
    reads: int,
    edits: int,
    tests_verified: int,
    impl_sessions: int,
) -> str:
    autonomy = turns / max(1, prompts)
    if impl_sessions > 0 and (tests_verified / max(1, impl_sessions)) >= 0.5 and autonomy >= 6.0:
        return "Autonomous Test-Verified Builder"
    if edits > reads and autonomy >= 5.0:
        return "Rapid Implementation & Iteration"
    if reads > max(1, edits) * 2:
        return "Deep Audit & Research"
    if autonomy < 4.0:
        return "Interactive Co-Piloting"
    return "Balanced Engineering"


def build_recommendations(
    cache_hit_pct: float,
    low_cache_convs: List[Dict[str, Any]],
    repeated_reads: List[Dict[str, Any]],
    heavy_simple_turns: int,
    total_turns: int,
    error_streaks: int,
    top_errors: List[tuple[str, int]],
    impl_sessions: int,
    verified_sessions: int,
) -> List[str]:
    recs: List[str] = []
    if repeated_reads:
        top = repeated_reads[0]
        recs.append(
            f"Eliminate redundant file reads: {len(repeated_reads)} file-session pairs were read 3+ times without edits "
            f"(e.g., `{Path(top['path']).name}` read {top['reads']}x in `{top['conversation_id'][:8]}`). "
            "Use targeted `StartLine`/`EndLine` ranges or `rg`/`Select-String` first."
        )
    if heavy_simple_turns > 10 and total_turns > 0:
        pct = round(heavy_simple_turns / total_turns * 100, 1)
        recs.append(
            f"Optimize model routing: {heavy_simple_turns} turns ({pct}%) used a `high` model for <=1 tool call & <250 output tokens. "
            "Switch routine edits/lookups to `medium`/`flash` or delegate bulk reads to a `flash` subagent."
        )
    if low_cache_convs or cache_hit_pct < 85.0:
        recs.append(
            f"Improve prompt cache efficiency (overall {cache_hit_pct}% hit; {len(low_cache_convs)} conversations <75%): "
            "use `/compact` on long sessions instead of restarting cold, and avoid changing system instructions mid-task."
        )
    if error_streaks > 0 or top_errors:
        recs.append(
            f"Reduce retry loops ({error_streaks} consecutive error streaks detected): inspect parameters/paths before retrying "
            "failing commands or `edit_file` targets."
        )
    if impl_sessions >= 5 and (verified_sessions / impl_sessions) < 0.65:
        pct_v = round(verified_sessions / impl_sessions * 100, 1)
        recs.append(
            f"Increase automated verification: only {verified_sessions}/{impl_sessions} ({pct_v}%) of edit sessions ran tests/builds afterwards."
        )
    if not recs:
        recs.append("Workflow efficiency looks healthy: high cache hit rate, minimal redundant reads, and low retry friction.")
    return recs


def analyze_transcripts(
    brain_root: Path = DEFAULT_BRAIN_ROOT,
    days: Optional[int] = None,
    conversation_id: Optional[str] = None,
    project_filter: Optional[str] = None,
    query: Optional[str] = None,
) -> Dict[str, Any]:
    files = find_transcripts(brain_root, conversation_id=conversation_id)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    q_lower = query.strip().lower() if query else None
    proj_filter_lower = project_filter.strip().lower() if project_filter else None

    conversations: List[Dict[str, Any]] = []
    model_counts: Counter[str] = Counter()
    model_tokens: defaultdict[str, Counter[str]] = defaultdict(Counter)
    tool_counts: Counter[str] = Counter()
    error_patterns: Counter[str] = Counter()
    query_hits: List[Dict[str, Any]] = []

    repeated_reads_list: List[Dict[str, Any]] = []
    low_cache_convs: List[Dict[str, Any]] = []
    heavy_simple_turns = 0
    error_streaks = 0

    total_input = 0
    total_cache_read = 0
    total_output = 0
    total_prompts = 0
    total_model_turns = 0
    total_errors = 0

    # Work-style global counters
    total_prompt_chars = 0
    total_reads = 0
    total_edits = 0
    impl_sessions = 0
    verified_sessions = 0
    planned_sessions = 0
    subagent_sessions = 0
    compact_sessions = 0
    hour_histogram: Counter[int] = Counter()
    depth_buckets: Counter[str] = Counter()
    earliest_dt: Optional[datetime] = None
    latest_dt: Optional[datetime] = None

    # Per-project aggregator
    proj_stats: Dict[str, Dict[str, Any]] = {}
    # File hotspots & daily activity trends
    file_hotspots_map: Dict[str, Dict[str, Any]] = {}
    daily_trends: Dict[str, Dict[str, int]] = {}

    for path in files:
        conv_id = path.parents[2].name
        conv_prompts = 0
        conv_turns = 0
        conv_errors = 0
        conv_in = 0
        conv_cache = 0
        conv_out = 0
        conv_prompt_chars = 0
        conv_reads = 0
        conv_edits = 0
        conv_verified = False
        conv_planned = False
        conv_subagent = False
        conv_compact = False
        first_ts: Optional[datetime] = None
        last_ts: Optional[datetime] = None
        first_prompt = ""
        touched_paths: List[str] = []
        prompt_text_sample = ""

        conv_models: Counter[str] = Counter()
        conv_tools: Counter[str] = Counter()
        conv_errors_list: Counter[str] = Counter()
        conv_query_hits: List[Dict[str, Any]] = []
        conv_heavy_simple = 0
        conv_error_streaks = 0
        conv_hours: Counter[int] = Counter()

        reads_since_edit: Counter[str] = Counter()
        max_reads_without_edit: Counter[str] = Counter()
        conv_file_ops: Dict[str, Counter[str]] = defaultdict(Counter)
        conv_daily: Dict[str, Counter[str]] = defaultdict(Counter)
        consecutive_errors = 0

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
                        if dt:
                            conv_daily[dt.astimezone().date().isoformat()]["prompts"] += 1
                        clean_q = content.replace("<USER_REQUEST>", "").replace("</USER_REQUEST>", "").strip()
                        conv_prompt_chars += len(clean_q)
                        if "/compact" in clean_q.lower():
                            conv_compact = True
                        if dt:
                            conv_hours[dt.astimezone().hour] += 1
                        if len(prompt_text_sample) < 4000:
                            prompt_text_sample += "\n" + clean_q[:500]
                        if not first_prompt and clean_q:
                            first_prompt = clean_q.splitlines()[0][:100]

                    if rec_type == "PLANNER_RESPONSE":
                        conv_turns += 1
                        model = str(rec.get("model") or "unknown")
                        in_t = int(rec.get("input_tokens") or 0)
                        ca_t = int(rec.get("cache_read_tokens") or 0)
                        out_t = int(rec.get("output_tokens") or 0)
                        conv_in += in_t
                        conv_cache += ca_t
                        conv_out += out_t
                        if dt:
                            day_k = dt.astimezone().date().isoformat()
                            conv_daily[day_k]["turns"] += 1
                            conv_daily[day_k]["output_tokens"] += out_t
                        conv_models[model] += 1
                        model_tokens[model]["input"] += in_t
                        model_tokens[model]["cache_read"] += ca_t
                        model_tokens[model]["output"] += out_t

                        tcs = rec.get("tool_calls") or []
                        if "high" in model.lower() and len(tcs) <= 1 and out_t < 250:
                            conv_heavy_simple += 1

                        for tc in tcs:
                            tname = extract_tool_name(tc)
                            conv_tools[tname] += 1
                            if tname in ("update_steps", "update_focus"):
                                conv_planned = True
                            if tname == "invoke_subagent":
                                conv_subagent = True
                            args = tc.get("args") if isinstance(tc, dict) else {}
                            if isinstance(args, dict):
                                fpath = _clean_arg_str(args.get("Path"))
                                cmd = _clean_arg_str(args.get("CommandLine"))
                                if cmd:
                                    touched_paths.append(cmd)
                                    if any(k in cmd.lower() for k in ("pytest", "unittest", "npm test", "npm run build", "tsc", "eslint")):
                                        conv_verified = True
                                if fpath:
                                    touched_paths.append(fpath)
                                    if tname == "read_file":
                                        conv_reads += 1
                                        conv_file_ops[fpath]["reads"] += 1
                                        reads_since_edit[fpath] += 1
                                        if reads_since_edit[fpath] > max_reads_without_edit[fpath]:
                                            max_reads_without_edit[fpath] = reads_since_edit[fpath]
                                    elif tname in ("edit_file", "write_file"):
                                        conv_edits += 1
                                        conv_file_ops[fpath]["edits"] += 1
                                        reads_since_edit[fpath] = 0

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
                        consecutive_errors += 1
                        if consecutive_errors == 2:
                            conv_error_streaks += 1
                        snippet = content.splitlines()[0][:80] if content else status
                        conv_errors_list[snippet] += 1
                    elif rec_type == "GENERIC":
                        consecutive_errors = 0

                    if q_lower and q_lower in content.lower() and len(conv_query_hits) < 10:
                        conv_query_hits.append(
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

        project = infer_project_from_paths(touched_paths, fallback_text=prompt_text_sample)
        if proj_filter_lower and proj_filter_lower not in project.lower():
            continue

        # Commit file hotspots & daily trends
        for fpath, ops in conv_file_ops.items():
            fh_rec = file_hotspots_map.setdefault(
                fpath, {"path": fpath, "name": Path(fpath).name, "project": project, "reads": 0, "edits": 0, "sessions": 0}
            )
            fh_rec["reads"] += ops["reads"]
            fh_rec["edits"] += ops["edits"]
            fh_rec["sessions"] += 1
        for day_k, dops in conv_daily.items():
            dt_rec = daily_trends.setdefault(day_k, {"date": day_k, "prompts": 0, "turns": 0, "output_tokens": 0})
            dt_rec["prompts"] += dops["prompts"]
            dt_rec["turns"] += dops["turns"]
            dt_rec["output_tokens"] += dops["output_tokens"]

        # Commit conversation into global & project totals
        total_prompts += conv_prompts
        total_model_turns += conv_turns
        total_errors += conv_errors
        total_input += conv_in
        total_cache_read += conv_cache
        total_output += conv_out
        total_prompt_chars += conv_prompt_chars
        total_reads += conv_reads
        total_edits += conv_edits
        heavy_simple_turns += conv_heavy_simple
        error_streaks += conv_error_streaks
        model_counts.update(conv_models)
        tool_counts.update(conv_tools)
        error_patterns.update(conv_errors_list)
        hour_histogram.update(conv_hours)
        query_hits.extend(conv_query_hits)

        if conv_edits > 0:
            impl_sessions += 1
            if conv_verified:
                verified_sessions += 1
        if conv_planned:
            planned_sessions += 1
        if conv_subagent:
            subagent_sessions += 1
        if conv_compact:
            compact_sessions += 1

        if conv_turns <= 4:
            depth_buckets["Quick (1-4 turns)"] += 1
        elif conv_turns <= 20:
            depth_buckets["Medium (5-20 turns)"] += 1
        else:
            depth_buckets["Deep (21+ turns)"] += 1

        if first_ts and (earliest_dt is None or first_ts < earliest_dt):
            earliest_dt = first_ts
        if last_ts and (latest_dt is None or last_ts > latest_dt):
            latest_dt = last_ts

        for fpath, cnt in max_reads_without_edit.items():
            if cnt >= 3:
                repeated_reads_list.append({"conversation_id": conv_id, "project": project, "path": fpath, "reads": cnt})

        conv_denom = conv_in + conv_cache
        conv_cache_pct = round((conv_cache / conv_denom) * 100.0, 1) if conv_denom > 0 else 0.0
        if conv_turns >= 5 and conv_cache_pct < 75.0:
            low_cache_convs.append(
                {
                    "conversation_id": conv_id,
                    "project": project,
                    "turns": conv_turns,
                    "cache_hit_pct": conv_cache_pct,
                    "uncached_input": conv_in,
                }
            )

        ps = proj_stats.setdefault(
            project,
            {
                "project": project,
                "conversations": 0,
                "prompts": 0,
                "model_turns": 0,
                "errors": 0,
                "uncached_input": 0,
                "cache_read": 0,
                "output_tokens": 0,
                "reads": 0,
                "edits": 0,
                "impl_sessions": 0,
                "verified_sessions": 0,
                "first_at": None,
                "last_at": None,
                "tools": Counter(),
            },
        )
        ps["conversations"] += 1
        ps["prompts"] += conv_prompts
        ps["model_turns"] += conv_turns
        ps["errors"] += conv_errors
        ps["uncached_input"] += conv_in
        ps["cache_read"] += conv_cache
        ps["output_tokens"] += conv_out
        ps["reads"] += conv_reads
        ps["edits"] += conv_edits
        if conv_edits > 0:
            ps["impl_sessions"] += 1
            if conv_verified:
                ps["verified_sessions"] += 1
        ps["tools"].update(conv_tools)
        if first_ts and (ps["first_at"] is None or first_ts.isoformat() < ps["first_at"]):
            ps["first_at"] = first_ts.isoformat()
        if last_ts and (ps["last_at"] is None or last_ts.isoformat() > ps["last_at"]):
            ps["last_at"] = last_ts.isoformat()

        conversations.append(
            {
                "conversation_id": conv_id,
                "project": project,
                "first_at": first_ts.isoformat() if first_ts else None,
                "last_at": last_ts.isoformat() if last_ts else None,
                "prompts": conv_prompts,
                "model_turns": conv_turns,
                "errors": conv_errors,
                "input_tokens": conv_in,
                "cache_read_tokens": conv_cache,
                "cache_hit_pct": conv_cache_pct,
                "output_tokens": conv_out,
                "first_prompt": first_prompt,
            }
        )

    conversations.sort(key=lambda c: c.get("last_at") or "", reverse=True)
    repeated_reads_list.sort(key=lambda r: r["reads"], reverse=True)

    projects_summary: List[Dict[str, Any]] = []
    for ps in proj_stats.values():
        p_denom = ps["uncached_input"] + ps["cache_read"]
        p_cache_pct = round((ps["cache_read"] / p_denom) * 100.0, 2) if p_denom > 0 else 0.0
        autonomy = round(ps["model_turns"] / max(1, ps["prompts"]), 1)
        style = classify_work_style(
            ps["prompts"], ps["model_turns"], ps["reads"], ps["edits"], ps["verified_sessions"], ps["impl_sessions"]
        )
        projects_summary.append(
            {
                "project": ps["project"],
                "conversations": ps["conversations"],
                "prompts": ps["prompts"],
                "model_turns": ps["model_turns"],
                "autonomy_ratio": autonomy,
                "errors": ps["errors"],
                "cache_hit_pct": p_cache_pct,
                "output_tokens": ps["output_tokens"],
                "reads": ps["reads"],
                "edits": ps["edits"],
                "verified_pct": round(ps["verified_sessions"] / max(1, ps["impl_sessions"]) * 100.0, 1)
                if ps["impl_sessions"]
                else 0.0,
                "work_style": style,
                "top_tools": ps["tools"].most_common(4),
                "first_at": ps["first_at"],
                "last_at": ps["last_at"],
            }
        )
    projects_summary.sort(key=lambda p: p["model_turns"], reverse=True)

    denom = total_input + total_cache_read
    cache_hit_pct = round((total_cache_read / denom) * 100.0, 2) if denom > 0 else 0.0
    top_err_list = error_patterns.most_common(10)

    num_convs = len(conversations)
    peak_hours = [f"{h:02d}:00" for h, _ in hour_histogram.most_common(3)]
    overall_style = classify_work_style(
        total_prompts, total_model_turns, total_reads, total_edits, verified_sessions, impl_sessions
    )
    work_style = {
        "archetype": overall_style,
        "autonomy_ratio": round(total_model_turns / max(1, total_prompts), 1),
        "avg_prompts_per_session": round(total_prompts / max(1, num_convs), 1),
        "avg_prompt_chars": round(total_prompt_chars / max(1, total_prompts)),
        "read_to_edit_ratio": round(total_reads / max(1, total_edits), 2),
        "verification_rate_pct": round(verified_sessions / max(1, impl_sessions) * 100.0, 1) if impl_sessions else 0.0,
        "planning_rate_pct": round(planned_sessions / max(1, num_convs) * 100.0, 1) if num_convs else 0.0,
        "subagent_sessions": subagent_sessions,
        "compact_sessions": compact_sessions,
        "peak_hours_local": peak_hours,
        "session_depth": dict(depth_buckets),
    }

    recommendations = build_recommendations(
        cache_hit_pct=cache_hit_pct,
        low_cache_convs=low_cache_convs,
        repeated_reads=repeated_reads_list,
        heavy_simple_turns=heavy_simple_turns,
        total_turns=total_model_turns,
        error_streaks=error_streaks,
        top_errors=top_err_list,
        impl_sessions=impl_sessions,
        verified_sessions=verified_sessions,
    )

    file_hotspots = sorted(
        [
            dict(rec, hotspot_score=rec["reads"] + rec["edits"] * 2)
            for rec in file_hotspots_map.values()
        ],
        key=lambda r: r["hotspot_score"],
        reverse=True,
    )[:25]
    activity_trends = [daily_trends[k] for k in sorted(daily_trends.keys())]

    return {
        "brain_root": str(brain_root),
        "days_filter": days,
        "project_filter": project_filter,
        "date_range": {
            "earliest": earliest_dt.isoformat() if earliest_dt else None,
            "latest": latest_dt.isoformat() if latest_dt else None,
        },
        "conversations_count": num_convs,
        "total_prompts": total_prompts,
        "total_model_turns": total_model_turns,
        "total_errors": total_errors,
        "tokens": {
            "uncached_input": total_input,
            "cache_read": total_cache_read,
            "output": total_output,
            "cache_hit_pct": cache_hit_pct,
        },
        "work_style": work_style,
        "projects": projects_summary,
        "file_hotspots": file_hotspots,
        "activity_trends": activity_trends,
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
        "top_error_snippets": top_err_list,
        "anti_patterns": {
            "repeated_file_reads": repeated_reads_list[:15],
            "low_cache_conversations": low_cache_convs[:10],
            "heavy_model_simple_turns": heavy_simple_turns,
            "consecutive_error_streaks": error_streaks,
        },
        "recommendations": recommendations,
        "conversations": conversations[:25],
        "query_hits": query_hits[:30],
    }


def render_html(report: Dict[str, Any], out_path: Path) -> None:
    tok = report["tokens"]
    ap = report["anti_patterns"]
    ws = report["work_style"]
    proj_rows = "".join(
        f"<tr><td><strong>{html.escape(p['project'])}</strong></td><td>{p['conversations']}</td><td>{p['prompts']}</td>"
        f"<td>{p['model_turns']}</td><td>{p['autonomy_ratio']}x</td><td>{p['cache_hit_pct']}%</td>"
        f"<td>{p['verified_pct']}%</td><td>{html.escape(p['work_style'])}</td></tr>"
        for p in report["projects"]
    )
    model_rows = "".join(
        f"<tr><td>{html.escape(m)}</td><td>{d['turns']}</td><td>{d['uncached_input']:,}</td><td>{d['cache_read']:,}</td><td>{d['output']:,}</td></tr>"
        for m, d in report["models"].items()
    )
    tool_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{cnt}</td></tr>" for name, cnt in report["top_tools"]
    )
    rec_items = "".join(f"<li>{html.escape(r)}</li>" for r in report["recommendations"])
    read_rows = "".join(
        f"<tr><td><code>{html.escape(r['conversation_id'][:10])}</code></td><td>{html.escape(r['project'])}</td><td>{html.escape(r['path'])}</td><td>{r['reads']}</td></tr>"
        for r in ap["repeated_file_reads"]
    )
    conv_rows = "".join(
        f"<tr><td><code>{html.escape(c['conversation_id'][:12])}</code></td><td>{html.escape(c['project'])}</td><td>{c['prompts']}</td><td>{c['model_turns']}</td><td>{c['errors']}</td><td>{c['cache_hit_pct']}%</td><td>{c['output_tokens']:,}</td><td>{html.escape(c['first_prompt'])}</td></tr>"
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
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:24px;}}
.card{{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:14px;}}
.val{{font-size:1.4rem;font-weight:700;color:#60a5fa;margin-top:4px;}}
table{{width:100%;border-collapse:collapse;margin-bottom:24px;background:#111827;border-radius:10px;overflow:hidden;}}
th,td{{padding:10px 12px;border-bottom:1px solid #1f2937;text-align:left;font-size:0.88rem;}}
th{{background:#1e293b;color:#cbd5e1;}}
ul{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:16px 32px;line-height:1.6;}}
</style>
</head>
<body>
<h1>Antigravity Insights — Full History &amp; Work Style</h1>
<div class="grid">
  <div class="card"><div>Work Style Archetype</div><div class="val" style="font-size:1.05rem;">{html.escape(ws['archetype'])}</div></div>
  <div class="card"><div>Conversations</div><div class="val">{report['conversations_count']}</div></div>
  <div class="card"><div>Autonomy Ratio</div><div class="val">{ws['autonomy_ratio']}x</div></div>
  <div class="card"><div>Cache Hit Rate</div><div class="val">{tok['cache_hit_pct']}%</div></div>
  <div class="card"><div>Read / Edit Ratio</div><div class="val">{ws['read_to_edit_ratio']}</div></div>
  <div class="card"><div>Verification Rate</div><div class="val">{ws['verification_rate_pct']}%</div></div>
</div>
<h2>Projects Breakdown</h2>
<table><tr><th>Project</th><th>Sessions</th><th>Prompts</th><th>Turns</th><th>Autonomy</th><th>Cache Hit</th><th>Verified</th><th>Work Style</th></tr>{proj_rows}</table>
<h2>Efficiency Recommendations</h2>
<ul>{rec_items}</ul>
<h2>Model Distribution</h2>
<table><tr><th>Model</th><th>Turns</th><th>Uncached Input</th><th>Cache Read</th><th>Output</th></tr>{model_rows}</table>
<h2>Top Tools</h2>
<table><tr><th>Tool</th><th>Calls</th></tr>{tool_rows}</table>
<h2>Repeated File Reads (&ge;3 without edits)</h2>
<table><tr><th>Conv</th><th>Project</th><th>Path</th><th>Reads</th></tr>{read_rows or '<tr><td colspan="4">None detected</td></tr>'}</table>
<h2>Recent Conversations</h2>
<table><tr><th>ID</th><th>Project</th><th>Prompts</th><th>Turns</th><th>Errors</th><th>Cache Hit</th><th>Output Tokens</th><th>First Prompt</th></tr>{conv_rows}</table>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze local Antigravity conversation transcripts.")
    parser.add_argument("--brain-root", type=Path, default=DEFAULT_BRAIN_ROOT)
    parser.add_argument("--days", type=int, default=None, help="Optional: limit to the last N days (default: all history).")
    parser.add_argument("--project", type=str, default=None, help="Filter to conversations matching a project name.")
    parser.add_argument("--conversation", type=str, default=None, help="Filter to a single conversation ID.")
    parser.add_argument("--query", type=str, default=None, help="Search transcript contents by keyword.")
    parser.add_argument("--semantic", type=str, default=None, help="RAG vector semantic search by meaning.")
    parser.add_argument("--export-csv", type=Path, default=None, help="Export daily activity trends to CSV.")
    parser.add_argument("--html", type=Path, default=None, help="Optional HTML dashboard output path.")
    parser.add_argument("--json", action="store_true", help="Print full JSON output.")
    args = parser.parse_args()

    report = analyze_transcripts(
        brain_root=args.brain_root,
        days=args.days,
        conversation_id=args.conversation,
        project_filter=args.project,
        query=args.query,
    )
    if args.export_csv:
        import csv
        args.export_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.export_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["date", "prompts", "turns", "output_tokens"])
            writer.writeheader()
            writer.writerows(report["activity_trends"])

    if args.semantic:
        from semantic_rag import LocalVectorRAG
        rag = LocalVectorRAG()
        rag.load(brain_root=args.brain_root)
        report["semantic_hits"] = rag.search(args.semantic, top_k=8, project_filter=args.project)

    if args.html:
        render_html(report, args.html)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    tok = report["tokens"]
    ap = report["anti_patterns"]
    ws = report["work_style"]
    dr = report["date_range"]
    print(f"Antigravity Insights ({report['brain_root']})")
    if dr["earliest"] and dr["latest"]:
        print(f"Range: {dr['earliest'][:10]} -> {dr['latest'][:10]}")
    print(
        f"Conversations: {report['conversations_count']} | Prompts: {report['total_prompts']} | "
        f"Model Turns: {report['total_model_turns']} | Friction/Errors: {report['total_errors']}"
    )
    print(
        f"Tokens -> Uncached Input: {tok['uncached_input']:,} | Cache Read: {tok['cache_read']:,} "
        f"({tok['cache_hit_pct']}% hit) | Output: {tok['output']:,}"
    )

    print("\nWork Style Profile:")
    print(f"  - Archetype: {ws['archetype']}")
    print(f"  - Autonomy Ratio: {ws['autonomy_ratio']}x turns/prompt | Avg prompts/session: {ws['avg_prompts_per_session']} | Avg prompt length: {ws['avg_prompt_chars']} chars")
    print(f"  - Read/Edit Ratio: {ws['read_to_edit_ratio']} | Implementation Verification Rate: {ws['verification_rate_pct']}% | Structured Planning: {ws['planning_rate_pct']}%")
    print(f"  - Peak Local Hours: {', '.join(ws['peak_hours_local']) or 'N/A'} | Subagent sessions: {ws['subagent_sessions']} | /compact used: {ws['compact_sessions']}")
    print(f"  - Session Depth: {ws['session_depth']}")

    if report["projects"]:
        print("\nPer-Project Breakdown:")
        for p in report["projects"][:12]:
            print(
                f"  - {p['project']}: {p['conversations']} convs, {p['prompts']} prompts, {p['model_turns']} turns, "
                f"autonomy={p['autonomy_ratio']}x, cache={p['cache_hit_pct']}%, verified={p['verified_pct']}%, style={p['work_style']}"
            )

    if report["models"]:
        print("\nModels:")
        for m, d in report["models"].items():
            print(f"  - {m}: {d['turns']} turns, out={d['output']:,}, cache_hit_in={d['cache_read']:,}")
    if report["top_tools"]:
        print("\nTop Tools:")
        for name, cnt in report["top_tools"][:8]:
            print(f"  - {name}: {cnt}")
    print("\nWasteful Patterns Detected:")
    print(f"  - Heavy model on simple turns (<=1 tool, <250 out tokens): {ap['heavy_model_simple_turns']}")
    print(f"  - Consecutive error streaks (>=2 errors in a row): {ap['consecutive_error_streaks']}")
    print(f"  - Repeated file reads (>=3x without edit): {len(ap['repeated_file_reads'])}")
    for r in ap["repeated_file_reads"][:5]:
        print(f"      * [{r['conversation_id'][:8]} | {r['project']}] {Path(r['path']).name}: {r['reads']}x")
    print(f"  - Low cache-hit conversations (<75%): {len(ap['low_cache_conversations'])}")
    print("\nEfficiency Recommendations:")
    for rec in report["recommendations"]:
        print(f"  * {rec}")
    if report.get("file_hotspots"):
        print("\nTop File Hotspots (reads + 2*edits):")
        for h in report["file_hotspots"][:6]:
            print(f"  - [{h['project']}] {h['name']}: score={h['hotspot_score']} (reads={h['reads']}, edits={h['edits']}, sessions={h['sessions']})")
    if report.get("semantic_hits"):
        print(f"\nSemantic RAG Matches for {args.semantic!r}:")
        for hit in report["semantic_hits"]:
            print(f"  - [{hit['score']:.3f}] [{hit['project']} | {hit['conversation_id'][:8]}] {hit['snippet'][:160]}")
    if report["query_hits"]:
        print(f"\nQuery Matches for {args.query!r}: {len(report['query_hits'])}")
        for hit in report["query_hits"][:10]:
            print(f"  - [{hit['conversation_id'][:8]} #{hit['step_index']}] {hit['snippet']}")


if __name__ == "__main__":
    main()
