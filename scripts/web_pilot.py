"""Live web search on the MTG pilot tasks, reported as a finding, not as a benchmark setting (decision of 8 Dec 2026).

  python scripts/web_pilot.py --model claude-haiku-5-5 [--tasks ...] [--workers 2]

The model runs in headless Claude Code with only its WebSearch and WebFetch tools, given the same question as
settings P-C and the same 30-call budget as setting C (stated in the prompt; the CLI has no hard turn limit, so the
calls actually made are counted from the trace). The web is live, so these runs are not reproducible: every tool
call (query or URL) is kept, and answers are scored against the snapshot of the same day (2026-12-08).

Writes results/pilot_v1/web/<model>__W.jsonl, one record per task; finished tasks are skipped on re-run.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from relcomplete.realworld import mtg, settings
from relcomplete.score import norm

OUT = Path("results/pilot_v1/web")
SYSTEM = "You are a research agent. You find information on the web and answer precisely."


def prompt(question: str, budget: int) -> str:
    return (f"{question}\n\nUse web search and web fetch to find the answer. You have a budget of {budget} searches "
            "and fetches together. Stop when you are confident your answer is complete, or when the budget runs out. "
            'End your reply with one JSON object and nothing after it: {"answer": ["<full card name>", ...], '
            '"estimated_total": <how many items you believe satisfy the question in total, including any you did '
            "not find>}")


def run(model: str, question: str, budget: int, timeout: int) -> dict:
    cmd = ["claude", "-p", "--model", model, "--system-prompt", SYSTEM, "--tools", "WebSearch", "WebFetch",
           "--allowedTools", "WebSearch", "WebFetch", "--strict-mcp-config", "--setting-sources", "",
           "--disable-slash-commands", "--no-session-persistence", "--output-format", "stream-json", "--verbose"]
    try:
        p = subprocess.run(cmd, input=prompt(question, budget), capture_output=True, text=True, timeout=timeout,
                           cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired as e:
        return {"text": None, "error": repr(e)[:300], "calls": []}
    calls, final = [], {}
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            for b in ev.get("message", {}).get("content", []):
                if b.get("type") == "tool_use":
                    calls.append({"id": b.get("id"), "tool": b.get("name"), "input": b.get("input")})
        elif ev.get("type") == "user":  # what each tool call returned (kept, cut to 20k characters)
            for b in ev.get("message", {}).get("content", []) if isinstance(ev.get("message", {}).get("content"), list) else []:
                if b.get("type") == "tool_result":
                    out = b.get("content")
                    out = out if isinstance(out, str) else json.dumps(out)
                    for c in calls:
                        if c.get("id") == b.get("tool_use_id"):
                            c["output"] = out[:20000]
        elif ev.get("type") == "result":
            final = ev
    if not final or final.get("is_error"):
        return {"text": None, "error": str(final.get("result") or p.stderr)[:500], "calls": calls,
                "usage": final.get("usage", {})}
    return {"text": final.get("result"), "error": None, "calls": calls, "usage": final.get("usage", {}),
            "model_usage": final.get("modelUsage", {}), "num_turns": final.get("num_turns"),
            "duration_ms": final.get("duration_ms"), "cost_usd": final.get("total_cost_usd")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="full model id, e.g. claude-haiku-5-5")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800)
    args = ap.parse_args()
    w = mtg.load()
    tasks = [json.loads(line) for line in open("data/realworld_v1/tasks.jsonl")]
    tasks = [t for t in tasks if not t["provisional"] and (not args.tasks or t["id"] in args.tasks)]
    universe = {norm(c.name) for c in w.cards.values()}
    alias = mtg.aliases(w)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"claude-cli_{args.model}__W.jsonl"
    done = {r["id"] for r in map(json.loads, path.open()) if r.get("text") is not None} if path.exists() else set()
    todo = [t for t in tasks if t["id"] not in done]
    print(f"{args.model} / web: {len(todo)} to run ({len(done)} done)", flush=True)

    def one(t):
        r = run(args.model, t["question"], args.budget, args.timeout)
        return {"id": t["id"], "ctype": t["ctype"], "model": f"claude-cli/{args.model}", "setting": "W", **r,
                "metrics": settings.score(t, r.get("text"), universe, alias)}

    failed = 0
    with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(one, t) for t in todo]):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            m = rec["metrics"]
            failed += rec.get("text") is None
            print(f"  {rec['id']:24s} W recall {m.get('recall', 0):.3f} precision {m.get('precision', 0):.3f} "
                  f"exact {m.get('exact')} calls {len(rec['calls'])} {(rec.get('error') or '')[:120]}", flush=True)
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
