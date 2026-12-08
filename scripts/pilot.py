"""Run the real-world pilot: the same questions and gold sets in settings P, A, B and C.

  python scripts/pilot.py --model claude-cli/claude-haiku-5-5 --settings P A B C [--budget 30] [--repeat 1]

Results go to results/pilot_v1/<model>__<setting>[__r<k>].jsonl, one record per task; finished tasks are skipped
on re-run. Setting C records keep every agent step and the full transcript, plus which gold items ever appeared in
a tool output (`encountered`), so lost items can be split into never found and found but omitted.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from relcomplete.models import Cache, Client
from relcomplete.realworld import agent, mtg, settings
from relcomplete.score import norm

sys.path.insert(0, str(Path(__file__).parent))
from run import load_env  # noqa: E402

OUT = Path("results/pilot_v1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--settings", nargs="+", default=["P", "A", "B", "C"], choices=["P", "A", "B", "C"])
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--budget", type=int, default=30)
    ap.add_argument("--index", type=int, default=1, choices=[1, 2], help="search index version (agent.Index)")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32768)
    args = ap.parse_args()
    load_env()
    w = mtg.load()
    tasks = [json.loads(line) for line in open("data/realworld_v1/tasks.jsonl")]
    tasks = [t for t in tasks if not t["provisional"] and (not args.tasks or t["id"] in args.tasks)]
    universe = {norm(c.name) for c in w.cards.values()}
    alias = mtg.aliases(w)
    client = Client(Cache(OUT / "cache.sqlite"), max_tokens=args.max_tokens)
    index = agent.Index(mtg.collection(w), args.index) if "C" in args.settings else None
    unfinished = 0
    for setting in args.settings:
        stem = f"{args.model.replace('/', '_')}__{setting}" + (f"__b{args.budget}" if setting == "C" and
                                                              args.budget != 30 else "")
        stem += f"__idx{args.index}" if setting == "C" and args.index != 1 else ""
        stem += f"__r{args.repeat}" if args.repeat else ""
        path = OUT / f"{stem}.jsonl"
        done = {r["id"] for r in map(json.loads, path.open()) if r.get("text") is not None} if path.exists() else set()
        todo = [t for t in tasks if t["id"] not in done]
        print(f"{args.model} / {setting}: {len(todo)} to run ({len(done)} done)", flush=True)

        def one(t):
            if setting == "C":
                r = agent.run(client, args.model, t["question"], index, args.budget,
                              "Magic: The Gathering reference (card, set and format)", args.repeat)
                r["encountered"] = agent.encountered(t["gold"], r["transcript"])
            else:
                r = client.complete(args.model, settings.messages(w, t, setting), repeat=args.repeat)
            return {"id": t["id"], "ctype": t["ctype"], "model": args.model, "setting": setting, **r,
                    "metrics": settings.score(t, r.get("text"), universe, alias)}

        with path.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
            for fut in as_completed([pool.submit(one, t) for t in todo]):
                rec = fut.result()
                f.write(json.dumps(rec) + "\n")
                f.flush()
                m = rec["metrics"]
                if rec.get("text") is None:
                    unfinished += 1
                print(f"  {rec['id']:24s} {setting} recall {m.get('recall', 0):.3f} precision "
                      f"{m.get('precision', 0):.3f} exact {m.get('exact')} "
                      f"{'calls ' + str(rec.get('calls')) if setting == 'C' else ''} "
                      f"{(rec.get('error') or '')[:120]}", flush=True)
    return 3 if unfinished else 0


if __name__ == "__main__":
    sys.exit(main())
