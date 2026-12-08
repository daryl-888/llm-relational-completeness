"""The real-world pilot: the same questions and gold sets across access settings P, A, B and C.

  .venv/bin/python analysis/pilot.py [--results results/pilot_v1]

For each model: recall, precision and exact-set accuracy per task and setting; then, for the search setting C,
where the lost items were lost:
  never encountered  - the item's name never appeared in any search result or page the agent saw
  seen, omitted      - it appeared in a tool output but is not in the final answer
and whether the agent stopped early (budget left, answer incomplete), with its own estimate of the set's size.

Writes analysis/pilot.md.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from relcomplete.realworld import agent, mtg, settings
from relcomplete.realworld.agent import tokens
from relcomplete.score import norm

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ["P", "A", "B", "C", "C2"]
NAMES = {"P": "P memory", "A": "A tables", "B": "B pages", "C": "C search", "C2": "C search, index v2"}


DOC = re.compile(r"^\[((?:card|set|format)-[\w-]+)\]", re.M)


def shown_blocks(transcript: list[dict]) -> list[tuple[str, str]]:
    """(page id, text shown) for every search result and page read, in order."""
    out = []
    for m in transcript[2:]:
        if m["role"] != "user":
            continue
        parts = DOC.split(m["content"])
        out += [(parts[i], parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    return out


def supporting(w: mtg.World, task: dict, name: str) -> set[str]:
    """Pages that show why an item qualifies: its card page, or for relational tasks the set or format pages."""
    c = w.by_name[name]
    if task["id"] == "mtg-rel-nph-reprints":
        return {f"set-{s}" for s in c.prints if w.sets[s].released >= "2020-01-01"
                and w.sets[s].set_type in mtg.REPRINT_SET_TYPES}
    if task["id"] == "mtg-rel-modern-banned":
        return {"format-modern"}
    return {f"card-{c.oid[:8]}"}


def evidence(w: mtg.World, task: dict, transcript: list[dict]) -> set[str]:
    """Gold items for which a supporting page was shown with the item's name in the shown text."""
    blocks = shown_blocks(transcript)
    out = set()
    for g in task["gold"]:
        pages = supporting(w, task, g)
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(g.lower()) + r"(?![a-z0-9])")
        if any(pid in pages and pat.search(text.lower()) for pid, text in blocks):
            out.add(g)
    return out


def search_breakdown(c: pd.DataFrame, order: list[str], by_id: dict, w: mtg.World, label: str) -> list[str]:
    md = ["", f"**{label}: where the lost items were lost**", "",
          "| task | gold | returned | evidence never shown | evidence shown, omitted | name shown, no evidence | "
          "wrong + made-up | calls | stopped early | agent's estimate |", "|---|---|---|---|---|---|---|---|---|---|"]
    for tid in order:
        r = c[c.task == tid]
        if r.empty:
            continue
        r = r.iloc[0]
        ev = {norm(x) for x in evidence(w, by_id[tid], r.transcript)}
        seen = {norm(x) for x in (r.encountered or [])}
        missed = [norm(x) for x in r.missed]
        lost_ev = sum(x in ev for x in missed)
        lost_name = sum(x in seen and x not in ev for x in missed)
        early = r.calls < r.budget and not r.exact
        est = "" if r.estimated_total is None else f"{r.estimated_total:.0f}"
        md.append(f"| {tid} | {r.n_gold} | {r.tp} | {len(missed) - lost_ev} | {lost_ev} | {lost_name} | "
                  f"{r.wrong + r.made_up} | {int(r.calls)} | {'yes' if early else 'no'} | {est} |")
    md += ["", "Of the gold items missing from the answer: evidence never shown = no page proving the item qualifies "
           "(its card page; for the reprint task a 2020+ set page listing it; for the ban task the Modern page) was "
           "ever shown with the item on it, a discovery failure; evidence shown, omitted = such a page was shown but "
           "the agent left the item out. Name shown, no evidence = the subset of never-shown items whose name did "
           "appear elsewhere (e.g. on the New Phyrexia set page). Stopped early = the agent answered with budget "
           "left and an incomplete or incorrect answer.", ""]
    return md


_CTX: dict = {}


def _context() -> dict:
    """The snapshot and the current gold sets, loaded once."""
    if not _CTX:
        w = mtg.load()
        _CTX.update(tasks={t["id"]: t for t in map(json.loads, open(ROOT / "data" / "realworld_v1" / "tasks.jsonl"))},
                    universe={norm(c.name) for c in w.cards.values()}, alias=mtg.aliases(w))
    return _CTX


def load(results: Path) -> pd.DataFrame:
    """Every result, scored against the current gold sets: a corrected label changes the scores, not the answers."""
    ctx = _context()
    rows = []
    for path in sorted(results.glob("*__[PABC]*.jsonl")):
        sample = int(path.stem.rsplit("__r", 1)[1]) if "__r" in path.stem else 0
        last = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            last[r["id"]] = r
        for tid, r in last.items():
            t = ctx["tasks"].get(tid)
            m = settings.score(t, r.get("text"), ctx["universe"], ctx["alias"]) if t else r["metrics"]
            if t and r.get("transcript"):
                r["encountered"] = agent.encountered(t["gold"], r["transcript"])
            setting = "C2" if "__idx2" in path.stem else r["setting"]
            rows.append({"model": r["model"], "setting": setting, "sample": sample, "task": tid,
                         "ctype": r["ctype"],
                         "ok": r.get("text") is not None, "recall": m.get("recall", 0.0),
                         "precision": m.get("precision", 0.0), "exact": bool(m.get("exact")),
                         "n_gold": m.get("n_gold"), "n_pred": m.get("n_pred", 0), "tp": m.get("tp", 0),
                         "wrong": m.get("wrong", 0), "made_up": m.get("made_up", 0),
                         "missed": [x[0] for x in m.get("missed_items", [])],
                         "estimated_total": m.get("estimated_total"), "calls": r.get("calls"),
                         "encountered": r.get("encountered"), "budget": 30,
                         "transcript": r.get("transcript"),
                         "input_tokens": tokens(r.get("usage") or {})[0]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "pilot_v1")
    args = ap.parse_args()
    every = load(args.results)
    d = every[every["sample"] == 0]
    tasks = [json.loads(line) for line in open(ROOT / "data" / "realworld_v1" / "tasks.jsonl")]
    order = [t["id"] for t in tasks]
    by_id = {t["id"]: t for t in tasks}
    w = mtg.load()
    md = ["# Real-world pilot: one gold set, four access settings", "",
          "Six Magic: The Gathering tasks (`data/realworld_v1/tasks.jsonl`, Scryfall snapshot 2026-12-08). P = the "
          "question only; A = the candidate pool as CSV tables; B = the same pool as shuffled card, set and format "
          "pages; C = a BM25 search agent over all 33,391 pages with 30 search/read calls. Generated by "
          "`analysis/pilot.py`.", "",
          "| task | type | gold | pool (A, B) |", "|---|---|---|---|"]
    md += [f"| {t['id']} | {t['ctype']} | {t['meta']['n_gold']} | {t['meta']['n_pool']} |" for t in tasks]
    md.append("")
    for model, dm in d.groupby("model"):
        md += [f"## {model}", "", "Recall / precision, and whether the answer was exactly the gold set (✓):", "",
               "| task | " + " | ".join(NAMES[s] for s in SETTINGS) + " |", "|---|" + "---|" * len(SETTINGS)]
        for tid in order:
            cells = []
            for s in SETTINGS:
                r = dm[(dm.task == tid) & (dm.setting == s)]
                if r.empty:
                    cells.append("")
                    continue
                r = r.iloc[0]
                cells.append("error" if not r.ok else
                             f"{r.recall:.2f} / {r.precision:.2f}{' ✓' if r.exact else ''} ({r.tp}/{r.n_gold})")
            md.append(f"| {tid} | " + " | ".join(cells) + " |")
        summ = dm[dm.ok].groupby("setting").agg(recall=("recall", "mean"), precision=("precision", "mean"),
                                                exact=("exact", "sum"), n=("exact", "size"),
                                                tokens=("input_tokens", "sum"))
        md += ["", "| setting | mean recall | mean precision | exact | input tokens |", "|---|---|---|---|---|"]
        for s in SETTINGS:
            if s in summ.index:
                r = summ.loc[s]
                md.append(f"| {NAMES[s]} | {r.recall:.3f} | {r.precision:.3f} | {int(r.exact)}/{int(r.n)} | "
                          f"{r.tokens / 1e6:.2f}M |")
        for cs in ("C", "C2"):
            c = dm[(dm.setting == cs) & dm.ok]
            if not c.empty:
                md += search_breakdown(c, order, by_id, w, NAMES[cs])
    rep = every.pivot_table(index=["model", "setting", "task"], columns="sample", values=["recall", "exact"])
    rep = rep.dropna()
    if not rep.empty:
        md += ["## Second samples", "", "| model | setting | task | recall, sample 1 | recall, sample 2 | exact |",
               "|---|---|---|---|---|---|"]
        for (model, s, tid), r in rep.iterrows():
            md.append(f"| {model} | {NAMES[s]} | {tid} | {r[('recall', 0)]:.3f} | {r[('recall', 1)]:.3f} | "
                      f"{int(r[('exact', 0)])}, {int(r[('exact', 1)])} |")
        same = (rep[("recall", 0)] == rep[("recall", 1)]).mean()
        md += ["", f"Identical recall in both samples for {same:.0%} of task-setting pairs.", ""]
    (ROOT / "analysis" / "pilot.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
