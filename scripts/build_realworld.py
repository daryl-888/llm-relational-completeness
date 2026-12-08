"""Build the real-world pilot tasks from the pinned snapshots: python scripts/build_realworld.py

Writes data/realworld_v1/tasks.jsonl (Magic: The Gathering) and tasks_pubs.jsonl (publications, OpenAlex). For MTG: question, condition type, gold card names and Scryfall oracle IDs, and the
oracle IDs of the setting A/B pool. Semantic gold sets come from the two judges' labels (scripts/label_semantic.py)
where they agree, plus the decisions in data/realworld_v1/adjudication.csv where they do not. A semantic task with
undecided disagreements is marked provisional.
"""
import csv
import json
from pathlib import Path

from relcomplete.realworld import mtg, pubs

OUT = Path("data/realworld_v1")


def semantic_labels(task_ids, key=lambda name: name) -> tuple[dict[str, set[str]], dict[str, dict]]:
    """Gold keys per semantic task (judges agree, or a person decided); tasks with undecided items are left out."""
    decided = {}
    adj = OUT / "adjudication.csv"
    if adj.exists():
        decided = {(r["task"], r["card"]): r["decision"].strip().lower() for r in csv.DictReader(adj.open())}
    gold, info = {}, {}
    for tid in task_ids:
        files = sorted((OUT / "labels").glob(f"{tid}__*.json"))
        if len(files) < 2:
            continue
        a, b = (json.loads(p.read_text()) for p in files[:2])
        yes, open_ = set(), 0
        for name in a:
            if a[name] == b[name]:
                keep = a[name]
            else:
                d = decided.get((tid, name), "")
                if d not in ("yes", "no"):
                    open_ += 1
                    continue
                keep = d == "yes"
            if keep:
                yes.add(key(name))
        n_agree = sum(a[n] == b[n] for n in a)
        info[tid] = {"judges": [p.stem.split("__")[1] for p in files[:2]], "n_labelled": len(a),
                     "judge_agreement": round(n_agree / len(a), 3), "kappa": round(kappa(a, b), 3),
                     "undecided": open_}
        if not open_:
            gold[tid] = yes
    return gold, info


def kappa(a: dict, b: dict) -> float:
    n = len(a)
    po = sum(a[k] == b[k] for k in a) / n
    pa, pb = sum(a.values()) / n, sum(b.values()) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    w = mtg.load()
    gold, info = semantic_labels(mtg.SEMANTIC, key=lambda name: w.by_name[name].oid)
    tasks = mtg.tasks(w, gold)
    for t in tasks:
        if t["id"] in info:
            t["meta"]["labels"] = info[t["id"]]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "tasks.jsonl").open("w") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    pgold, pinfo = semantic_labels(["pub-sem-liang-benchmarks"], key=pubs.title_key)
    ptasks = pubs.tasks(pubs.load(), pgold)
    for t in ptasks:
        if t["id"] in pinfo:
            t["meta"]["labels"] = pinfo[t["id"]]
    with (OUT / "tasks_pubs.jsonl").open("w") as f:
        for t in ptasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    for t in tasks + ptasks:
        print(f"{t['id']:26s} {t['ctype']:10s} gold {t['meta']['n_gold']:4d} pool {t['meta'].get('n_pool', 0):4d}"
              + ("  PROVISIONAL" if t["provisional"] else "") + (f"  {t['meta'].get('labels')}" if
                                                                  t['meta'].get('labels') else ""))


if __name__ == "__main__":
    main()
