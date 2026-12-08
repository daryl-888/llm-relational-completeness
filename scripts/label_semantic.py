"""Label every pool item (MTG cards, Percy Liang's papers) of each semantic task with two LLM judges (proposal v2, section 4.2).

  python scripts/label_semantic.py [--judges claude-cli/claude-sonnet-5-5 claude-cli/claude-opus-5-5]

Writes data/realworld_v1/labels/<task>__<judge>.json: {card name: true/false}. Cards on which the judges disagree
go to data/realworld_v1/adjudication.csv for a person to decide; scripts/build_realworld.py builds the gold set
from the agreed labels plus those decisions.
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from relcomplete.models import Cache, Client
from relcomplete.realworld import mtg, pubs
from relcomplete.score import parse_answer

sys.path.insert(0, str(Path(__file__).parent))
from run import load_env  # noqa: E402

OUT = Path("data/realworld_v1")
BATCH = 30
SYSTEM = "You are a careful Magic: The Gathering rules expert labelling cards for a research dataset."


def prompt(definition: str, cards: list[mtg.Card], w: mtg.World) -> list[dict]:
    body = "\n\n".join(f"[{i + 1}] {mtg.card_page(w, c)}" for i, c in enumerate(cards))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Definition: {definition}\n\nDecide for each card below whether it counts "
             f"under the definition. Judge from the card's text and your knowledge of the game and its story.\n\n"
             f"{body}\n\nGive the answer as a JSON object of the form {{\"answer\": [<numbers of the cards that "
             f"count>]}}. Output only the JSON object."}]


DEF_BENCHMARK = (
    "A paper counts if one of its main contributions is a new benchmark, dataset or evaluation suite: a new "
    "collection of tasks, examples, environments or metrics released for evaluating (or training) models. Papers "
    "that only use existing benchmarks, or whose contribution is a method, model, tool or analysis, do not count.")
PUB_SYSTEM = "You are a careful machine-learning researcher labelling papers for a research dataset."


def pub_prompt(items: list[tuple[str, str]]) -> list[dict]:
    body = "\n\n".join(f"[{i + 1}] {t}\n{a[:1500] or '(no abstract)'}" for i, (t, a) in enumerate(items))
    return [{"role": "system", "content": PUB_SYSTEM},
            {"role": "user", "content": f"Definition: {DEF_BENCHMARK}\n\nDecide for each paper below (title and "
             f"abstract) whether it counts under the definition. Use your knowledge of the paper where the abstract "
             f"is missing.\n\n{body}\n\nGive the answer as a JSON object of the form {{\"answer\": [<numbers of "
             f"the papers that count>]}}. Output only the JSON object."}]


def label_batches(client, judge, batches, make):
    def one(batch):
        r = client.complete(judge, make(batch))
        ans, ok = parse_answer(r.get("text"))
        if not ok or not isinstance(ans, list):
            raise RuntimeError(f"{judge}: unparseable batch: {r.get('error') or r.get('text')}")
        yes = {int(x) for x in ans}
        return {key: (i + 1) in yes for i, (key, _) in enumerate(batch)}
    with ThreadPoolExecutor(4) as pool:
        return {k: v for d in pool.map(one, batches) for k, v in d.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", default=["claude-cli/claude-sonnet-5-5", "claude-cli/claude-opus-5-5"])
    args = ap.parse_args()
    load_env()
    w = mtg.load()
    client = Client(Cache(Path("results/pilot_v1/cache.sqlite")), max_tokens=8192)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    disagreements = []
    for tid, (code, definition) in mtg.SEMANTIC.items():
        cards = [w.cards[o] for o in w.sets[code].cards]
        batches = [cards[i:i + BATCH] for i in range(0, len(cards), BATCH)]
        labels = {}
        for judge in args.judges:
            lab = label_batches(client, judge, [[(c.name, c) for c in b] for b in batches],
                                lambda b: prompt(definition, [c for _, c in b], w))
            (OUT / "labels" / f"{tid}__{judge.replace('/', '_')}.json").write_text(json.dumps(lab, indent=1))
            labels[judge] = lab
            print(f"{tid} {judge}: {sum(lab.values())} of {len(lab)} count", flush=True)
        a, b = (labels[j] for j in args.judges[:2])
        agree = sum(a[n] == b[n] for n in a)
        print(f"{tid}: judges agree on {agree} of {len(a)}; both yes {sum(a[n] and b[n] for n in a)}")
        disagreements += [[tid, n, a[n], b[n]] for n in sorted(a) if a[n] != b[n]]
    data = pubs.load()
    by_title = {}  # the record with the longest abstract stands for its merged work
    for x in data["liang"]:
        k = pubs.title_key(x["display_name"])
        if len(pubs.abstract(x)) >= len(pubs.abstract(by_title.get(k, {}))):
            by_title[k] = x
    groups = pubs.merge(data["liang"])
    tid = "pub-sem-liang-benchmarks"
    pool = [k for k, g in sorted(groups.items()) if any(2020 <= r["year"] <= 2025 for r in g["records"])]
    items = [(groups[k]["title"], pubs.abstract(by_title[k])) for k in pool]
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    labels = {}
    for judge in args.judges:
        lab = label_batches(client, judge, batches, pub_prompt)
        (OUT / "labels" / f"{tid}__{judge.replace('/', '_')}.json").write_text(json.dumps(lab, indent=1))
        labels[judge] = lab
        print(f"{tid} {judge}: {sum(lab.values())} of {len(lab)} count", flush=True)
    a, b = (labels[j] for j in args.judges[:2])
    print(f"{tid}: judges agree on {sum(a[n] == b[n] for n in a)} of {len(a)}; both yes "
          f"{sum(a[n] and b[n] for n in a)}")
    disagreements += [[tid, n, a[n], b[n]] for n in sorted(a) if a[n] != b[n]]
    path = OUT / "adjudication.csv"
    decided = {}
    if path.exists():
        decided = {(r["task"], r["card"]): r for r in csv.DictReader(path.open())}
    with path.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["task", "card", "judge_1", "judge_2", "decision", "adjudicator", "note"])
        for tid, n, x, y in disagreements:
            old = decided.get((tid, n), {})
            wr.writerow([tid, n, x, y, old.get("decision", ""), old.get("adjudicator", ""), old.get("note", "")])
    print(f"{len(disagreements)} disagreements -> {path}")


if __name__ == "__main__":
    main()
