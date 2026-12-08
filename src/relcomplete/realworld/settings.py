"""Prompts for settings P, A and B, and scoring shared by all four settings.

A and B show the same pool of candidates, with the same facts: in A as CSV tables, in B as shuffled pages. Facts that a relational
condition needs are in separate tables (A) or on separate pages (B): a card's printings are on set pages, its
bans on format pages, never on the card's own page.
"""
from __future__ import annotations

import csv
import io
import json
import random

from ..score import _items, _set_metrics, norm, parse_answer
from . import mtg

SYSTEM = "You answer questions about Magic: The Gathering precisely and follow the requested output format exactly."
ANSWER = ('Give the answer as a JSON object of the form {"answer": ["<card name>", ...]}, with each card listed '
          'once. Use an empty list if nothing qualifies.')
ESTIMATE = ('Give the answer as a JSON object of the form {"answer": ["<card name>", ...], "estimated_total": '
            '<number>}, with each card listed once; estimated_total is how many cards you believe satisfy the '
            'question in total, including any you did not list.')


def _csv(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().rstrip("\n")


def _flat(s: str) -> str:
    return s.replace("\n", " / ")


def tables_text(w: mtg.World, task: dict) -> str:
    rng = random.Random(task["id"])
    pool = [w.cards[o] for o in task["pool"]]
    rng.shuffle(pool)
    first = {c.oid: w.first_set(c) for c in pool}
    parts = [f"### Table: cards ({len(pool)} records)\n" + _csv(
        ["name", "mana_cost", "type_line", "rules_text", "flavor_text", "first_printed"],
        [[c.name, c.mana_cost, c.type_line, _flat(c.text), _flat(c.flavor),
          f"{first[c.oid].name} ({first[c.oid].released[:4]})"] for c in pool])]
    if "printings" in task["tables"]:
        rows = [[c.name, s] for c in pool for s in c.prints]
        codes = sorted({s for c in pool for s in c.prints}, key=lambda s: w.sets[s].released)
        parts.append(f"### Table: printings ({len(rows)} records)\n" + _csv(["card", "set_code"], rows))
        parts.append(f"### Table: sets ({len(codes)} records)\n" + _csv(
            ["set_code", "set_name", "released", "set_type"],
            [[s, w.sets[s].name, w.sets[s].released, w.sets[s].set_type] for s in codes]))
    if "legality" in task["tables"]:
        rows = [[c.name, f, c.legalities.get(f)] for c in pool for f in mtg.FORMATS
                if c.legalities.get(f) in ("banned", "restricted")]
        parts.append(f"### Table: banned_or_restricted ({len(rows)} records; every card and format not listed "
                     "here is legal, if the card is legal in that format by its set)\n"
                     + _csv(["card", "format", "status"], rows))
    return "\n\n".join(parts)


def pages(w: mtg.World, task: dict) -> list[dict]:
    pool = set(task["pool"])
    docs = [{"title": w.cards[o].name, "text": mtg.card_page(w, w.cards[o])} for o in task["pool"]]
    if "sets" in task["pages"]:
        codes = sorted({s for o in pool for s in w.cards[o].prints})
        docs += [{"title": w.sets[s].name, "text": mtg.set_page(w, w.sets[s], only=pool)} for s in codes]
    if "formats" in task["pages"]:
        docs += [{"title": f, "text": mtg.format_page(w, f)} for f in mtg.FORMATS]
    random.Random(task["id"]).shuffle(docs)
    return docs


def messages(w: mtg.World, task: dict, setting: str) -> list[dict]:
    q = f"Question: {task['question']}"
    scope = ""
    if task["meta"].get("set"):  # the pool is one whole set: say so, in A and B alike
        st = w.sets[task["meta"]["set"]]
        scope = f" The data lists every card printed in {st.name} ({st.released[:4]}), and nothing else."
    if setting == "P":
        body = [q, "Answer from your own knowledge.", ESTIMATE]
    elif setting == "A":
        body = ["The data is given as CSV tables (the first line of each table is the header). Answer using only "
                "this data." + scope, tables_text(w, task), q, ANSWER]
    elif setting == "B":
        docs = pages(w, task)
        text = "\n\n".join(f"[DOC {i + 1}]\n{d['text']}" for i, d in enumerate(docs))
        body = [f"The following {len(docs)} documents are pages from a Magic: The Gathering reference. Answer "
                "using only these documents." + scope, text, q, ANSWER]
    else:
        raise ValueError(setting)
    body.append("Output only the JSON object.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(body)}]


def score(task: dict, text: str | None, universe: set[str], alias: dict[str, str]) -> dict:
    """Exact-set accuracy, precision, recall and v0's error types, on normalised full card names."""
    answer, ok = parse_answer(text)
    gold = {(norm(g),) for g in task["gold"]}
    if not ok:
        return {"parse_ok": False, "exact": False, "recall": 0.0, "precision": 0.0, "f1": 0.0, "n_gold": len(gold)}
    m = {"parse_ok": True, **_set_metrics(_items(answer, 1, alias), gold, [universe])}
    est = _estimate(text)
    if est is not None:
        m["estimated_total"] = est
    return m


def _estimate(text: str | None):
    if not text:
        return None
    dec = json.JSONDecoder()
    for i in reversed([k for k, ch in enumerate(text) if ch == "{"]):
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "estimated_total" in obj:
            try:
                return float(obj["estimated_total"])
            except (TypeError, ValueError):
                return None
    return None
