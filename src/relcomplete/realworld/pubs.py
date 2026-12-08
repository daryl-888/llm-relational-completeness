"""Scientific-publication tasks from a pinned OpenAlex pull (CC0).

The pull (data/external/openalex/<date>/, hashes below) was made with keyless filter queries, one page of at most
200 works per query: paging past the first page now needs an API key. Two problems of real bibliographic data
shape the gold sets:
  - duplicate records: a preprint and its published version are often separate works (about 8% of records
    here). Gold items are distinct works after merging records with the same normalised title.
  - truncated author lists: list results carry only the first 100 authors, so co-authorship is taken from
    OpenAlex's own author filter, never from the records' author lists.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SNAPSHOT = "2026-12-08"
LIANG, MANNING = "A5025255782", "A5046006076"
FILES = {
    "liang": ("works_liang_2018-2025.json", "e9301034e17852d6c6f86c6ed728d5d8dd65e3780df41ab58701655c132b79e9"),
    "manning": ("works_manning_2018-2025.json", "ee1658d2e304c3744f5bb7e04afcd3efad9f2d05a2151447778fe8f446f6a40d"),
}
COAUTHORED = "works_liang_and_manning_2018-2025.json"  # filter=author.id:LIANG,author.id:MANNING,year 2018-2025


def title_key(t: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def load(root: Path = Path("data/external/openalex") / SNAPSHOT) -> dict[str, list[dict]]:
    out = {}
    for name, (f, sha) in FILES.items():
        assert hashlib.sha256((root / f).read_bytes()).hexdigest() == sha, f"{f} does not match the pinned pull"
        out[name] = json.loads((root / f).read_text())
    out["coauthored"] = json.loads((root / COAUTHORED).read_text())
    return out


def merge(works: list[dict]) -> dict[str, dict]:
    """Distinct works: records grouped by normalised title, keeping every record's id, year and type."""
    groups: dict[str, dict] = {}
    for w in works:
        g = groups.setdefault(title_key(w["display_name"]), {"title": w["display_name"], "records": []})
        g["records"].append({"id": w["id"].rsplit("/", 1)[-1], "year": w["publication_year"], "type": w["type"],
                             "doi": w.get("doi")})
    return groups


def abstract(w: dict) -> str:
    inv = w.get("abstract_inverted_index") or {}
    pos = sorted((i, word) for word, idx in inv.items() for i in idx)
    return " ".join(word for _, word in pos)


def tasks(data: dict[str, list[dict]], labels: dict[str, set[str]] | None = None) -> list[dict]:
    """labels maps the semantic task id to the title keys of its adjudicated gold works."""
    labels = labels or {}
    liang = merge(data["liang"])
    out = []

    def add(tid, ctype, question, groups, pool=None, provisional=False, **meta):
        gold = sorted(g["title"] for g in groups.values())
        out.append({"id": tid, "domain": "publications", "ctype": ctype, "question": question, "gold": gold,
                    "gold_ids": [[r["id"] for r in g["records"]] for _, g in sorted(groups.items())],
                    "pool": pool, "provisional": provisional,
                    "meta": {"n_gold": len(gold), "n_records": sum(len(g["records"]) for g in groups.values()),
                             **meta}})

    y23 = {k: g for k, g in liang.items() if any(r["year"] == 2023 for r in g["records"])}
    add("pub-exp-liang-2023", "explicit", "List every paper by Percy Liang (Stanford) with a version published in "
        "2023, as indexed by OpenAlex. Give each paper's title once.", y23)
    co = merge(data["coauthored"])
    add("pub-rel-liang-manning", "relational", "List every paper co-authored by Percy Liang and Christopher D. "
        "Manning with a version published from 2018 to 2025. Give each paper's title once.", co)
    pool = {k: g for k, g in liang.items() if any(2020 <= r["year"] <= 2025 for r in g["records"])}
    tid = "pub-sem-liang-benchmarks"
    gold = {k: g for k, g in pool.items() if k in labels.get(tid, set())}
    add(tid, "semantic", "List every paper by Percy Liang published from 2020 to 2025 that introduces a new "
        "benchmark, dataset or evaluation suite. Give each paper's title once.", gold, pool=sorted(pool),
        provisional=tid not in labels, n_pool=len(pool))
    return out
