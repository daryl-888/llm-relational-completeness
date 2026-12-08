"""Magic: The Gathering tasks from a pinned Scryfall snapshot.

The snapshot (three bulk files, hashes below) lives in the git-ignored data/external/scryfall/<date>/. Scryfall's
terms do not allow simply republishing its data, so the repo keeps the questions, the gold card names and IDs and
this rebuild code, not the cards.

Universe: every Oracle card with at least one paper printing released by the snapshot date, excluding tokens, emblems, art cards, planes,
schemes, Vanguard, Un-sets (set type "funny"), memorabilia and digital-only (Alchemy) cards.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SNAPSHOT = "2026-12-08"
FILES = {
    "oracle": ("oracle-cards-20261208100203.jsonl.gz",
               "5ff14f69d6832e3e2a2c8e3cbc510bf8fa8431cdec8c19809fd9570dc14869a4"),
    "default": ("default-cards-20261208100657.jsonl.gz",
                "5844d67ea5c6997167a3a9447c2743a88e4e93a86beead206c876340a7a009c3"),
    "tags": ("oracle-tags-20261208100032.jsonl.gz",
             "0b485b01aa3e71b1e29e1752fb1004b531ef53a5b6b8b6c8b9375fed5cb3932c"),
}
EXTRA_LAYOUTS = {"art_series", "token", "double_faced_token", "emblem", "planar", "scheme", "vanguard", "augment",
                 "host", "reversible_card"}
EXCLUDED_SET_TYPES = {"token", "memorabilia", "funny", "minigame", "alchemy"}
REPRINT_SET_TYPES = {"expansion", "core", "masters", "draft_innovation", "commander"}
FORMATS = ["standard", "pioneer", "modern", "legacy", "vintage", "pauper", "commander"]


@dataclass
class Card:
    oid: str
    name: str
    faces: list[str]
    mana_cost: str
    type_line: str
    text: str
    flavor: str
    keywords: list[str]
    legalities: dict
    prints: list[str] = field(default_factory=list)  # set codes with a paper printing, oldest first


@dataclass
class MTGSet:
    code: str
    name: str
    released: str
    set_type: str
    cards: list[str] = field(default_factory=list)  # oracle ids


class World:
    def __init__(self, cards: dict[str, Card], sets: dict[str, MTGSet], tags: dict[str, set[str]]):
        self.cards, self.sets, self.tags = cards, sets, tags
        self.by_name = {c.name: c for c in cards.values()}

    def first_set(self, c: Card) -> MTGSet:
        return self.sets[c.prints[0]]


def _join_faces(c: dict, key: str) -> str:
    if c.get(key):
        return c[key]
    faces = [f.get(key, "") for f in c.get("card_faces", [])]
    return " // ".join(faces) if any(faces) else ""


def load(root: Path = Path("data/external/scryfall") / SNAPSHOT, check: bool = True) -> World:
    if check:
        for name, sha in FILES.values():
            got = hashlib.sha256((root / name).read_bytes()).hexdigest()
            assert got == sha, f"{name}: sha256 {got} does not match the pinned snapshot"
    prints: dict[str, set[str]] = defaultdict(set)
    sets: dict[str, MTGSet] = {}
    with gzip.open(root / FILES["default"][0], "rt") as f:
        for line in f:
            c = json.loads(line)
            if ("paper" not in c.get("games", []) or c["layout"] in EXTRA_LAYOUTS
                    or c.get("set_type") in EXCLUDED_SET_TYPES or c["released_at"] > SNAPSHOT):  # not yet released
                continue
            oid = c.get("oracle_id") or c["card_faces"][0].get("oracle_id")
            prints[oid].add(c["set"])
            if c["set"] not in sets:
                sets[c["set"]] = MTGSet(c["set"], c["set_name"], c["released_at"], c["set_type"])
    cards: dict[str, Card] = {}
    with gzip.open(root / FILES["oracle"][0], "rt") as f:
        for line in f:
            c = json.loads(line)
            oid = c.get("oracle_id")
            if oid not in prints:
                continue
            faces = [x["name"] for x in c.get("card_faces", [])] or [c["name"]]
            order = sorted(prints[oid], key=lambda s: (sets[s].released, s))
            cards[oid] = Card(oid, c["name"], faces, _join_faces(c, "mana_cost"), c.get("type_line", ""),
                              _join_faces(c, "oracle_text"), _join_faces(c, "flavor_text"), c.get("keywords", []),
                              c.get("legalities", {}), order)
    for oid, c in sorted(cards.items(), key=lambda kv: kv[1].name):
        for s in c.prints:
            sets[s].cards.append(oid)
    tags: dict[str, set[str]] = {}
    with gzip.open(root / FILES["tags"][0], "rt") as f:
        for line in f:
            t = json.loads(line)
            tags[t["slug"]] = {x["oracle_id"] for x in t.get("taggings", [])}
    return World(cards, {k: v for k, v in sets.items() if v.cards}, tags)


# ------------------------------------------------------------------------------------------------ pages

def card_page(w: World, c: Card) -> str:
    s = w.first_set(c)
    lines = [c.name, f"Mana cost: {c.mana_cost or 'none'}. Type: {c.type_line}.", f"Rules text: {c.text or '(none)'}"]
    if c.flavor:
        lines.append(f"Flavour text: {c.flavor}")
    lines.append(f"First printed in {s.name} ({s.released[:4]}).")
    return "\n".join(lines)


def set_page(w: World, s: MTGSet, only: set[str] | None = None) -> str:
    oids = [o for o in s.cards if only is None or o in only]
    head = f"{s.name} ({s.code.upper()})\nReleased {s.released}. Set type: {s.set_type.replace('_', ' ')}."
    scope = "Cards printed in this set" if only is None else "Cards in this collection that were printed in this set"
    return f"{head}\n{scope} ({len(oids)}): " + "; ".join(w.cards[o].name for o in oids) + "."


def format_page(w: World, fmt: str) -> str:
    out = [f"{fmt.capitalize()}: banned and restricted cards (as of {SNAPSHOT})"]
    for status in ("banned", "restricted"):
        names = sorted(c.name for c in w.cards.values() if c.legalities.get(fmt) == status)
        if names or status == "banned":
            out.append(f"Cards {status} in {fmt.capitalize()} ({len(names)}): " + "; ".join(names) + ".")
    out.append(f"Every other card that is legal in {fmt.capitalize()} by its set may be played.")
    return "\n".join(out)


def _doc_id(prefix: str, key: str) -> str:
    return f"{prefix}-{key}"


def collection(w: World) -> list[dict]:
    """Every page of the setting-C collection: one per card, one per set, one per format."""
    docs = [{"id": _doc_id("card", c.oid[:8]), "title": c.name, "text": card_page(w, c), "card": c.name}
            for c in sorted(w.cards.values(), key=lambda c: c.name)]
    docs += [{"id": _doc_id("set", s.code), "title": f"{s.name} (set)", "text": set_page(w, s)}
             for s in sorted(w.sets.values(), key=lambda s: s.released)]
    docs += [{"id": _doc_id("format", f), "title": f"{f.capitalize()} banned and restricted list",
              "text": format_page(w, f)} for f in FORMATS]
    return docs


# ------------------------------------------------------------------------------------------------ tasks

def _text(c: Card) -> str:
    return f"{c.text} {c.type_line}".lower()


SCOPE = ("Count only cards printed on paper (no tokens, emblems, art cards, Un-set or digital-only cards), and give "
         "each card's full English name.")

DEF_REMOVAL = (
    "A card counts if at least one of its abilities or effects can remove a permanent an opponent controls from the "
    "battlefield: by destroying or exiling it, returning it to its owner's hand or library, making its controller "
    "sacrifice it, or dealing damage to it or giving it -X/-X if it is a creature, planeswalker or battle (any "
    "amount; fight and \"bite\" effects and effects that hit every creature count). Effects that only tap a "
    "permanent, counter a spell, or affect cards that are not on the battlefield do not count.")
DEF_PHYREXIA = (
    "A card counts if its name, type line, rules text or flavour text refers to Phyrexia or the Phyrexians: the "
    "words Phyrexia or Phyrexian (including the Phyrexian creature type), compleation or compleated, glistening "
    "oil, the Phyrexian invasion, Phyrexian sleeper agents, or a named character who is a Phyrexian or a Phyrexian "
    "sleeper agent (for example Sheoldred). Phyrexian mana symbols alone do not count.")

SEMANTIC = {"mtg-sem-removal-one": ("one", DEF_REMOVAL), "mtg-sem-phyrexia-dmu": ("dmu", DEF_PHYREXIA)}


def tasks(w: World, labels: dict[str, set[str]] | None = None) -> list[dict]:
    """The six MTG pilot tasks. labels maps a semantic task id to its adjudicated gold oracle ids."""
    labels = labels or {}
    cards = sorted(w.cards.values(), key=lambda c: c.name)
    basic = lambda c: c.type_line.startswith("Basic")  # noqa: E731
    out = []

    def add(tid, ctype, question, gold, pool, tables, pages, definition=None, provisional=False, **meta):
        gold, pool = sorted(gold), sorted(set(pool) | set(gold))
        out.append({"id": tid, "domain": "mtg", "ctype": ctype, "question": question, "definition": definition,
                    "gold": [w.cards[o].name for o in sorted(gold, key=lambda o: w.cards[o].name)],
                    "gold_ids": sorted(gold), "pool": pool, "tables": tables, "pages": pages,
                    "provisional": provisional, "meta": {"n_gold": len(gold), "n_pool": len(pool), **meta}})

    def fill(rng, gold, hard, n):
        hard = [o for o in hard if o not in gold]
        rng.shuffle(hard)
        pool = set(gold) | set(hard[: max(0, (n - len(gold)) * 2 // 3)])
        rest = [c.oid for c in cards if c.oid not in pool]
        pool |= set(rng.sample(rest, max(0, n - len(pool))))
        return pool

    rng = random.Random(0)
    gold = {c.oid for c in cards if "Toxic" in c.keywords}
    near = [c.oid for c in cards if re.search(r"poison|infect|corrupted", _text(c))
            or set(c.prints) & {"one", "mom", "mat", "onc", "moc"}]
    add("mtg-exp-toxic", "explicit", "List every Magic: The Gathering card that has the toxic keyword ability. " + SCOPE,
        gold, fill(rng, gold, near, 400), ["cards"], ["cards"])

    gold = {c.oid for c in cards if "proliferate" in c.text.lower()}
    near = [c.oid for c in cards if "counter on" in c.text.lower() or "counters on" in c.text.lower()]
    add("mtg-exp-proliferate", "explicit",
        "List every Magic: The Gathering card whose rules text contains the word \"proliferate\". " + SCOPE,
        gold, fill(rng, gold, near, 450), ["cards"], ["cards"])

    nph = [o for o in w.sets["nph"].cards if not basic(w.cards[o])]
    gold = {o for o in nph if any(w.sets[s].released >= "2020-01-01" and w.sets[s].set_type in REPRINT_SET_TYPES
                                  for s in w.cards[o].prints)}
    near = [o for s in ("som", "mbs") for o in w.sets[s].cards if not basic(w.cards[o])]
    pool = set(nph) | set(rng.sample(sorted(set(near) - set(nph)), 150))
    add("mtg-rel-nph-reprints", "relational",
        "List every card from New Phyrexia (2011) that was reprinted in at least one set released on or after "
        "1 January 2020, counting only expansion, core, masters, draft-innovation and commander sets (not "
        "promotional products, boxed products or Secret Lair). Leave out basic lands. " + SCOPE,
        gold, pool, ["cards", "printings", "sets"], ["cards", "sets"])

    gold = {c.oid for c in cards if c.legalities.get("modern") == "banned" and c.legalities.get("legacy") == "legal"}
    near = [c.oid for c in cards if any(c.legalities.get(f) in ("banned", "restricted") for f in FORMATS)]
    add("mtg-rel-modern-banned", "relational",
        f"List every card that is banned in Modern but legal in Legacy (as of {SNAPSHOT}). " + SCOPE,
        gold, fill(rng, gold, near, 300), ["cards", "legality"], ["cards", "formats"])

    for tid, (code, definition) in SEMANTIC.items():
        s = w.sets[code]
        pool = set(s.cards)
        what = "can remove a permanent an opponent controls" if "removal" in tid else "is related to Phyrexia"
        add(tid, "semantic", f"List every card in {s.name} ({s.released[:4]}) that {what}. Definition: {definition} "
            + SCOPE, labels.get(tid, set()), pool, ["cards"], ["cards"], definition=definition,
            provisional=tid not in labels, set=code)
    return out


def aliases(w: World) -> dict[str, str]:
    """Face names of multi-face cards -> full name, for scoring (normalised by score.norm)."""
    from ..score import norm

    out = {}
    for c in w.cards.values():
        for f in c.faces:
            out.setdefault(norm(f), norm(c.name))
    return out
