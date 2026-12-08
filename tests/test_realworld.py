"""Proposal v2 code: the crossed size grid, the search agent, and real-world scoring."""
import json
from pathlib import Path

import pytest

from relcomplete.gen.sizegrid import G, N_ROWS, build_sizegrid
from relcomplete.models import transcript
from relcomplete.realworld import agent, mtg, settings
from relcomplete.schema import Benchmark, run_sql
from relcomplete.score import norm

SNAP = Path("data/external/scryfall") / mtg.SNAPSHOT


@pytest.fixture(scope="module")
def grid():
    return build_sizegrid(seed=0, per_cell=1)


def test_sizegrid_crosses_every_cell_with_exact_gold(grid):
    cells = {(q.meta["n_gold"], q.meta["n_rows"]) for q in grid.questions}
    assert cells == {(g, n) for g in G for n in N_ROWS}
    for q in grid.questions:
        t = grid.tables_for(q)[0]
        assert len(t.rows) == q.meta["n_rows"] and len(set(t.col("id"))) == len(t.rows)
        assert sorted(run_sql([t], q.sql)) == q.gold and len(q.gold) == q.meta["n_gold"]


def test_sizegrid_matches_saved_data(grid):
    path = Path("data/sizegrid_v1")
    if not path.exists():
        pytest.skip("data/sizegrid_v1 not built")
    saved = Benchmark.load(path)
    for a, b in zip(grid.questions, saved.questions):  # seed-by-seed order: the first cell set is the same
        assert (a.id, a.question, a.gold) == (b.id, b.question, b.gold)


def test_cli_transcript_keeps_every_turn_in_order():
    turns = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A1"},
             {"role": "user", "content": "R1"}]
    s = transcript(turns)
    assert s.index("=== USER ===\nQ") < s.index("=== ASSISTANT ===\nA1") < s.index("=== USER ===\nR1")


DOCS = [{"id": f"card-{i}", "title": f"Card {i}", "text": f"Card {i}\nRules text: toxic {i}"} for i in range(25)]
DOCS.append({"id": "set-x", "title": "Set X", "text": "Set X\nCards: Card 1; Card 2; Card 30."})


def test_index_paginates_and_reports_no_results():
    idx = agent.Index(DOCS)
    _, p1 = idx.search("toxic", 1)
    _, p2 = idx.search("toxic", 2)
    _, p3 = idx.search("toxic", 3)
    assert len(p1) == 10 and len(p2) == 10 and len(p3) == 5 and not set(p1) & set(p2)
    assert idx.search("nothingmatches", 1)[1] == []
    assert idx.read("set-x")[1] == ["set-x"] and idx.read("missing")[1] == []


def test_parse_action_takes_the_last_action():
    assert agent.parse_action('think {"x": 1} then {"action": "search", "query": "a"}')["query"] == "a"
    assert agent.parse_action("no json here") is None


class Scripted:
    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def complete(self, model, msgs, repeat=0):
        self.calls.append(msgs)
        return {"text": self.texts.pop(0), "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def test_agent_loop_enforces_the_budget_and_keeps_evidence():
    acts = ['{"action": "search", "query": "toxic"}'] * 3 + ['{"action": "read", "id": "set-x"}',
                                                             '{"action": "answer", "answer": ["Card 1"]}']
    r = agent.run(Scripted(acts), "m", "Q?", agent.Index(DOCS), budget=2)
    assert r["calls"] == 2 and r["steps"][2].get("refused") and r["text"].endswith('["Card 1"]}')
    assert r["usage"] == {"input_tokens": 50, "output_tokens": 10}
    assert r["steps"][3].get("refused")  # the read came after the budget ran out, so Card 30 was never shown
    assert agent.encountered(["Card 1", "Card 30", "Card 99"], r["transcript"]) == ["Card 1"]


def test_real_world_scoring_maps_face_names():
    task = {"gold": ["Fable of the Mirror-Breaker // Reflection of Kiki-Jiki", "Ornithopter"]}
    universe = {norm(g) for g in task["gold"]} | {norm("Island")}
    alias = {norm("Fable of the Mirror-Breaker"): norm(task["gold"][0])}
    m = settings.score(task, json.dumps({"answer": ["Fable of the Mirror-Breaker", "Island", "Not A Card"]}),
                       universe, alias)
    assert (m["tp"], m["missing"], m["wrong"], m["made_up"], m["exact"]) == (1, 1, 1, 1, False)
    est = settings.score(task, '{"answer": ["Ornithopter"], "estimated_total": 12}', universe, alias)
    assert est["estimated_total"] == 12


@pytest.mark.skipif(not SNAP.exists(), reason="Scryfall snapshot not downloaded")
def test_mtg_gold_sets_follow_their_definitions():
    w = mtg.load()
    tasks = {t["id"]: t for t in mtg.tasks(w)}
    tox = tasks["mtg-exp-toxic"]
    assert all("Toxic" in w.by_name[n].keywords for n in tox["gold"]) and set(tox["gold_ids"]) <= set(tox["pool"])
    for t in tasks.values():  # pages never carry the facts a relational condition needs
        assert t["pool"] and set(t["gold_ids"]) <= set(t["pool"])
    page = mtg.card_page(w, w.by_name["Batterskull"])
    assert "Double Masters" not in page and "banned" not in page.lower()
