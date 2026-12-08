"""The fully crossed answer-size experiment (proposal v2, section 7).

Answer size g and table size N vary independently: every g in G is crossed with every N in N_ROWS, with
`per_cell` independent tables per cell. Each table is a fresh employees table with a random 5-digit ID per row;
exactly g rows, at random positions, are in the target department. The model lists the IDs, which keeps a
500-item answer to about 3,000 output tokens. Questions are ordered seed by seed, so a run that stops early
still covers the whole grid at a smaller number of tables per cell.
"""
from __future__ import annotations

from ..schema import Benchmark, Question, lit, run_sql
from ..synth import DEPARTMENTS, ROLES, Table
from .common import Ctx

G = [5, 10, 20, 50, 100, 200, 500]
N_ROWS = [1000, 2000, 4000]


def id_table(ctx: Ctx, tid: str, n: int) -> Table:
    rng = ctx.rng
    cities = ctx.nm.cities(10)
    ids = rng.sample(range(10_000, 100_000), n)
    rows = [[i, name, rng.choice(DEPARTMENTS), rng.choice(ROLES), rng.choice(cities),
             rng.randrange(40_000, 200_001, 1_000), rng.randint(0, 30), rng.randint(2005, 2024)]
            for i, name in zip(ids, ctx.nm.people(n))]
    cols = ["id", "name", "department", "role", "city", "salary", "years_experience", "hire_year"]
    return Table(tid, "employees", cols, rows, "id")


def build_sizegrid(seed: int = 0, per_cell: int = 5) -> Benchmark:
    ctx = Ctx(seed)
    for rep in range(per_cell):
        for n_rows in N_ROWS:
            for g in G:
                qid = f"size-g{g:03d}-n{n_rows}-s{rep}"
                t = ctx.table(id_table(ctx, f"{qid}.employees", n_rows))
                target = ctx.rng.choice(DEPARTMENTS)
                ci = t.columns.index("department")
                pos = sorted(ctx.rng.sample(range(n_rows), g))
                chosen, others = set(pos), [d for d in DEPARTMENTS if d != target]
                for i, r in enumerate(t.rows):
                    r[ci] = target if i in chosen else (r[ci] if r[ci] != target else ctx.rng.choice(others))
                sql = f"SELECT id FROM employees WHERE department = {lit(target)}"
                gold = sorted(run_sql([t], sql))
                assert len(gold) == g
                ctx.add(Question(
                    id=qid, op="enumeration", setting="context", subtype="sizegrid", answer_type="set",
                    fields=["employee ID"],
                    question=f"List the IDs of all employees whose department is {target}.",
                    fmt="csv", tables=[t.id], sql=sql, gold=gold, universe=[{"table": t.id, "col": "id"}],
                    meta={"n_gold": g, "n_rows": n_rows, "rep": rep, "domain": "employees",
                          "gold_positions": [round(p / n_rows, 4) for p in pos]}))
    bench = Benchmark(ctx.questions, ctx.tables)
    from ..prompts import context_text

    for q in bench.questions:
        q.meta["context_chars"] = len(context_text(q, bench))
    return bench
