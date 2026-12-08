"""Tables and numbers for report/status.tex, generated from the phase-2 results so the text cannot drift.

  .venv/bin/python report/make_status.py

Reads results/sizegrid_v1 and results/pilot_v1 through the analysis scripts, and data/realworld_v1. Writes
report/generated/status_*.tex.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

from relcomplete.gen.sizegrid import G, N_ROWS
from relcomplete.schema import Benchmark

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "report" / "generated"


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SHORT = {
    "mtg-exp-toxic": "every card with the toxic keyword",
    "mtg-exp-proliferate": "every card whose rules text says ``proliferate''",
    "mtg-rel-nph-reprints": "every New Phyrexia card reprinted in a main set since 2020",
    "mtg-rel-modern-banned": "every card banned in Modern but legal in Legacy",
    "mtg-sem-removal-one": "every \\emph{Phyrexia: All Will Be One} card that can remove an opponent's permanent",
    "mtg-sem-phyrexia-dmu": "every \\emph{Dominaria United} card related to Phyrexia (written definition)",
    "pub-exp-liang-2023": "every Percy Liang paper with a 2023 version",
    "pub-rel-liang-manning": "every paper co-authored by Liang and Manning, 2018--2025",
    "pub-sem-liang-benchmarks": "every Liang paper (2020--2025) that introduces a benchmark or dataset",
}


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def odds(w, se, j) -> tuple[str, str]:
    return f"{np.exp(w[j]):.2f}", f"{np.exp(w[j] - 1.96 * se[j]):.2f}--{np.exp(w[j] + 1.96 * se[j]):.2f}"


def sizegrid(macros: list[str]) -> None:
    """Per model: missed share by cell, beta-binomial odds ratios, collapsed answers. Haiku's macros also unsuffixed."""
    sg = _module("sizegrid")
    every = sg.load(ROOT / "results" / "sizegrid_v1", Benchmark.load(ROOT / "data" / "sizegrid_v1"))
    present = [m for m in MODELS if m in set(every.model)]
    lines = ["\\begin{tabular}{@{}ll" + "r" * len(G) + "@{}}", "\\toprule",
             "Model & $N$ & " + " & ".join(f"$g={g}$" for g in G) + " \\\\", "\\midrule"]
    for k, model in enumerate(present):
        d = every[every.model == model]
        bad = int((~d.ok | d.truncated).sum())
        d = d[d.ok & ~d.truncated]
        per = d.groupby(["g", "N"]).size()
        for i, n in enumerate(N_ROWS):
            cells = []
            for g in G:
                c = d[(d.g == g) & (d.N == n)]
                rate = c.missed.sum() / (g * len(c))
                cells.append(f"{100 * rate:.1f}\\% \\scriptsize({c.exact.sum()}/{len(c)})")
            lines.append((f"{MODELS[model]} 5.5" if i == 0 else "") + f" & {n:,} & " + " & ".join(cells) + " \\\\")
        if k < len(present) - 1:
            lines.append("\\midrule")
        f = sg.fit(d)
        m, it = f["main"], f["interaction"]
        collapsed = d[(d.g - d.missed) < d.g / 2]
        fs = sg.fit(d[(d.g - d.missed) >= d.g / 2])["main"] if len(collapsed) else m
        big = d[(d.N == 4000) & (d.g == 500)]
        small = d[d.N == 1000]
        small_big = d[(d.N == 1000) & (d.g == 500)]
        out = []
        for name, (w, se, j) in {"sgORg": (m["w"], m["se"], 1), "sgORN": (m["w"], m["se"], 2),
                                 "sgIntG": (it["w"], it["se"], 1), "sgIntN": (it["w"], it["se"], 2),
                                 "sgIntGN": (it["w"], it["se"], 3), "sgSensG": (fs["w"], fs["se"], 1),
                                 "sgSensN": (fs["w"], fs["se"], 2)}.items():
            v, ci = odds(w, se, j)
            out += [(name, v), (name + "CI", ci)]
        out += [("sgCollapsed", len(collapsed)), ("sgSensRho", f"{fs['rho']:.3f}"),
                ("sgCollapsedWhat", "; ".join(f"{r.g - r.missed} of {r.g} items" for r in collapsed.itertuples())
                 or "none"),
                ("sgMissSmallBig", int(small_big.missed.sum())), ("sgItemsSmallBig", f"{small_big.g.sum():,}"),
                ("sgAnswers", len(d)), ("sgBad", bad), ("sgPerMin", per.min()), ("sgPerMax", per.max()),
                ("sgRho", f"{m['rho']:.3f}"), ("sgMissBig", f"{100 * big.missed.sum() / big.g.sum():.0f}"),
                ("sgExactBig", int(big.exact.sum())),
                ("sgMissSmall", f"{100 * small.missed.sum() / small.g.sum():.1f}"),
                ("sgTokens", f"{d.input_tokens.sum() / 1e6:.1f}"), ("sgOutTokens", f"{d.output_tokens.sum() / 1e6:.2f}"),
                ("sgWrong", int(d.wrong.sum() + d.made_up.sum())),
                ("sgMissed", int(d.missed.sum())), ("sgItems", f"{int(d.g.sum()):,}"),
                ("sgExact", int(d.exact.sum())), ("sgCost", f"{d.cost_usd.sum():.0f}"),
                ("sgBigLens", ", ".join(str(int(x)) for x in sorted(big.n_pred)))]
        macros += [macro(n + MODELS[model], v) for n, v in out]
        if MODELS[model] == "Haiku":
            macros += [macro(n, v) for n, v in out]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "status_sizegrid.tex").write_text("\n".join(lines) + "\n")


def pilot(macros: list[str]) -> None:
    pa = _module("pilot")
    every = pa.load(ROOT / "results" / "pilot_v1")
    d = every[(every["sample"] == 0) & (every.model == "claude-cli/claude-haiku-5-5")]
    tasks = [json.loads(line) for line in open(ROOT / "data" / "realworld_v1" / "tasks.jsonl")]
    settings = [s for s in ["P", "A", "B", "C", "C2"] if s in set(d.setting)]
    head = {"P": "P memory", "A": "A tables", "B": "B pages", "C": "C search", "C2": "C, index v2"}
    lines = ["\\begin{tabularx}{\\linewidth}{@{}Yr" + "c" * len(settings) + "@{}}", "\\toprule",
             "Task & $|$gold$|$ & " + " & ".join(head[s] for s in settings) + " \\\\", "\\midrule"]
    for t in tasks:
        cells = []
        for s in settings:
            r = d[(d.task == t["id"]) & (d.setting == s)]
            if r.empty:
                cells.append("")
                continue
            r = r.iloc[0]
            cells.append(f"{r.recall:.2f}" + ("\\,\\checkmark" if r.exact else ""))
        lines.append(f"{t['ctype'][:3]}.: {SHORT[t['id']]} & {t['meta']['n_gold']} & " + " & ".join(cells) + " \\\\")
    summ = d[d.ok].groupby("setting").agg(recall=("recall", "mean"), exact=("exact", "sum"), n=("exact", "size"),
                                          tokens=("input_tokens", "sum"))
    lines += ["\\midrule", "Mean recall (exact answers) & & " + " & ".join(
        f"{summ.loc[s, 'recall']:.2f} ({int(summ.loc[s, 'exact'])}/{int(summ.loc[s, 'n'])})" for s in settings)
        + " \\\\", "\\bottomrule", "\\end{tabularx}"]
    (GEN / "status_pilot.tex").write_text("\n".join(lines) + "\n")
    w = pa.mtg.load()
    by_id = {t["id"]: t for t in tasks}
    for s in ("C", "C2"):
        c = d[(d.setting == s) & d.ok]
        if c.empty:
            continue
        rows, never, omitted, early, lost, named = [], 0, 0, 0, 0, 0
        for t in tasks:
            r = c[c.task == t["id"]]
            if r.empty:
                continue
            r = r.iloc[0]
            ev = {pa.norm(x) for x in pa.evidence(w, by_id[t["id"]], r.transcript)}
            missed = [pa.norm(x) for x in r.missed]
            lost_ev = sum(x in ev for x in missed)
            seen = {pa.norm(x) for x in (r.encountered or [])}
            named += sum(x in seen and x not in ev for x in missed)
            never += len(missed) - lost_ev
            omitted += lost_ev
            lost += len(missed)
            is_early = r.calls < r.budget and not r.exact
            early += is_early
            est = "--" if r.estimated_total is None else f"{r.estimated_total:.0f}"
            rows.append(f"{t['ctype'][:3]}.: {SHORT[t['id']]} & {r.n_gold} & {r.tp} & {len(missed) - lost_ev} & "
                        f"{lost_ev} & {r.wrong + r.made_up} & {int(r.calls)} & {est} \\\\")
        lines = ["\\begin{tabularx}{\\linewidth}{@{}Yrrrrrrr@{}}", "\\toprule",
                 "Task & gold & found & never shown & shown, left out & wrong & calls & agent's estimate \\\\",
                 "\\midrule", *rows, "\\bottomrule", "\\end{tabularx}"]
        (GEN / f"status_search_{s}.tex").write_text("\n".join(lines) + "\n")
        tag = "One" if s == "C" else "Two"
        for tid, short in (("mtg-sem-phyrexia-dmu", "Phy"), ("mtg-rel-nph-reprints", "Nph")):
            r = c[c.task == tid].iloc[0]
            macros += [macro(f"srch{tag}{short}Found", r.tp), macro(f"srch{tag}{short}Calls", int(r.calls)),
                       macro(f"srch{tag}{short}Est", "--" if r.estimated_total is None else f"{r.estimated_total:.0f}")]
            macros += [macro(f"gold{short}", r.n_gold)] if tag == "One" else []
        macros += [macro(f"srch{tag}Never", never), macro(f"srch{tag}Omitted", omitted),
                   macro(f"srch{tag}Lost", lost), macro(f"srch{tag}Early", early), macro(f"srch{tag}Runs", len(rows)),
                   macro(f"srch{tag}Named", named)]
    for s in settings:
        tag = {"P": "P", "A": "A", "B": "B", "C": "C", "C2": "Ctwo"}[s]
        macros += [macro(f"pilotRecall{tag}", f"{summ.loc[s, 'recall']:.2f}"),
                   macro(f"pilotExact{tag}", int(summ.loc[s, "exact"])),
                   macro(f"pilotTokens{tag}", f"{summ.loc[s, 'tokens'] / 1e6:.1f}")]
    c2 = every[(every.setting == "C2") & (every.model == "claude-cli/claude-haiku-5-5") & every.ok]
    if c2["sample"].nunique() > 1:
        lines = ["\\begin{tabularx}{\\linewidth}{@{}Yrrrrrr@{}}", "\\toprule",
                 "& \\multicolumn{3}{c}{sample 1} & \\multicolumn{3}{c@{}}{sample 2} \\\\",
                 "Task & recall & calls & estimate & recall & calls & estimate \\\\", "\\midrule"]
        for t in tasks:
            cells = []
            for k in (0, 1):
                r = c2[(c2.task == t["id"]) & (c2["sample"] == k)]
                if r.empty:
                    cells += ["", "", ""]
                    continue
                r = r.iloc[0]
                est = "--" if r.estimated_total is None else f"{r.estimated_total:.0f}"
                cells += [f"{r.recall:.2f}" + ("\\,\\checkmark" if r.exact else ""), f"{int(r.calls)}", est]
            lines.append(f"{t['ctype'][:3]}.: {SHORT[t['id']]} & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabularx}"]
        (GEN / "status_search_repeat.tex").write_text("\n".join(lines) + "\n")
        both = c2.pivot_table(index="task", columns="sample", values="recall").dropna()
        macros += [macro("ctwoRepPairs", len(both)), macro("ctwoRecallSOne", f"{both[0].mean():.2f}"),
                   macro("ctwoRecallSTwo", f"{both[1].mean():.2f}"),
                   macro("ctwoRepMaxDiff", f"{(both[0] - both[1]).abs().max():.2f}")]
    rep = every[every.setting.isin(["A", "B"])].pivot_table(index=["setting", "task"], columns="sample",
                                                             values="recall").dropna()
    if not rep.empty:
        macros += [macro("repPairs", len(rep)), macro("repSame", int((rep[0] == rep[1]).sum())),
                   macro("repMaxDiff", f"{(rep[0] - rep[1]).abs().max():.2f}")]


MODELS = {"claude-cli/claude-haiku-5-5": "Haiku", "claude-cli/claude-sonnet-5-5": "Sonnet",
          "claude-cli/claude-opus-5-5": "Opus"}


def search_stats(pa, w, tasks, c) -> dict:
    """Totals over the search runs in c: items lost, never shown, named but never opened, shown and left out."""
    by_id = {t["id"]: t for t in tasks}
    out = {"lost": 0, "never": 0, "named": 0, "omitted": 0, "early": 0, "runs": 0}
    for t in tasks:
        r = c[c.task == t["id"]]
        if r.empty:
            continue
        r = r.iloc[0]
        ev = {pa.norm(x) for x in pa.evidence(w, by_id[t["id"]], r.transcript)}
        seen = {pa.norm(x) for x in (r.encountered or [])}
        missed = [pa.norm(x) for x in r.missed]
        shown = sum(x in ev for x in missed)
        out["lost"] += len(missed)
        out["omitted"] += shown
        out["never"] += len(missed) - shown
        out["named"] += sum(x in seen and x not in ev for x in missed)
        out["early"] += bool(r.calls < r.budget and not r.exact)
        out["runs"] += 1
    return out


def models(macros: list[str]) -> None:
    """Mean recall by model and setting, the semantic tasks apart (Sonnet and Opus made their gold labels)."""
    pa = _module("pilot")
    every = pa.load(ROOT / "results" / "pilot_v1")
    d = every[(every["sample"] == 0) & every.ok]
    tasks = [json.loads(line) for line in open(ROOT / "data" / "realworld_v1" / "tasks.jsonl")]
    sem = {t["id"] for t in tasks if t["ctype"] == "semantic"}
    cols = [("P", "P"), ("A", "A"), ("B", "B"), ("C2", "Ctwo")]
    present = [m for m in MODELS if m in set(d.model)]
    lines = ["\\begin{tabular}{@{}l" + "cc" * len(cols) + "c@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in
                                ["P memory", "A tables", "B pages", "C search (v2)"]) + " & \\\\",
             "Model & " + " & ".join(["expl./rel.", "sem."] * len(cols)) + " & exact (A--C) \\\\", "\\midrule"]
    w = pa.mtg.load()
    for m in present:
        cells, exact, n_exact = [], 0, 0
        for s, tag in cols:
            r = d[(d.model == m) & (d.setting == s)]
            for grp, part in (("Er", r[~r.task.isin(sem)]), ("Sem", r[r.task.isin(sem)])):
                v = f"{part.recall.mean():.2f}" if len(part) else "--"
                cells.append(v if len(part) == (2 if grp == "Sem" else 4) else (v + "*" if len(part) else "--"))
                if len(part):
                    macros.append(macro(f"modelRecall{MODELS[m]}{tag}{grp}", f"{part.recall.mean():.2f}"))
            if s != "P":
                exact += int(r.exact.sum())
                n_exact += len(r)
        lines.append(f"{MODELS[m]} 5.5 & " + " & ".join(cells) + f" & {exact}/{n_exact} \\\\")
        macros += [macro(f"modelExact{MODELS[m]}", exact), macro(f"modelExactN{MODELS[m]}", n_exact)]
        c = d[(d.model == m) & (d.setting == "C2")]
        if len(c) == len(tasks):
            st = search_stats(pa, w, tasks, c)
            macros += [macro(f"srch{MODELS[m]}{k.capitalize()}", v) for k, v in st.items()]
            for tid, short in (("mtg-sem-phyrexia-dmu", "Phy"), ("mtg-rel-nph-reprints", "Nph"),
                               ("mtg-sem-removal-one", "Rem")):
                r = c[c.task == tid].iloc[0]
                macros += [macro(f"srch{MODELS[m]}{short}Found", r.tp), macro(f"srch{MODELS[m]}{short}Calls", int(r.calls)),
                           macro(f"srch{MODELS[m]}{short}Est", "--" if r.estimated_total is None
                                 else f"{r.estimated_total:.0f}")]
            macros.append(macro(f"pilotTokens{MODELS[m]}", f"{d[d.model == m].input_tokens.sum() / 1e6:.1f}"))
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / "status_models.tex").write_text("\n".join(lines) + "\n")
    macros.append(macro("nModelsPilot", len(present)))


def web(macros: list[str]) -> None:
    """Live web search (a finding, not a setting): recall per task, calls made, and use of Scryfall's own search."""
    from relcomplete.realworld import settings
    pa = _module("pilot")
    ctx = pa._context()
    tasks = [json.loads(line) for line in open(ROOT / "data" / "realworld_v1" / "tasks.jsonl")]
    for path in sorted((ROOT / "results" / "pilot_v1" / "web").glob("*__W.jsonl")):
        recs = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("text") is not None:
                recs[r["id"]] = r
        if len(recs) < len(tasks):
            continue
        tag = MODELS[next(iter(recs.values()))["model"]]
        lines = ["\\begin{tabularx}{\\linewidth}{@{}Yrrrr@{}}", "\\toprule",
                 "Task & recall & precision & calls & Scryfall searches \\\\", "\\midrule"]
        rec_sum, exact, scry_runs = 0.0, 0, 0
        for t in tasks:
            r = recs[t["id"]]
            m = settings.score(ctx["tasks"][t["id"]], r["text"], ctx["universe"], ctx["alias"])
            scry = sum("scryfall.com/search" in json.dumps(c.get("input")) for c in r["calls"])
            rec_sum += m["recall"]
            exact += bool(m["exact"])
            scry_runs += scry > 0
            lines.append(f"{t['ctype'][:3]}.: {SHORT[t['id']]} & {m['recall']:.2f}" + ("\\,\\checkmark" if m["exact"]
                         else "") + f" & {m['precision']:.2f} & {len(r['calls'])} & {scry} \\\\")
        lines += ["\\bottomrule", "\\end{tabularx}"]
        (GEN / f"status_web_{tag}.tex").write_text("\n".join(lines) + "\n")
        macros += [macro(f"web{tag}Recall", f"{rec_sum / len(tasks):.2f}"), macro(f"web{tag}Exact", exact),
                   macro(f"web{tag}ScryRuns", scry_runs)]


def gold(macros: list[str]) -> None:
    tasks = [json.loads(line) for line in open(ROOT / "data" / "realworld_v1" / "tasks.jsonl")]
    tasks += [json.loads(line) for line in open(ROOT / "data" / "realworld_v1" / "tasks_pubs.jsonl")]
    lines = ["\\begin{tabularx}{\\linewidth}{@{}llYrl@{}}", "\\toprule",
             "Domain & Type & Question & $|$gold$|$ & Ground truth \\\\",
             "\\midrule"]
    for t in tasks:
        lab = t["meta"].get("labels")
        if lab:
            src = f"2 judges on {lab['n_labelled']}, $\\kappa = {lab['kappa']:.2f}$"
        elif t["domain"] == "mtg":
            src = "query on the snapshot"
        else:
            src = "OpenAlex filter, merged"
        dom = "MTG" if t["domain"] == "mtg" else "Papers"
        lines.append(f"{dom} & {t['ctype']} & {SHORT[t['id']]} & {t['meta']['n_gold']} & {src} \\\\")
    lines += ["\\bottomrule", "\\end{tabularx}"]
    (GEN / "status_gold.tex").write_text("\n".join(lines) + "\n")
    macros.append(macro("nRealTasks", len(tasks)))


def main() -> None:
    macros: list[str] = []
    sizegrid(macros)
    pilot(macros)
    models(macros)
    web(macros)
    gold(macros)
    (GEN / "status_numbers.tex").write_text("\n".join(macros) + "\n")
    print("\n".join(macros))


if __name__ == "__main__":
    main()
