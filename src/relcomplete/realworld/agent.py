"""Setting C: a search agent over a controlled collection with hidden ground truth.

The agent sees only the question and two tools, used through a plain-text protocol so every backend (including
the Claude Code CLI) runs the same loop: each turn ends with one JSON action,
  {"action": "search", "query": "...", "page": 1}   10 results per page: id, title, snippet
  {"action": "read", "id": "..."}                   the full page
  {"action": "answer", "answer": [...], "estimated_total": n}
It has a budget of tool calls and decides itself when to stop. Every tool output is kept, so each gold item can be
classed afterwards as never encountered, encountered but omitted, or returned.
"""
from __future__ import annotations

import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from ..models import Client

PER_PAGE = 10
SNIPPET = 400

SYSTEM = ("You are a research agent. You find information with the tools described by the user and answer "
          "precisely. End every message with exactly one JSON action and nothing after it.")


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class Index:
    """BM25 over the collection.

    version 1: BM25 over title + text. Long pages (a set page lists hundreds of cards) rank low even for a query
    that is exactly their title.
    version 2: version 1's score plus twice a BM25 score over titles alone, so a page is found by its name.
    Introduced after the pilot's first search runs; both are kept.
    """

    def __init__(self, docs: list[dict], version: int = 1):
        self.docs = docs
        self.by_id = {d["id"]: d for d in docs}
        self.version = version
        self.bm25 = BM25Okapi([_tokens(d["title"] + " " + d["text"]) for d in docs])
        self.titles = BM25Okapi([_tokens(d["title"]) for d in docs]) if version == 2 else None

    def scores(self, query: str) -> np.ndarray:
        q = _tokens(query)
        s = self.bm25.get_scores(q)
        return s + 2 * self.titles.get_scores(q) if self.titles is not None else s

    def search(self, query: str, page: int = 1) -> tuple[str, list[str]]:
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")
        hits = order[scores[order] > 0][(page - 1) * PER_PAGE: page * PER_PAGE]
        if len(hits) == 0:
            return f'No results for "{query}" (page {page}).', []
        lines = [f'Results for "{query}" (page {page}):']
        for i in hits:
            d = self.docs[i]
            body = d["text"] if len(d["text"]) <= SNIPPET else d["text"][:SNIPPET] + " ... [read for the full page]"
            head = "" if body.startswith(d["title"]) else f"{d['title']}\n"
            lines.append(f"[{d['id']}] {head}{body}")
        return "\n\n".join(lines), [self.docs[i]["id"] for i in hits]

    def read(self, doc_id: str) -> tuple[str, list[str]]:
        d = self.by_id.get(doc_id.strip())
        if d is None:
            return f"No page with id {doc_id}.", []
        return f"[{d['id']}] {d['title']}\n{d['text']}", [d["id"]]


def instructions(question: str, budget: int, topic: str) -> str:
    return (f"You can search a collection of {topic} pages. Tools, used by ending your message with one JSON "
            "action:\n"
            '  {"action": "search", "query": "<keywords>", "page": <1, 2, ...>}  returns 10 results per page '
            "(BM25 keyword search; ask for later pages to see more)\n"
            '  {"action": "read", "id": "<page id>"}  returns the full page\n'
            '  {"action": "answer", "answer": ["<item>", ...], "estimated_total": <number>}  ends the task; '
            "estimated_total is how many items you believe satisfy the question in total, including any you did "
            "not find\n"
            f"You have a budget of {budget} search and read calls. Stop when you are confident your answer is "
            "complete, or when the budget runs out.\n\n"
            f"Question: {question}")


def tokens(u: dict) -> tuple[int, int]:
    """(input, output) tokens of one call, for OpenAI-style and Claude Code usage records."""
    if "prompt_tokens" in u:
        return u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0
    inp = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return inp, u.get("output_tokens") or 0


def parse_action(text: str | None) -> dict | None:
    if not text:
        return None
    s = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    for i in reversed([m.start() for m in re.finditer(r"\{", s)]):
        try:
            obj, _ = dec.raw_decode(s, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("action") in ("search", "read", "answer"):
            return obj
    return None


def encountered(gold: list[str], transcript: list[dict]) -> list[str]:
    """Gold items whose name appears (as whole words) in any tool output or prompt the agent was shown."""
    seen = "\n".join(m["content"] for m in transcript[2:] if m["role"] == "user").lower()
    return [g for g in gold if re.search(r"(?<![a-z0-9])" + re.escape(g.lower()) + r"(?![a-z0-9])", seen)]


def run(client: Client, model: str, question: str, index: Index, budget: int = 30, topic: str = "reference",
        repeat: int = 0) -> dict:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instructions(question, budget, topic)}]
    steps, calls, usage, final = [], 0, {"input_tokens": 0, "output_tokens": 0}, None
    error = None
    for _ in range(budget + 6):
        r = client.complete(model, msgs, repeat=repeat)
        i, o = tokens(r.get("usage") or {})
        usage["input_tokens"] += i
        usage["output_tokens"] += o
        text = r.get("text")
        if text is None:
            error = r.get("error") or r.get("finish_reason") or "no text"
            break
        msgs.append({"role": "assistant", "content": text})
        act = parse_action(text)
        if act is None:
            steps.append({"action": None})
            msgs.append({"role": "user", "content": "No valid JSON action found. End your message with one JSON "
                                                    "action."})
            continue
        if act["action"] == "answer":
            final = text
            steps.append({"action": "answer"})
            break
        if calls >= budget:
            msgs.append({"role": "user", "content": "The budget is used up. Give your final answer now with the "
                                                    '"answer" action.'})
            steps.append({"action": act["action"], "refused": True})
            continue
        calls += 1
        if act["action"] == "search":
            try:
                page = max(1, int(act.get("page") or 1))
            except (TypeError, ValueError):
                page = 1
            obs, ids = index.search(str(act.get("query", "")), page)
        else:
            obs, ids = index.read(str(act.get("id", "")))
        steps.append({"action": act["action"], "query": act.get("query"), "page": act.get("page"),
                      "id": act.get("id"), "shown": ids})
        msgs.append({"role": "user", "content": f"{obs}\n\n[{calls} of {budget} calls used]"})
    return {"text": final, "error": error if final is None else None, "calls": calls, "turns": len(steps),
            "steps": steps, "usage": usage, "transcript": msgs}
