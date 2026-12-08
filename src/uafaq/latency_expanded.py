"""Latency of BM25 over the expanded query with same-session reference timings (PROTOCOL_SUPPLEMENT.md, section 3).

One query at a time on the full collection with warm models, on an otherwise idle machine. The time of an expanded
system is the generation of the hypothetical answer plus retrieval with the question followed by that answer.
"""
import datetime
import json

from .config import CACHE, RESULTS
from .data import load, read_jsonl
from .expansion import expand
from .experiment import _encoder, cached_vectors
from .latency import N_QUERIES, _clock, _summary
from .retrieval import BM25, Dense

SYSTEMS = ("bm25", "bge-m3", "expansion", "bm25_exp", "bge-m3_exp")


def measure() -> dict:
    corpus, test, _, _ = load()
    docs = [d["text"] for d in corpus]
    queries = test[:N_QUERIES]
    archived = {row["id"]: row["answer"] for row in read_jsonl(RESULTS / "expansions.jsonl")}
    bm25 = BM25().fit(docs)
    encoder = _encoder("bge-m3")
    dense = Dense(cached_vectors(CACHE / "docs_bge-m3.npz", docs, encoder)[0], encoder)
    dense.search(["прогрів"])
    expand(queries[0]["text"])

    rows = []
    for query in queries:
        text = query["text"]
        row = {"query": query["id"],
               "bm25": _clock(lambda: bm25.search([text]))[1],
               "bge-m3": _clock(lambda: dense.search([text]))[1]}
        reply, row["expansion"] = _clock(lambda: expand(text))
        expanded = f"{text}\n{reply['answer']}"
        row["bm25_exp"] = row["expansion"] + _clock(lambda: bm25.search([expanded]))[1]
        row["bge-m3_exp"] = row["expansion"] + _clock(lambda: dense.search([expanded]))[1]
        row["output_tokens"] = reply["output_tokens"]
        row["same_answer_as_archived"] = reply["answer"] == archived[query["id"]]
        rows.append(row)

    with (RESULTS / "latency_expanded_per_query.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = {"date": datetime.date.today().isoformat(),
               "same_answer_as_archived": sum(r["same_answer_as_archived"] for r in rows),
               **{name: _summary([r[name] for r in rows]) for name in SYSTEMS}}
    (RESULTS / "latency_expanded.json").write_text(json.dumps(summary, indent=1))
    return summary
