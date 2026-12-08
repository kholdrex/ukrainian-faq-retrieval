"""Sensitivity of the small-pool results to the draw of the additional answers (PROTOCOL_SUPPLEMENT.md, section 2)."""
import json
import random
from collections import defaultdict

import numpy as np

from .config import CACHE, DENSE_MODELS, POOL_SIZES, RESULTS, RRF_K
from .data import load, read_jsonl
from .experiment import _encoder, cached_vectors
from .metrics import per_query
from .retrieval import BM25, CharTfidf, Dense, rrf

SEEDS = (2027, 2028, 2029, 2030, 2031)
SINGLE = ("bm25", "char", "mminilm", "bge-m3")
SMALL = tuple(map(str, POOL_SIZES))


def draw_pools(relevant: list[str], others: list[str], seed: int, sizes=POOL_SIZES) -> dict[str, list[str]]:
    """Nested small pools: the relevant answers plus the first shuffled other answers."""
    shuffled = sorted(others)
    random.Random(seed).shuffle(shuffled)
    return {str(size): relevant + shuffled[:size - len(relevant)] for size in sizes}


def _mean(rows, draw, pool, system):
    return float(np.mean([r["ndcg10"] for r in rows if (r["draw"], r["pool"], r["system"]) == (draw, pool, system)]))


def run() -> dict:
    corpus, test, _, pools = load()
    position = {d["id"]: i for i, d in enumerate(corpus)}
    corpus_texts = [d["text"] for d in corpus]
    texts = [q["text"] for q in test]
    answers = {row["id"]: row for row in read_jsonl(RESULTS / "expansions.jsonl")}
    assert all(answers[q["id"]]["query"] == q["text"] for q in test), "expansions do not match the questions"
    expanded = [f"{q['text']}\n{answers[q['id']]['answer']}" for q in test]

    encoders = {name: _encoder(name) for name in DENSE_MODELS}
    vectors = {name: cached_vectors(CACHE / f"docs_{name}.npz", corpus_texts, enc)[0]
               for name, enc in encoders.items()}
    query_vectors = {name: cached_vectors(CACHE / f"test_{name}.npz", texts, enc)[0]
                     for name, enc in encoders.items()}
    expanded_vectors = cached_vectors(CACHE / "test_expanded_bge-m3.npz", expanded, encoders["bge-m3"])[0]

    relevant = sorted({doc for q in test for doc in q["relevant"]})
    others = sorted(set(position) - set(relevant))
    draws = {"original": {size: pools[size] for size in SMALL}}
    draws.update({str(seed): draw_pools(relevant, others, seed) for seed in SEEDS})

    rows = []
    for draw, by_size in draws.items():
        for pool, doc_ids in by_size.items():
            index = np.array([position[d] for d in doc_ids])
            docs = [corpus_texts[i] for i in index]
            bm25, char = BM25().fit(docs), CharTfidf().fit(docs)
            runs = {"bm25": bm25.search(texts), "char": char.search(texts), "bm25_exp": bm25.search(expanded)}
            for name in DENSE_MODELS:
                runs[name] = Dense(vectors[name][index], None).search_vectors(query_vectors[name])
            runs["bge-m3_exp"] = Dense(vectors["bge-m3"][index], None).search_vectors(expanded_vectors)
            runs["rrf"] = rrf(runs["bm25"], runs["bge-m3"], k=RRF_K)
            runs["rrf_exp"] = rrf(runs["bm25_exp"], runs["bge-m3_exp"], k=RRF_K)
            for system, ranking in runs.items():
                for query, ranked in zip(test, ranking):
                    measures = per_query([doc_ids[i] for i in ranked], set(query["relevant"]))
                    rows.append({"draw": draw, "pool": pool, "system": system, "query": query["id"],
                                 "rank": measures["rank"], "ndcg10": measures["ndcg10"]})

    with (RESULTS / "stability_per_query.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    summary = summarise(rows)
    (RESULTS / "stability.json").write_text(json.dumps(summary, indent=1))
    return summary


def summarise(rows: list[dict]) -> dict:
    archived = defaultdict(dict)
    for row in read_jsonl(RESULTS / "per_query.jsonl"):
        if row["split"] == "test":
            archived[(row["pool"], row["system"])][row["query"]] = row
    systems = sorted({r["system"] for r in rows})
    full = {s: float(np.mean([r["ndcg10"] for r in archived[("full", s)].values()])) for s in systems}

    out = {"seeds": list(SEEDS), "full": full, "reproduction": {}, "draws": {}, "range": {}}
    for pool in SMALL:
        for system in systems:
            stored = archived[(pool, system)]
            again = {r["query"]: r for r in rows if (r["draw"], r["pool"], r["system"]) == ("original", pool, system)}
            out["reproduction"][f"{pool}|{system}"] = {
                "archived": float(np.mean([r["ndcg10"] for r in stored.values()])),
                "recomputed": float(np.mean([r["ndcg10"] for r in again.values()])),
                "ranks_changed": sum(stored[q]["rank"] != again[q]["rank"] for q in stored)}

    for draw in ("original", *map(str, SEEDS)):
        out["draws"][draw] = {}
        for pool in SMALL:
            means = {s: _mean(rows, draw, pool, s) for s in systems}
            order = sorted(SINGLE, key=means.get, reverse=True)
            out["draws"][draw][pool] = {
                "ndcg10": means,
                "mminilm_minus_bm25": means["mminilm"] - means["bm25"],
                "bge-m3_rank_among_single": order.index("bge-m3") + 1,
                "change_to_full": {s: full[s] - means[s] for s in systems}}

    for pool in SMALL:
        new = [out["draws"][str(seed)][pool] for seed in SEEDS]
        out["range"][pool] = {s: [min(d["ndcg10"][s] for d in new), max(d["ndcg10"][s] for d in new)] for s in systems}
        gaps = [d["mminilm_minus_bm25"] for d in new]
        out["range"][pool]["mminilm_minus_bm25"] = [min(gaps), max(gaps)]
    return out
