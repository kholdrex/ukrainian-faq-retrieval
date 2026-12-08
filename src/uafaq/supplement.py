"""Descriptive analyses of the archived ranks (PROTOCOL_SUPPLEMENT.md, section 1)."""
import json
from collections import defaultdict

import numpy as np

from .config import BOOTSTRAP, POOL_SIZES, RESULTS, SEED
from .data import read_jsonl
from .metrics import bootstrap_mean_diff

POOLS = (*map(str, POOL_SIZES), "full")
MISSING = 101


def gain(ranks: np.ndarray) -> np.ndarray:
    """nDCG@10 of questions with one relevant answer at the given ranks."""
    return np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0)


def archived_ranks() -> tuple[list[str], dict]:
    table = defaultdict(dict)
    for row in read_jsonl(RESULTS / "per_query.jsonl"):
        if row["split"] == "test":
            table[(row["pool"], row["system"])][row["query"]] = row["rank"] or MISSING
    queries = sorted(table[("full", "bm25")])
    return queries, {key: np.array([ranks[q] for q in queries]) for key, ranks in table.items()}


def overlap(lexical: np.ndarray, dense: np.ndarray, fused: np.ndarray, depth: int) -> dict:
    a, b = lexical <= depth, dense <= depth
    return {"both": int((a & b).sum()), "lexical_only": int((a & ~b).sum()), "dense_only": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()), "union": int((a | b).sum()), "rrf": int((fused <= depth).sum())}


def analyse() -> dict:
    _, ranks = archived_ranks()
    out = {"overlap_top100": {pool: overlap(ranks[(pool, "bm25")], ranks[(pool, "bge-m3")], ranks[(pool, "rrf")], 100)
                              for pool in POOLS}}

    lexical, dense, fused = (ranks[("full", system)] for system in ("bm25", "bge-m3", "rrf"))
    out["rrf_vs_dense_top10_full"] = {"moved_in": int(((fused <= 10) & (dense > 10)).sum()),
                                      "moved_out": int(((fused > 10) & (dense <= 10)).sum()),
                                      "outside_both_inputs": int(((fused <= 10) & (dense > 10) & (lexical > 10)).sum())}

    better = gain(np.minimum(lexical, dense))
    diff, low, high = bootstrap_mean_diff(better, gain(dense), BOOTSTRAP, SEED)
    out["better_rank_full"] = {"ndcg10": float(better.mean()), "d_vs_dense": diff, "ci": [low, high]}

    gaps = {pool: gain(ranks[(pool, "mminilm")]) - gain(ranks[(pool, "bm25")]) for pool in POOLS}
    out["mminilm_minus_bm25"] = {}
    for pool in POOLS:
        diff, low, high = bootstrap_mean_diff(gaps[pool], np.zeros_like(gaps[pool]), BOOTSTRAP, SEED)
        out["mminilm_minus_bm25"][pool] = {"d_ndcg10": diff, "ci": [low, high]}
    diff, low, high = bootstrap_mean_diff(gaps["full"], gaps[POOLS[0]], BOOTSTRAP, SEED)
    out["mminilm_minus_bm25"]["change_full_vs_2000"] = {"d_ndcg10": diff, "ci": [low, high]}

    (RESULTS / "supplement.json").write_text(json.dumps(out, indent=1))
    return out
