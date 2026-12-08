# Supplementary protocol, 7 December 2026

Written during revision of the paper, after the results of `PROTOCOL.md` had been analysed and published as version
1.0.0. It adds measurements and does not replace any earlier result. Sections 2 and 3 were fixed before their runs;
`supplement_freeze.sha256` holds the hash of this file at that time.

## 1. Analyses of the archived ranks

Computed from `results/per_query.jsonl` of version 1.0.0 without new retrieval (`uafaq supplement`). Their values were
known when this file was written, so they are descriptive:

- overlap of `bm25` and `bge-m3` successes in the top 100 for the three pools (both / lexical only / dense only /
  neither), their union and the Recall@100 count of `rrf`;
- questions that `rrf` moves into and out of the top 10 relative to `bge-m3` on the full pool;
- nDCG@10 of choosing, per question, the better of the `bm25` and `bge-m3` ranks (a hindsight upper reference, not a
  retriever) and its paired difference from `bge-m3`;
- change of the paired nDCG@10 difference `mminilm` − `bm25` between the 2000 pool and the full pool, with the paired
  bootstrap of the planned analysis (2000 resamples over questions, seed 2026).

## 2. Sensitivity of the small pools to the draw of additional answers

Question: do the nDCG@10 values of the 2000 and 10000 pools depend on which additional answers were drawn?

The 1000 test questions and their 1000 relevant answers are kept. For each seed in 2027, 2028, 2029, 2030 and 2031 the
remaining 66721 answer ids are sorted and shuffled with `random.Random(seed)`; the first 1000 are added to the relevant
answers to form the 2000 pool and the first 9000 to form the 10000 pool, so the pools of one seed are nested. The full
pool is unchanged. All eight systems of `PROTOCOL.md` are scored with the stored document vectors and the stored
expansions; lexical indexes are rebuilt for every pool (`uafaq stability`).

Before the new draws, the same code scores the two original small pools; its nDCG@10 means must agree with
`results/per_query.jsonl`, and any difference is reported.

Reported for every draw and pool: mean nDCG@10 of each system, the paired difference `mminilm` − `bm25` and its sign,
the rank of `bge-m3` among the four single retrievers, and the change of each system from the small pool to the full
pool. The five draws are shown individually with their minimum and maximum; they share the same questions and are not
pooled into one interval. All five draws are reported whatever they show, and no seed is replaced or added.

Reading: if the sign of `mminilm` − `bm25` on the 2000 pool differs between draws, the order of these two retrievers on
a small collection is described as depending on the draw. The conclusions about the full pool do not depend on this
check.

## 3. Latency of BM25 over the expanded query

Version 1.0.0 did not time `bm25_exp`. It is timed in a new session on the same laptop (Apple M1 Pro, Ollama 0.34.3,
`bge-m3` 790764642607, `qwen2.5:7b-instruct` 845dbda0ea48), on the full pool, for the same first 100 test questions, one
question at a time with warm models on an otherwise idle machine (`uafaq latency-expanded`).

For each question, in this order: `bm25` and `bge-m3` on the question; generation of the hypothetical answer; `bm25`
and `bge-m3` on the question followed by that answer. As in version 1.0.0, the time of an expanded system is the
generation time plus the retrieval time. Per-question times are stored; the median and the 95th percentile are
reported.

The values of `bm25`, `bge-m3`, the generation and `bge-m3_exp` from this session are reported next to those of version
1.0.0 to show how comparable the sessions are. The published latency values of version 1.0.0 are not replaced; the new
session supplies only the `bm25_exp` cell, marked as measured later.
