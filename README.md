# Retrieval of Ukrainian FAQ answers

Archived on Zenodo: [doi:10.5281/zenodo.23304682](https://doi.org/10.5281/zenodo.23304682).

Code, generated query expansions and analysis for the paper *Lexical, dense, hybrid and language-model-expanded
retrieval of Ukrainian answers to frequently asked questions* (O. Kholodniak).

On the Ukrainian part of WebFAQ (1,000 test questions; collections of 2,000, 10,000 and 67,721 answers) the following
retrievers are compared (`retrieval.py`, `experiment.py`):

| Retriever | Description |
|---|---|
| `bm25` | word BM25 (k1 = 1.2, b = 0.75), lower-casing and apostrophe normalisation |
| `char` | TF-IDF over character 3–5-grams within word boundaries |
| `mminilm` | paraphrase-multilingual-MiniLM-L12-v2, cosine similarity |
| `bge-m3` | BGE-M3 dense vectors (Ollama), cosine similarity |
| `rrf` | reciprocal rank fusion of `bm25` and `bge-m3`, k = 60 |
| `*_exp` | the query followed by a hypothetical answer from Qwen2.5-7B-Instruct (`expansion.py`) |

Measures: nDCG@10, Recall@1/10/100, MRR@10, the overlap of BM25 and BGE-M3 successes, index time and single-query
latency; paired bootstrap over questions and McNemar tests (`report.py`). `exploratory.py` holds the analyses added
after the planned runs (tuned fusion weights, retrieval by the hypothetical answer alone); see `CHANGELOG.md`.

Version 1.1.0 leaves the results of version 1.0.0 unchanged and adds three analyses (`PROTOCOL_SUPPLEMENT.md`):
`supplement.py` counts the questions that BM25 and BGE-M3 answer within the top 100, `stability.py` redraws the
additional answers of the 2,000 and 10,000 collections five times, and `latency_expanded.py` times BM25 over the
expanded query.

## Data and models

- [WebFAQ retrieval](https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval), configurations `ukr-corpus`,
  `ukr-queries`, `ukr-qrels` (CC BY 4.0). `uafaq data` rebuilds the de-duplicated corpus (`data/corpus.jsonl`, not
  stored) and writes the question samples and collection pools stored in `data/`.
- Ollama 0.34.3 on an Apple M1 Pro: `bge-m3` (digest 790764642607) and `qwen2.5:7b-instruct` (845dbda0ea48, Q4_K_M);
  sentence-transformers for mMiniLM.

## Layout

```
src/uafaq/      data, text normalisation, retrievers, expansion, experiment, exploratory, latency, report,
                supplement, stability, latency_expanded
data/           queries_test.jsonl, queries_dev.jsonl, pools.json
results/        expansions.jsonl (generated answers with times), per_query.jsonl, summary.json, exploratory.json,
                timings.jsonl, latency.json, growth.png; supplement.json, stability.json,
                stability_per_query.jsonl, latency_expanded.json, latency_expanded_per_query.jsonl
tests/          unit tests
PROTOCOL.md     plan written before the runs; protocol_freeze.sha256 holds the hashes at that time
PROTOCOL_SUPPLEMENT.md  plan of the supplementary analyses; supplement_freeze.sha256 holds the hashes of the plan
                and of four source files
CHANGELOG.md    changes after the plan
```

## Usage

Python 3.11+ and [uv](https://docs.astral.sh/uv/). `requirements.lock.txt` lists the exact package versions used.

```bash
uv venv && uv pip install -r requirements.lock.txt && uv pip install -e ".[dev]" --no-deps
uv run --no-sync pytest
uv run --no-sync uafaq data            # corpus and samples from WebFAQ
uv run --no-sync uafaq run             # needs Ollama with bge-m3 and qwen2.5:7b-instruct; expansions resume from results/
uv run --no-sync uafaq exploratory
uv run --no-sync uafaq latency         # run on an otherwise idle machine
uv run --no-sync uafaq report
```

The supplementary analyses read the stored results, which `run` and `latency` overwrite. To reproduce the published
numbers, run them on the stored files; `stability` and `latency-expanded` also need the corpus from `uafaq data`.

```bash
uv run --no-sync uafaq supplement        # reads results/per_query.jsonl
uv run --no-sync uafaq stability         # loads mMiniLM; needs Ollama with bge-m3 for vectors missing from .cache/
uv run --no-sync uafaq latency-expanded  # needs Ollama with bge-m3 and qwen2.5:7b-instruct; idle machine
```

Cached vectors in `.cache/` are checked against the exact list of texts but not against the encoder, so check the model
digests above with `ollama list` before reusing them, or delete `.cache/` after a model update. `latency` does not time
BM25 over the expanded query; `latency-expanded` times it in a later session and repeats four timings of `latency`
for comparison. Per-query times are stored in seconds, the summaries in milliseconds. `stability` first scores the two
original small collections: all 16,000 stored ranks matched.

## License

Code: MIT. The stored samples contain question ids and texts from WebFAQ (CC BY 4.0); see `THIRD_PARTY_NOTICES.md`.
