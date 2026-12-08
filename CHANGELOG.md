# Changes after PROTOCOL.md

1. Exploratory analyses added after the planned results were seen (2026-10-03), in `uafaq exploratory`
   (`results/exploratory.json`). Untuned RRF of BM25 and BGE-M3 was worse than BGE-M3 alone, so fusion weights were
   tuned on the 200 development questions (weighted RRF and a convex combination of min–max normalised scores,
   dense weight 0–1 in steps of 0.1), also for the character n-gram retriever; and two other uses of the LLM
   expansion were tried: retrieval by the hypothetical answer alone and by the sum of the normalised query and answer
   vectors. All are evaluated on the full collection and reported as exploratory.
2. Latency was measured on 100 rather than the planned 200 test questions (2026-10-03), because each expanded query
   also generates a hypothetical answer (about 2.4 s) and the measurement had to run on an otherwise idle shared
   machine; the expansion is now timed together with retrieval of the expanded query.
3. Caches of vectors are validated by a fingerprint of the exact list of texts and their number of rows in every
   command; stored expansions are checked against the question text.
4. Supplementary analyses during revision of the paper (2026-12-07); no result of version 1.0.0 is changed.
   Section 1 of `PROTOCOL_SUPPLEMENT.md` describes analyses of the stored ranks whose values were already known;
   sections 2 and 3 were fixed before their runs. `uafaq supplement` counts the questions that BM25 and BGE-M3 answer
   within the top 100. `uafaq stability` redraws the additional answers of the 2,000 and 10,000 collections five times
   (seeds 2027–2031) after reproducing the two original collections. `uafaq latency-expanded` times BM25 over the
   expanded query, which version 1.0.0 did not time. In this later session the median generation time was 3.0 s
   against 2.4 s in version 1.0.0; on the plain question the medians were 3.5 against 3.2 ms for BM25 and 35.9 against
   34.8 ms for BGE-M3.
