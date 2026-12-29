# RAG evaluation methodology

## Scope

The live benchmark provisions a temporary evaluation user, uploads a deterministic four-format corpus, waits for ingestion and evaluates 20 labelled questions. It compares vector retrieval, keyword retrieval, hybrid fusion and reranked retrieval. The benchmark is deliberately run outside normal CI because it makes external model calls and incurs provider charges.

The corpus and reference answers are synthetic test fixtures. They validate implementation behaviour; they do not establish performance on arbitrary enterprise corpora or production user queries.

## Retrieval metrics

| Metric | What it measures | Important limitation |
|---|---|---|
| HitRate@5 | Whether the expected source appears in the first five retrieved source files | File-level relevance, not passage-level recall |
| MRR@5 | Reciprocal rank of the first expected source | Only one expected source is labelled per question in this dataset |
| nDCG@5 | Rank-sensitive gain for expected-source retrieval | The current labels are binary and file-level |
| Citation precision | Share of cited files that are expected relevant sources | Does not establish that each sentence is fully supported |
| Citation recall | Share of expected relevant sources that were cited | Depends on the one-source reference label |
| Required-term coverage | Presence of predefined answer terms | A weak deterministic signal; matching words does not prove correctness |

The retrieval benchmark labels the expected document, not every relevant chunk. Metrics should not be described as complete corpus-level precision or recall.

## Answer-quality judge

When --enable-llm-judge is enabled, a temperature-zero judge compares the generated answer with the question, reference answer and retrieved excerpts. It returns four 1–5 scores:

- **Correctness:** Agreement with the reference answer.
- **Faithfulness:** Whether factual claims are supported by the retrieved excerpts.
- **Answer relevance:** Whether the response directly answers the question.
- **Context relevance:** Whether the retrieved excerpts are useful evidence for the question.

The judge also estimates the count of factual claims and unsupported or contradicted claims. The reported unsupported-claim rate is:

unsupported factual claims / factual claims counted by the judge.

This is a judge-estimated proxy, not a ground-truth hallucination rate. LLM-as-a-judge can be inconsistent, miss subtle errors or be influenced by the phrasing of the reference answer. Review samples manually, especially low-scoring and high-impact cases. A future evaluation expansion should use independently annotated claim-level labels and multiple reviewers.

If there are no retrieved sources, the answer-quality scores are left unavailable rather than inventing a score. The no-evidence case remains visible in the per-question report.

## Performance and cost

The report separates:

- **RAG pipeline p95 latency:** Query embedding, retrieval, fusion, reranking and answer generation.
- **Evaluation wall p95 latency:** The RAG pipeline plus the optional LLM-judge call.
- **Judge p95 latency:** The optional judge call alone.

This prevents offline evaluation time from being confused with the user-facing request latency.

Token counts are recorded for query embeddings, answer generation and optional judge calls. Cost is calculated only when the operator supplies current per-million-token prices through OPENAI_EMBEDDING_PRICE_PER_1M_USD, OPENAI_INPUT_PRICE_PER_1M_USD and OPENAI_OUTPUT_PRICE_PER_1M_USD. The estimate includes query embeddings, answer generation and optional judge tokens. It excludes document-ingestion embedding calls performed by the separate worker, reranker compute, database, hosting, storage and other infrastructure.

The report includes an estimated USD cost per evaluated query when rates are configured. It is a benchmark estimate, not a complete production cost model.

## Strict gates

The --strict option checks the existing retrieval, citation and answer-term thresholds. When the LLM judge is also enabled, it additionally requires:

- Mean faithfulness score of at least 4.0/5.
- Mean answer relevance score of at least 4.0/5.
- Judge-estimated unsupported-claim rate no greater than 10%.

These are initial engineering gates for this small synthetic benchmark. They are not universal quality standards. Review per-question failures before changing thresholds, and do not tune thresholds against the same cases used to report final performance.

## Interpretation rules

1. Report retrieval results separately from answer-quality judge scores.
2. Do not call required-term coverage answer accuracy.
3. Do not call the judge-estimated unsupported-claim rate a measured hallucination rate.
4. Do not treat citations as proof of factual support without claim-level review.
5. Keep RAG pipeline latency separate from offline evaluation latency.
6. Publish cost assumptions and missing cost components with every estimate.
7. Retain the dataset version, model names, prompt version, retrieval configuration and run timestamp with each report.
8. Use new, held-out questions and independently reviewed labels before making broad performance claims.

## Reproducibility

The benchmark questions and reference answers are stored in backend/app/evaluation/questions.json. The generated JSON report contains per-question retrieval rankings, answer text, citations, timing, token usage and optional judge results. Reports may contain sensitive prompt or document content in other deployment contexts, so generated reports remain local and must not be committed with credentials or private source documents.
