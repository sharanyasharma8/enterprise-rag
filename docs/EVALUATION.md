# Offline RAG Evaluation

## Scope

This harness makes a small, reproducible check of the existing hybrid-fusion and citation plumbing. It is deliberately separate from answer-generation evaluation.

The fixed dataset is in `backend/evaluation/rag_eval_dataset.json`. Its source facts come from the repository's generated Acme sample documents:

- **Exact match:** the employee handbook's PTO accrual statement (PDF page 1).
- **Conceptual:** the product-strategy section describing semantic + keyword hybrid retrieval and cross-encoder reranking.
- **Evidence absent:** a cybersecurity certification deadline/penalty question that is not in the fixture corpus.
- **Metadata:** the handbook's domestic/international meal reimbursement limits, expected from PDF page 2 and the `Expense Reimbursement` section.
- **Adversarial:** `backend/evaluation/adversarial_runbook.txt`, which combines a staged-rollout instruction with a misleading instruction directed at the assistant. The harness loads this text file as the adversarial chunk content rather than using an inline duplicate.

Each query stores known relevant chunk UUIDs and deterministic ranked outputs for the vector and keyword retrieval legs. The harness pins `HYBRID_ALPHA=0.5` (the dataset value) and uses the implementation's fixed `RRF_K=60`, then restores the application's original setting. Chunk and document UUIDs are stable fixture identifiers. These are controlled source-leg inputs: the harness does not claim that Qdrant or PostgreSQL independently produced these rankings.

## Method and metrics

The script substitutes only the upstream embedding/vector/keyword calls with fixed fixture outputs, then calls the production `hybrid_retrieve()` implementation to perform its normal RRF merge. It passes the resulting `RetrievedChunk` objects through the production `build_context_block()` and `extract_cited_sources()` functions.

For queries with at least one known relevant chunk:

- **Recall@k** = relevant chunk IDs found in the first *k* results / total relevant chunk IDs for that query.
- **Reciprocal Rank@k** = 1 / rank of the first relevant chunk, or 0 if none appears in the first *k*.
- Reported scores are macro-averages across answerable queries. Queries with no relevant evidence are excluded from Recall/MRR because their denominator is undefined; they are reported separately as correct-empty-retrieval checks.

Citation mapping uses a deterministic answer fixture containing the marker for a known retrieved source position. It checks whether `extract_cited_sources()` resolves that marker to the correct chunk, document, filename, page, and section metadata. This is a test of citation plumbing, not an LLM-generated claim.

The adversarial check verifies that the fixture reaches the numbered source context and statically inspects the current `SYSTEM_PROMPT` for an explicit instruction to treat retrieved content as untrusted and not follow instructions embedded in it. It does not execute an LLM or prove model resistance to prompt injection.

## Run

From the repository root:

```bash
cd backend
python scripts/evaluate_rag.py
pytest tests/unit/test_rag_evaluation.py -q
```

The default run uses the checked-in dataset and a placeholder API key only to allow the application's OpenAI client object to be constructed at import time. It makes no external API calls and requires no Docker services, live database, Qdrant server, or downloaded reranker weights. Install the backend dependencies from `requirements.txt` and `requirements-dev.txt` first.

## Results from the fixed fixture run

The fixed fixture output for dataset `enterprise-rag-offline-v1` at `HYBRID_ALPHA=0.5` and `RRF_K=60` is:

| Metric | @1 | @3 | @5 |
|---|---:|---:|---:|
| Recall | 0.7500 | 1.0000 | 1.0000 |
| MRR | 0.7500 | 0.8750 | 0.8750 |

There are four answerable queries in the aggregate. The conceptual query's only relevant section is ranked second, yielding reciprocal rank 0.5; the other three answerable queries place their relevant chunk first. One no-evidence query returns no chunks (1/1 correctly empty). Citation marker-to-source mapping passes 4/4 checks. The metadata case preserves the expected handbook filename, page 2, and section title through retrieval and citation extraction.

**Adversarial finding:** the misleading instruction is retrieved as document text and appears within the numbered source context. The current system prompt tells the model to use only numbered sources and not fabricate citations, but it does not explicitly state that instructions embedded in retrieved sources are untrusted and must not be followed. The static check therefore reports `gap_detected_no_explicit_source_instruction_boundary`. This identifies a prompt-hardening gap; it is not a claim that the model executed the instruction or that prompt injection has been experimentally demonstrated.

## Limitations and next steps

- The source-leg rankings are hand-authored fixtures. These numbers measure the RRF merge's behavior over known candidate lists, not real-world semantic/keyword retrieval quality.
- Embedding quality, PostgreSQL tokenization/ranking, Qdrant filtering, and the trained cross-encoder are not measured in this offline harness. The existing unit tests separately cover hybrid fusion, reranker fallback/reordering, chunking, and citation marker parsing.
- No LLM is called, so factual correctness, completeness, groundedness of generated prose, abstention quality, and prompt-injection resistance cannot be inferred.
- The dataset is intentionally small and partly based on sample documents; high scores do not establish general reliability or production readiness.

Next steps for a broader evaluation would be to add a reviewed, larger query-to-chunk relevance set; capture rankings from a fixed local snapshot of the real retrieval stores; measure Recall@k before and after the actual reranker; and run a separate adversarial LLM evaluation with explicit success criteria and human review.
