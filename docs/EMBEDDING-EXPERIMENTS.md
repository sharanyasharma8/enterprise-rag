# Embedding, chunking and RAG regression experiments

## Controlled embedding and chunking matrix

The project includes a reproducible retrieval-only experiment runner at
\`backend/evaluation/experiment_matrix.py\`. The committed matrix is
\`backend/evaluation/embedding-experiments.json\`.

The default matrix varies:

| Dimension | Values |
|---|---|
| Embedding model | \`text-embedding-3-small\`, \`text-embedding-3-large\` |
| Chunk size | 200, 400, 800 tokens |
| Overlap | 0, 60 tokens |
| Chunking strategy | production boundary-aware token windows, sentence packing, paragraph packing |

This produces 36 configurations. The production strategy follows the existing
ingestion rule: chunks are formed within parser-provided page, slide, section or
sheet-row segments. The alternatives also stay inside each parser segment, so
a comparison does not trade away citation boundaries.

Every configuration uses the same generated PDF, DOCX, PPTX and XLSX corpus and
the same 20 labelled questions in
\`backend/app/evaluation/questions.json\`. It reports document-level HitRate@5,
MRR@5 and nDCG@5, chunk count, mean chunk length and embedding token usage.
The runner hashes the labelled question file and stores per-question rankings.
It caches embeddings for identical text/model pairs across matrix variants.

Run locally from the backend directory:

\`\`\`bash
export OPENAI_API_KEY="your-key"
python -m evaluation.experiment_matrix
\`\`\`

The matrix is retrieval-only. It isolates embedding and chunking choices; it
does not call the answer-generation model and does not measure Qdrant,
PostgreSQL keyword search, hybrid fusion, reranking, citation correctness,
faithfulness, or production latency. The live RAG evaluation below measures
those additional stages.

## Live RAG evaluation

The existing \`python -m evaluation.run\` runner creates a temporary benchmark
user and the four-format corpus, waits for ingestion, evaluates all 20
questions against vector, keyword, hybrid and reranked retrieval, generates
answers, and records citation quality, answer-term coverage, latency and
token usage. The optional LLM judge remains secondary evidence.

Run it against a local Compose stack or a deployed API with access to the
matching Postgres, Qdrant and OpenAI configuration:

\`\`\`bash
python -m evaluation.run --api-base-url http://localhost:8000/api/v1
\`\`\`

## Regression baselines

\`backend/evaluation/regression.py\` compares selected quality metrics and p95
latency with an explicitly approved baseline. It uses higher-is-better
directions for retrieval, citation and answer-coverage metrics, and a
lower-is-better direction for p95 latency. Tolerances are explicit in the
runner and can be reviewed in code.

The first baseline must come from a real report that has been reviewed:

\`\`\`bash
python -m evaluation.regression \\
  --report evaluation/reports/rag-evaluation-<run-id>.json \\
  --baseline evaluation/rag-baseline.json \\
  --write-baseline
\`\`\`

An existing baseline is not overwritten unless \`--force\` is supplied. CI
never writes or updates a baseline. Changing the labelled question dataset
changes its SHA-256 fingerprint and invalidates the baseline comparison until
the new dataset and report have been reviewed.

The example template at \`rag-baseline.example.json\` contains null metric
values and is not an active baseline.

## Automated workflow

The dedicated \`RAG Quality and Embedding Experiments\` workflow runs after
changes to ingestion, retrieval, chat, the evaluation corpus or runner,
configuration, and relevant dependencies. It creates disposable PostgreSQL,
Redis and Qdrant services, starts the FastAPI application and Celery worker,
runs the live RAG evaluation, compares against the approved baseline when one
exists, and executes the 36-configuration matrix.

The workflow requires the repository secret \`OPENAI_API_KEY\`. When it is not
available (for example, on a fork pull request), live provider calls are
skipped with an explicit notice; compile checks and offline tests still run.
Results are uploaded as a run-specific GitHub Actions artifact retained for
90 days. They are not committed to the repository.

The standard Backend CI workflow remains separate and continues to run the
existing service-backed test suite and Ruff checks.

## Interpreting results

Do not select a winner by one retrieval metric alone. Compare HitRate@5,
MRR@5, nDCG@5, chunk count, mean chunk length and embedding token usage.
Very small chunks may return more precise snippets but lose context; larger
chunks may improve context while diluting ranking or increasing token use.
Overlap may improve boundary recall while increasing duplicated embedding
work. Review per-question failures and preserve the parser location metadata
before changing the production defaults.

The experiment report is evidence about the labelled synthetic corpus. It is
not proof of production retrieval quality or a universal ranking of embedding
models.
