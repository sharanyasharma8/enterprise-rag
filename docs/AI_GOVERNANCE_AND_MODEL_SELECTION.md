# RAG governance and generative model selection

## Controls in this implementation

- The generation prompt already treats retrieved documents as untrusted evidence and rejects instructions embedded in those documents. Regression tests now ensure injected text remains in the user-context message and cannot become a system message.
- Hybrid retrieval passes the authenticated owner identifier to both the vector and keyword search legs. Tests now assert that owner scope is supplied to both legs. This is a code-level tenant boundary, not a completed independent security audit or proof against every leakage path.
- A deterministic input-masking pass now runs over retrieved context, current questions and conversation history before those strings are sent to the model. It recognizes email addresses, a bounded set of phone formats, Luhn-valid payment-card numbers, and explicitly labelled customer/account/user/employee/policy identifiers. It does not reliably identify personal names or all free-form identifiers. Labelled precision/recall testing is still required before claiming complete PII coverage.
- A matched-pair evaluator supports controlled fairness checks for response quality, ranking or refusal outcomes. Use paired synthetic profiles and change only the attribute under review. Protected attributes should be used only for authorized auditing, not arbitrary targeting.
- RAG chat is read-only: it does not execute external business actions. A human-approval workflow is therefore not added to this API. Any future agent that changes campaigns, customer records or other systems must require backend authorization and approval bound to the exact action payload.

## Generative model comparison

The current 20-question retrieval benchmark is not sufficient by itself for a controlled generative-model comparison because it does not freeze the retrieved context and human-reviewed answer evidence for every question.

Prepare a separate JSON array containing 60-100 reviewed tasks. Each task must contain:

- a unique task id and question;
- the exact retrieved excerpts, each with a stable source id and text;
- required answer terms and expected source ids;
- a should_abstain flag for questions that cannot be answered from the frozen context.

Do not silently derive expected answers from the model being tested. Keep the evaluation set split into a development set and a locked test set. Reuse the same contexts, prompt, temperature, top-p and output limit for every candidate.

Configure at least two OpenAI-compatible endpoints in a JSON candidate file. Each candidate includes name, base_url (optional), model, and api_key_env (the name of an environment variable; never put keys in the file). Run from the backend directory:

    python scripts/run_model_benchmark.py --dataset path/to/reviewed_tasks.json --candidates path/to/candidates.json --output evaluation/reports/model_comparison.json

The harness records required-term coverage, cited-source precision/recall, expected-abstention agreement, p50/p95 request latency and provider-reported input/output tokens. It stores each answer with empty human-review fields for faithfulness, completeness and unsupported claims. Automated lexical/citation scores are screening measures, not ground truth. Human review remains necessary.

The benchmark intentionally does not estimate price without verified model-specific token prices, and it does not claim TTFT/TPOT because this runner uses non-streaming completions. Run it only when endpoint credentials and a reviewed test set are available; requests may incur provider charges.

## Remaining validation

The masking tests use synthetic examples and do not establish broad PII recall. Prompt-injection regression tests exercise selected payloads, not universal resistance. Owner-scoped query tests do not replace independent cross-tenant penetration testing. Fairness conclusions require an appropriately powered, reviewed matched-pair dataset. No live generative-model comparison has been run by this change.
