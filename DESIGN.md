# DESIGN.md — Retrieval-Driven Agentic Tool Platform

**Status:** Phase 1 (design). No implementation code yet. Sign-off required before Phase 2.
**Author:** Principal AI Systems Architect
**Date:** 2026-06-26

---

## 1. Critical review of the problem — what is actually hard

The brief's framing ("tool selection is a retrieval problem") is correct but **incomplete**, and getting the incompleteness wrong is where most implementations fail. Let me separate what is genuinely hard from what only looks hard.

### What is actually hard

1. **Retrieval recall is the whole ballgame, and it is fragile.** If the correct tool is not in the candidate set handed to the planner, *nothing downstream can recover it*. Every other component is downstream of this one failure mode. So the single most important number in the system is **recall@k of the retrieval layer as a function of catalog size N** — not planner accuracy, not latency. If recall@k collapses at N=5000, the product does not work, full stop. This is why the eval harness is a first-class deliverable and not a nicety.

2. **The retrieval target is terrible by default.** OpenAPI `summary`/`description` fields are written by backend engineers for other backend engineers. They say `"POST /v2/invoicing/invoices"` and `"Creates a draft invoice."` Users say *"bill John fifty bucks."* The embedding distance between those is large. **Embedding the raw spec gives weak retrieval.** The accuracy does not come from the vector DB or the reranker — it comes from an **LLM enrichment pass at onboarding** that rewrites each tool into user-language capability descriptions + synthetic utterances, and embeds *that*. This is the real lever and the brief is right to flag it.

3. **Selection ≠ retrieval.** Retrieval narrows 5000 → ~10. But "send a $50 invoice to john" still requires: picking the right tool *among the 10 candidates*, extracting structured parameters from free text, **ordering multiple calls**, and **binding a runtime value produced by step 1 into step 2's arguments** (`create_invoice` → `invoice_id` → `send_invoice`). That is a planning/parameter-extraction problem layered on top of retrieval. The brief slightly under-sells this by calling the whole thing "retrieval."

4. **Money movement is irreversible.** `refund`, `send_invoice`, `close_dispute` move real money or make commitments. A hallucinated parameter or a misordered plan here is not a bug, it is a financial incident. HITL on irreversible tiers is not optional polish.

5. **Hallucinated parameters.** The LLM will happily invent an `invoice_id`, a currency, or a recipient that was never supplied. Validation must be *generated from the real schema* and must reject anything not grounded in user input or a prior step's output.

### Where the brief is naive or wrong

- **"Capability Router" as a hard classification gate is an anti-pattern at the core of the system.** A hard gate converts a *recoverable* retrieval miss into an *unrecoverable* one. Misroute "is there an open dispute?" into the `reporting` namespace and the dispute tool is never even a candidate — and no amount of clarification fixes it, because clarification re-runs inside the wrong namespace. I argue this fork explicitly in §3 and **cut the standalone router** in §5.

- **"recall@k vs N with synthetic distractors" can lie to you.** If distractors are LLM-generated paraphrases of unrelated tools, they sit far away in embedding space and recall looks fantastic — an *optimistic* curve that won't survive contact with reality. Honest evaluation requires **hard negatives**: real OpenAPI specs from *other* vendors (Stripe, Twilio, GitHub, Shopify), enriched through the same pipeline, so the distractors are genuinely confusable (everyone has a "create payment," a "list X," a "cancel Y"). This is a methodology critique, addressed in §10.

- **"No code changes from 50 → 5000" is mostly a data-model constraint, not an algorithm constraint.** pgvector with an HNSW index handles 10⁴–10⁶ vectors fine; embedding 5000 enriched tools is a one-time offline cost. The real scale-invariance risk is a **closed capability taxonomy** (a Python `enum` of capabilities) that breaks when vendor #4 introduces a category you didn't foresee. Scale invariance is achieved by making capability/vendor/risk **open key-value metadata in data**, never code.

- **"Several round-trips per turn" is assumed, not required.** A naive design does router-LLM → planner-LLM → reranker-LLM → summarizer-LLM = 4 calls/turn. Most of those collapse. The retrieval *scores* are the confidence signal (no router LLM). The *planner* is the reranker (it sees the candidates and picks). Target is **one reasoning LLM call per turn** (§12).

---

## 2. Assumptions

1. Vendors ship OpenAPI 3.x specs and/or Postman collections plus prose docs. No MCP servers, no "smart" endpoints. Onboarding is an offline batch.
2. We may call the OpenAI API freely at **onboarding** (enrichment is amortized over the tool's lifetime) and sparingly at **runtime** (per-turn cost matters).
3. Tool count is large but **per-turn intent is narrow** — a user utterance maps to 1–3 tools, not 50. Retrieval to k≈10–20 is sufficient headroom.
4. Auth/credentials per vendor exist out-of-band (API keys in env/secret store). Building an OAuth dance per vendor is out of scope; the executor reads a credential reference.
5. Synthetic distractor tools need not be *executable* — they exist to stress retrieval. Only the real PayPal-style set executes against a mock/sandbox.
6. English-only for v1. Multilingual is an embedding-model swap, not an architecture change.
7. "No code changes 50→5000" means: onboarding more specs + re-indexing is data/config; the running services' code is untouched.

---

## 3. Alternatives considered — the forks, both sides taken seriously

### Fork 1 — Capability router: hard gate vs. soft signal

**Hard gate (classify-then-retrieve-within-capability).**
- *For:* Shrinks the search space, so precision rises and per-query cost drops. At very large N with cleanly separable domains (PayPal vs. Twilio SMS vs. GitHub repos), a query about texting a customer should never compete with invoicing tools. A correct gate is a strong prior.
- *Against:* **Unrecoverable recall failure.** A single misclassification removes the correct tool from candidacy permanently. The downstream planner cannot retrieve what was never fetched. Clarification doesn't help — it re-asks *within the wrong partition*. Worse, the failure is silent: the planner confidently builds a plan from the wrong namespace. Cross-capability verbs ("close" a dispute vs. "cancel" an invoice; "report" a transaction vs. a "report" document) sit exactly on the gate boundary where it fails most.

**Soft signal (flat retrieval, capability as metadata for boost/filter).**
- *For:* No destructive boundary. The correct tool is always *eligible*. Capability becomes a reranking feature and an *optional* filter you can apply when confidence is high, not a wall. Recoverable by construction.
- *Against:* Dilution. At N=5000 a flat search mixes 12 different vendors' "create payment"; top-k may fill with near-duplicates from the wrong vendor. Requires good enrichment + hybrid lexical signal to disambiguate vendor/domain.

**Decision: soft signal, with a non-destructive hybrid that sidesteps the fork.**
Always run a **global flat retrieval** (this is the recall floor and it is never bypassed). *Additionally*, when a capability/vendor can be inferred with high margin, run a **second capability-scoped retrieval** and **union** the two candidate sets before the planner reranks. This gets the precision benefit of scoping *without* the unrecoverable-miss cost of gating, at the price of one extra (cheap, local) vector query. The capability inference is a *soft prior that can only add candidates, never remove the global set.*

**Boundary at which I'd flip to a real (but escape-hatched) gate:** when measured on the eval harness, *all three* hold: (a) N per global query exceeds ~1–2k *and* recall@k of flat retrieval has dropped below target; (b) capabilities are empirically separable — measured inter-capability embedding overlap is low and a cheap classifier hits ≥0.98 routing accuracy on the gold set; (c) the cost of the extra scoped query becomes material. Even then I implement it as a **prefilter with a mandatory global fallback pass**, never a one-way gate. Practically that's in the multi-thousand-tool, multi-vendor regime — and I only turn it on if the recall@k-vs-N curve tells me to.

### Fork 2 — Structured plan vs. bounded adaptive replanning

**Static structured plan (DAG + declarative bindings).**
- *For:* Deterministic, auditable, fully validatable *before* any side effect. Inter-step binding via templates (`{{s1.output.invoice_id}}`) handles the create→send case cleanly. No runaway loops. Easy to gate for HITL.
- *Against:* Cannot react to runtime reality — a branch on a step's result, a step whose *tool choice* depends on a prior output, or an error that needs a different approach. Pure static planning is brittle when the world disagrees with the plan.

**Unrestricted ReAct.**
- *For:* Maximally adaptive.
- *Against:* Rejected by the brief and rightly so — unbounded loops, non-auditable, expensive (one LLM call per step), easy to trap in money-moving retries. Out.

**Decision: structured DAG plan with declarative runtime bindings as the primary mode, plus *bounded* re-resolution/replan.**
- The plan is a DAG of steps. Arguments may contain template refs resolved at execution time from a per-run scratchpad (`{{step_id.output.field}}`). This expresses the create→send dependency declaratively.
- The executor resolves bindings just-in-time before each step. **Adaptivity is bounded:** a replan is triggered *only* by (a) a step failing schema/execution validation, (b) an unresolvable binding, or (c) the planner explicitly emitting `needs_observation` for a step whose inputs genuinely can't be known up front. On trigger, the planner is re-invoked **once**, given the original goal + the failure/observation, capped at **MAX_REPLANS = 2** and **MAX_STEPS = 8** per turn. No free-form step-by-step loop.

This is the honest middle: declarative determinism for the 95% case, a tightly bounded escape hatch for the rest. The boundary I'd move: raise MAX_REPLANS only if eval shows multi-step tasks failing for recoverable reasons; never remove the cap.

### Fork 3 — Router as cheap classifier vs. full LLM call

**Embedding-similarity router.** Nearly free, fast, but coarse — can't extract intent or reliably detect ambiguity beyond score gaps.
**Small-model classifier.** Cheap, decent at intent/ambiguity, but adds a round-trip and another thing to train/maintain.
**Full LLM router.** Best, but a second expensive call before the planner even runs.

**Decision: no separate router LLM. Merge routing into retrieval statistics + the planner.**
- "Routing" reduces to two questions: *which candidates?* (answered by retrieval) and *is the intent clear enough to act?* (answered by **retrieval score statistics** — absolute top-1 score and the **margin** between rank 1 and rank 2). Low absolute score → "I have no good tool" → fallback/knowledge. Small margin among incompatible tools → ambiguous → clarify. These are arithmetic on scores we already computed; **zero extra LLM calls.**
- Final tool *selection* among candidates is done by the **planner**, which already must see the candidates to write the plan. So the planner doubles as the reranker. One reasoning call.
- **The standalone Capability Router component is cut.** Its functions are absorbed: capability → metadata + soft scoped retrieval (Fork 1); confidence/ambiguity → retrieval stats; final pick → planner.

---

## 4. Tradeoff analysis (summary table)

| Decision | Chosen | Rejected | Key tradeoff accepted |
|---|---|---|---|
| Routing | Soft signal + non-destructive scoped union | Hard gate | +1 cheap vector query for guaranteed recall floor |
| Planning | Static DAG + bounded replan (≤2) | ReAct / pure static | Slight loss of adaptivity for auditability + safety |
| Router LLM | None (retrieval stats + planner) | Separate classifier/LLM | Ambiguity detection is score-based, less semantic nuance |
| Retrieval signal | Hybrid: vector + lexical (RRF) | Pure vector | Extra index, but catches exact names/IDs vectors miss |
| Rerank | Planner is the reranker | Dedicated rerank LLM/model | Saves a round-trip; planner sees ~15 not 5 candidates |
| Embedding unit | Per-utterance multi-vector rows | One vector per tool | More rows, materially better recall@k |
| Capability/vendor/risk | Open KV metadata in data | Code enums | Scale invariance; weaker compile-time guarantees |
| Enrichment | LLM pass at onboarding | Embed raw spec | Onboarding cost + drift risk; the main accuracy lever |

---

## 5. Final architecture recommendation + why

A **single FastAPI + LangGraph application** (one process, Docker Compose) with these surviving components:

1. **Tool Registry & Onboarding (offline).** Parses OpenAPI/Postman → normalized tool records. Runs the **LLM enrichment pass** (capability description + synthetic utterances + param semantics + suggested risk tier). Generates Pydantic arg/response models from schemas. Writes records + **multi-vector embeddings** (one row per synthetic utterance + one for the description) to Postgres/pgvector, and a lexical `tsvector`.

2. **Retrieval Layer (runtime core).** Embeds the query, runs **global hybrid search** (pgvector cosine + Postgres full-text, fused by Reciprocal Rank Fusion), plus optional **capability-scoped** query unioned in. Dedups multi-vectors to tools, returns top-k (default 15) with scores + **confidence stats** (top-1 score, rank-1↔2 margin). RAG (`knowledge_retrieval`) and System Search (`system_search`) are **ordinary tools in this same index** — the planner can select them like any other.

3. **Planner (one LLM call).** Receives the candidate tool schemas + conversation state. Emits a **structured DAG plan** (Pydantic-validated) with declarative bindings, OR a `clarification` request, OR selects the knowledge/system-search tool. Acts as final reranker.

4. **Executor.** Walks the DAG topologically. Resolves bindings from the scratchpad, validates args (pre), enforces the **risk-tier HITL gate** for write/irreversible steps (LangGraph `interrupt`), invokes the real HTTP call built from the OpenAPI operation (retries/timeouts/idempotency keys), validates the response (post), writes to scratchpad. On failure → bounded replan.

5. **Validation Layer.** Pydantic models generated per tool from the OpenAPI schema. Pre-execution: reject hallucinated/missing/ill-typed args. Post-execution: validate response shape before it feeds a downstream binding.

6. **State Management.** LangGraph **Postgres checkpointer** for thread/workflow durability and interrupt/resume. **Redis** for query-embedding cache, retrieval result cache, and idempotency keys. Conversation memory = checkpointed thread state.

7. **Observability.** LangSmith traces every node + structured JSON logs. Critically, logs feed **System Search** ("what happened in my last request?") — closing the loop so observability is a *capability*, not just an ops tool.

**Why this shape:** it puts the entire accuracy burden on the two things that actually determine it — **enrichment quality** and **retrieval recall** — both measured by the harness; it removes the most dangerous component (hard router); it holds per-turn LLM cost to ~1 call; and every scaling axis (vendors, capabilities, risk, tool count) is data, not code.

---

## 6. Architecture diagram

```
                          ┌──────────────────────── OFFLINE / ONBOARDING ───────────────────────┐
  OpenAPI / Postman  ──▶  │  Parser ─▶ Normalizer ─▶ LLM Enrichment ─▶ Pydantic model-gen        │
  + API docs              │              (cap. desc + synthetic utterances + risk tier suggest)   │
                          │                              │                                        │
                          │                              ▼                                        │
                          │        Postgres: tools, tool_embeddings(multi-vec), tsvector          │
                          └──────────────────────────────┬──────────────────────────────────────┘
                                                          │ (index built once, reused 50→5000)
  ┌───────────────────────────────────── RUNTIME (FastAPI + LangGraph, one process) ─────────────────────────────────┐
  │                                                                                                                   │
  │  user msg ─▶ [ingest_turn] ─▶ [retrieve_candidates] ──(stats: top1, margin)──▶ low conf? ──yes─▶ [clarify]⟲interrupt│
  │                                   │ global hybrid (vec+lexical, RRF)                                              │
  │                                   │ + optional capability-scoped union                                           │
  │                                   ▼                                                                              │
  │                               [plan] (1 LLM call: DAG + bindings | clarify | pick RAG/system_search)             │
  │                                   ▼                                                                              │
  │                            [validate_plan] (tools∈candidates, Pydantic args, bindings resolvable)               │
  │                                   ▼                                                                              │
  │                 ┌────────────▶ [execute_step] ──resolve binding──▶ risk=irreversible? ─yes─▶ [HITL]⟲interrupt    │
  │                 │                   │  invoke OpenAPI HTTP (retry/timeout/idempotency)                           │
  │                 │  bounded          │  post-validate response ─▶ scratchpad[step_id]=output                      │
  │                 │  replan ≤2        ▼                                                                            │
  │                 └──fail── [check] ──done?──no──▶ next step / ──yes──▶ [respond] (optional NL summary)            │
  │                                                                                                                   │
  │   State: LangGraph Postgres checkpointer (threads, interrupts)   Cache: Redis (embeddings, results, idempotency) │
  │   Tools-in-index: every API op  +  knowledge_retrieval(RAG)  +  system_search(logs/runs)                         │
  │   Observability: LangSmith traces + JSON logs ──feeds──▶ system_search                                            │
  └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Component descriptions (only survivors)

**Onboarding / Tool Registry.**
- Input: OpenAPI 3.x or Postman v2 collection + optional markdown docs.
- Normalize each operation into a tool record: `vendor`, `operation_id`, `method`, `path_template`, `base_url`, `input_schema`, `output_schema`, `auth_ref`.
- **Enrichment (LLM, per tool):** produce (1) a one-paragraph user-language capability description; (2) 5–10 synthetic utterances ("what a user would say to trigger this"); (3) per-parameter plain-language semantics + which params are user-suppliable vs. system-derived; (4) a **suggested** risk tier. Output is Pydantic-validated.
- **Risk tier requires human confirmation for anything suggested `irreversible`** (see §11). The LLM suggests; a human signs off the money-moving set. Cheap and worth it.
- Generate a Pydantic model from `input_schema` (via `datamodel-code-generator` or runtime `create_model`) and store it / its schema.
- Embed each synthetic utterance and the description as **separate rows** in `tool_embeddings` (multi-vector). Build the `tsvector` over name + description + utterances.
- Versioning: `(vendor, operation_id, version)` unique; new spec version = new rows, old kept for in-flight runs. Re-enrichment only for changed ops (diff on schema hash).

**Retrieval Layer.**
- Embed query (cache in Redis keyed by normalized text).
- Global hybrid: pgvector cosine top-N + Postgres full-text top-N → **Reciprocal Rank Fusion**. Lexical catches exact tool/param names and IDs the vector misses.
- Optional capability/vendor-scoped query (only when soft prior is high-margin) **unioned** in — never subtractive.
- Dedup utterance-rows → tool; take top-k=15.
- Emit confidence stats: top-1 fused score, margin to rank 2. These drive the clarify edge — **no LLM**.

**Planner (single LLM call).**
- Inputs: user msg, conversation state, top-k candidate tool *schemas* (name, description, params), risk tiers.
- Output (OpenAI structured output → Pydantic): one of
  - `Plan{steps:[Step{id,tool,arguments(may contain {{ref}}),risk}]}`
  - `Clarification{question, options?}`
  - `DirectAnswer` via selecting `knowledge_retrieval` / `system_search` as a step.
- Constraint enforced in prompt + post-validation: **may only use tools present in candidates**; may only put values into args that come from the user message or a `{{step.output.*}}` ref (anti-hallucination).

**Executor.**
- Topological walk. Per step: resolve `{{refs}}` from scratchpad → if unresolved, trigger bounded replan. Pre-validate args against the tool's Pydantic model. If risk ∈ {irreversible} (and write if config says so) → LangGraph `interrupt` with resolved args for human confirm. Build the HTTP request from the OpenAPI operation (path/query/body), inject auth, set timeout, retry on idempotent/5xx with backoff, attach idempotency key for money moves. Post-validate response; write to scratchpad. On unrecoverable failure within bounds → replan with the error as observation.

**Validation Layer.** Generated Pydantic models, pre + post. Hallucination mitigation = three layers: (1) planner constrained to candidate tools only; (2) Pydantic rejects unknown/missing/mistyped fields before any call; (3) a "provenance" check — every concrete arg value must trace to user text or a prior step output, else flagged.

**State.** LangGraph state object per turn (`thread_id, user_msg, candidates, plan, scratchpad, replan_count, pending_confirmation, status`). Postgres checkpointer persists threads + supports interrupt/resume for clarify and HITL. Redis: embedding cache, retrieval cache (short TTL), idempotency keys.

**Observability.** LangSmith spans per node; structured JSON logs of retrieval scores, chosen plan, validation failures, executions. `system_search` queries these logs/run tables.

---

## 8. Database schema (PostgreSQL + pgvector)

```sql
-- Tools (one row per API operation; also rows for knowledge_retrieval, system_search)
CREATE TABLE tools (
  id              BIGSERIAL PRIMARY KEY,
  vendor          TEXT NOT NULL,                 -- 'paypal', 'stripe'(distractor), 'system'
  operation_id    TEXT NOT NULL,
  version         TEXT NOT NULL DEFAULT 'v1',
  display_name    TEXT NOT NULL,
  http_method     TEXT,                          -- NULL for virtual tools (rag/system)
  path_template   TEXT,
  base_url        TEXT,
  capability      TEXT NOT NULL,                 -- open string, NOT an enum  (scale invariance)
  risk_tier       TEXT NOT NULL DEFAULT 'read',  -- 'read' | 'write' | 'irreversible'
  enriched_desc   TEXT NOT NULL,
  input_schema    JSONB NOT NULL DEFAULT '{}',   -- JSON schema -> Pydantic
  output_schema   JSONB NOT NULL DEFAULT '{}',
  param_semantics JSONB NOT NULL DEFAULT '{}',   -- per-param plain-language + suppliable flag
  auth_ref        TEXT,                          -- key into secret store / env
  schema_hash     TEXT NOT NULL,                 -- for change detection / re-enrich
  is_active       BOOLEAN NOT NULL DEFAULT TRUE,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (vendor, operation_id, version)
);

-- Multi-vector embeddings: one row per synthetic utterance + one per description
CREATE TABLE tool_embeddings (
  id        BIGSERIAL PRIMARY KEY,
  tool_id   BIGINT NOT NULL REFERENCES tools(id) ON DELETE CASCADE,
  kind      TEXT NOT NULL,                       -- 'utterance' | 'description'
  text      TEXT NOT NULL,
  embedding VECTOR(1536) NOT NULL,               -- text-embedding-3-small
  tsv       TSVECTOR
);
CREATE INDEX ON tool_embeddings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON tool_embeddings USING gin (tsv);

-- Runs / executions (durable beyond LangGraph checkpoints; feeds system_search)
CREATE TABLE runs (
  run_id     UUID PRIMARY KEY,
  thread_id  TEXT NOT NULL,
  user_msg   TEXT NOT NULL,
  plan       JSONB,
  status     TEXT NOT NULL,                      -- planning|awaiting_confirm|running|done|failed
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE step_executions (
  id           BIGSERIAL PRIMARY KEY,
  run_id       UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
  step_id      TEXT NOT NULL,
  tool_id      BIGINT REFERENCES tools(id),
  resolved_args JSONB,
  response      JSONB,
  status        TEXT NOT NULL,                   -- ok|failed|skipped|awaiting_confirm
  hitl_status   TEXT,                            -- pending|approved|rejected|null
  latency_ms    INTEGER,
  error         TEXT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Eval gold set (drives recall@k harness)
CREATE TABLE eval_gold (
  id           BIGSERIAL PRIMARY KEY,
  utterance    TEXT NOT NULL,
  expected_tool_ids BIGINT[] NOT NULL,
  capability   TEXT,
  notes        TEXT
);

-- LangGraph checkpointer tables are created by langgraph-checkpoint-postgres (not hand-rolled).
```

Notes: `capability`, `vendor`, `risk_tier` are **strings**, not enums — new vendors/categories are inserts, not migrations. Secrets are *referenced* (`auth_ref`), not stored in plaintext; resolved from env/secret store at execution.

---

## 9. LangGraph workflow design

**State (`TurnState`):** `thread_id, user_msg, history, candidates, candidate_stats, plan, scratchpad, replan_count, pending_confirmation, status, final_response`.

**Nodes & edges:**
1. `ingest_turn` → load thread history from checkpointer.
2. `retrieve_candidates` → hybrid search, compute stats. *(no LLM)*
3. **conditional**: if `top1 < τ_abs` → route to `fallback`(no good tool → try `knowledge_retrieval` or honest "can't"); elif `margin < τ_margin` among incompatible tools → `clarify`; else → `plan`.
4. `clarify` → emit question, `interrupt`. On resume, loop to `retrieve_candidates` with the enriched message.
5. `plan` → **1 LLM call** → `Plan | Clarification`. If clarification → node 4.
6. `validate_plan` → tools ∈ candidates? args typecheck? bindings statically resolvable or marked runtime? If invalid → bounded replan or `clarify`.
7. `execute_step` (iterative): resolve bindings → **conditional** risk gate: if `irreversible` (or write per config) → `hitl_confirm` (`interrupt` with resolved args). On approve → invoke → post-validate → scratchpad. On reject → abort gracefully.
8. **conditional** after each step: failure & `replan_count < 2` → `replan` (LLM, given error) → back to `validate_plan`; else next step or `respond`.
9. `respond` → optional 1 LLM summary call, or template the structured result. End.

**Interrupts** (the reason we need a checkpointer at all): `clarify` and `hitl_confirm` both suspend the graph and resume on user input — durable across process restarts via Postgres.

---

## 10. Evaluation design — recall@k vs N (the proof artifact)

**Why this is the headline deliverable:** the entire value claim is "accuracy holds as tools scale." The only honest way to show it is a **recall@k-vs-N curve** built on *hard* negatives.

**Gold set.** ~60–100 labeled `(utterance → expected_tool_id[s])` pairs over the real PayPal-style set, written by hand (not by the same LLM that enriched the tools — avoid shared-bias leakage). Include single-tool, multi-tool (create→send), and ambiguous cases.

**Distractor seeding (the methodology fix).** Grow N to 500 and 5000 by mixing:
- **Hard negatives (primary):** real OpenAPI specs from Stripe, Twilio, GitHub, Shopify, Slack, etc., run through the *same* enrichment pipeline. These are genuinely confusable — every payments API has "create payment," "list transactions," "refund." This is what makes the curve trustworthy.
- **Synthetic fillers (secondary):** LLM-generated plausible tools to pad to exact N. Kept as a minority; alone they'd make the curve optimistic.
- Report the **hard-negative ratio** alongside the curve so the number is interpretable.

**Metrics.**
- **recall@k** of the retrieval layer for k ∈ {1,5,10,20} at N ∈ {50, 500, 5000} — the core curve. Retrieval recall is measured *independently of the planner* so we know the ceiling.
- **End-to-end tool-selection accuracy** (planner picks the right tool[s] from candidates) at each N.
- **Clarification precision/recall** of the score-margin trigger.
- Latency p50/p95 of the retrieval step at each N.

**Targets (honest, monotonic decay expected):**
| N | recall@10 (target) | recall@20 |
|---|---|---|
| 50 | ≥ 0.97 | ≥ 0.99 |
| 500 | ≥ 0.92 | ≥ 0.96 |
| 5000 | ≥ 0.85 | ≥ 0.92 |

If recall@10 at 5000 lands below ~0.85, that is the signal to (a) improve enrichment (more/better utterances), (b) turn on the scoped-retrieval union more aggressively, or (c) revisit the Fork-1 boundary toward a gated-with-fallback design. The curve *decides* these, not opinion. Harness is runnable code emitting a CSV + plot in Phase 2.

---

## 11. Risk tiers + HITL design

**Tiers (string field on every tool):**
- `read` — no side effects (`list_transactions`, `get_invoice`, reports, `knowledge_retrieval`, `system_search`). Auto-execute.
- `write` — reversible/low-stakes mutation (`create_invoice` *draft*, `update_invoice`). Auto by default; confirm if config `confirm_write=true`.
- `irreversible` — moves money or makes external commitments (`send_invoice`, `refund`, `close_dispute`, `cancel_invoice`). **Always HITL.**

**Assignment:** LLM suggests at onboarding; **human signs off the `irreversible` set** (small, ~6–10 ops for PayPal). Cheap, and the blast radius of a misclassified irreversible tool is a financial incident — not a place for full automation.

**Gate mechanism:** before executing an `irreversible` step the executor hits a LangGraph `interrupt` presenting the **resolved** arguments ("Send invoice INV-123 for **$50.00** to **john@example.com** — confirm? [yes/no]"). Resume only on explicit yes. Idempotency key attached so a retry after timeout can't double-charge. Rejection aborts the run cleanly and reports what was/wasn't done.

This is also a defense against the binding/hallucination failure modes: the human sees the *actual resolved value* right before money moves.

---

## 12. Cost / latency analysis (round-trips per turn)

**Onboarding (offline, amortized):** ~1 enrichment LLM call per tool + embeddings. One-time per tool version. For 5000 tools this is a batch job, not a per-turn cost.

**Per turn — happy path:**
| Step | Type | LLM calls | ~Latency |
|---|---|---|---|
| query embedding | embed | (1 embed) | ~30–80 ms |
| hybrid retrieval | local DB | 0 | ~10–40 ms |
| clarify decision | arithmetic | 0 | ~0 |
| **plan** | **reasoning LLM** | **1** | ~1–3 s |
| validate args | local Pydantic | 0 | ~ms |
| execute | external HTTP | 0 | vendor-bound |
| respond | optional summary | 0 or 1 | ~0.5–1.5 s |

**Budget: 1 reasoning LLM call per turn** (the planner), + 1 embedding, + optional 1 summary. **Worst case ≤ 3 reasoning calls** (plan + ≤2 replans). The cut router and the planner-as-reranker are what keep this at ~1. Redis embedding/result cache trims repeat queries. This is the concrete payoff of cutting the router in Fork 3.

---

## 13. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Retrieval recall collapses at 5000 | Med | The whole eval harness exists to detect this early; multi-vector + hybrid + scoped union are the levers; Fork-1 boundary is the fallback. |
| Enrichment drift / bad synthetic utterances | Med | Utterances are the embedding target — bad ones poison retrieval. Eval catches it; keep enrichment prompt + outputs versioned and inspectable. |
| Optimistic eval (soft distractors) | High if ignored | Hard negatives from real foreign specs; report hard-negative ratio. |
| Hallucinated parameters → bad money move | Med | 3-layer validation (candidate-restriction, Pydantic, provenance) + HITL showing resolved values + idempotency keys. |
| Cross-vendor near-duplicate tools chosen | Med | Lexical/vendor signal in RRF; vendor in metadata; planner sees vendor and disambiguates. |
| Binding resolves to wrong/empty value | Med | Post-validation of step outputs; unresolved binding → bounded replan, not silent skip. |
| Bounded replan masks a real failure loop | Low | Hard caps (replan ≤2, steps ≤8); surface failure honestly to user. |
| Cost creep from extra LLM calls | Low | Budget enforced architecturally (router cut); caching. |
| Secret leakage | Med | Secrets referenced not stored; resolved at execution; never logged/embedded. |

---

## 14. Future MCP-native evolution

MCP is a **future enhancement, not the primary solution** — and importantly, **it doesn't change the core moat.** Retrieval over enriched descriptions is the durable part; MCP only standardizes *invocation*.

- **Today:** OpenAPI/Postman → registry → HTTP executor we build.
- **MCP step 1:** wrap onboarded vendors as MCP servers; the executor swaps its HTTP-from-OpenAPI path for an MCP client call. Registry, enrichment, retrieval, planner — unchanged.
- **MCP step 2:** when vendors ship native MCP servers, onboarding ingests their tool manifests directly. **Enrichment is still required** — MCP tool descriptions are written for models but are still terse and vendor-biased; our synthetic-utterance layer remains the accuracy lever. We do *not* assume MCP solves retrieval.
- **MCP step 3 (the real win):** MCP resource/prompt primitives can feed `knowledge_retrieval`; MCP sampling could host the planner. Still inside this architecture.

The point: even in a fully MCP-native world, the **retrieval + enrichment + bounded-plan** core is what makes 5000 tools usable. MCP changes the transport, not the scaling solution.

---

## Open decisions — please confirm before I build (Phase 2)

1. **Embedding model.** Plan: `text-embedding-3-small` (1536-d) for cost; switch to `-large` only if recall@k targets miss. OK?
2. **Planner model.** Plan: a single mid-tier reasoning model (e.g. `gpt-4o`/`gpt-4.1`-class) for the one per-turn call; cheap model for onboarding enrichment. Confirm you want me to keep this to one reasoning call/turn as designed.
3. **Distractor corpus.** I'll vendor a handful of real public OpenAPI specs (Stripe/Twilio/GitHub/Shopify/Slack) as hard negatives + synthetic fillers to hit exactly 500 and 5000. Acceptable to bundle those specs into the repo?
4. **Real execution target.** Phase 2 will execute the PayPal-style tools against a **local mock server** (FastAPI stub) rather than live PayPal — safe, deterministic, offline. Confirm mock-only for v1.
5. **HITL surface.** v1 confirmation is a chat-turn yes/no via LangGraph interrupt (no separate UI). OK?
6. **Scope of "no code changes" demo.** I'll prove scale invariance by re-running onboarding at N=50/500/5000 with the *same* code + the eval curve. Confirm that's the acceptance criterion for the scaling claim.
7. **Fork-1 default.** Ship with soft-signal + scoped union ON, hard gate OFF (boundary documented). Agree to start there and let the eval curve decide if/when to flip?

Tell me which of these to change. On your sign-off I build the runnable repo: Docker Compose stack, seeded tools + distractors, the LangGraph app, and the recall@k harness that emits the curve.
