# Retrieval-Driven Agentic Tool Platform

Pick the right API(s) from a catalog of 50 → 5000+ tools **without ever showing the
LLM the full catalog**. Tool selection is a retrieval problem; the planner only
sees a small candidate set. Design rationale and the resolved design forks are in
[`DESIGN.md`](./DESIGN.md).

Stack: Python · FastAPI · LangGraph · OpenAI · PostgreSQL+pgvector · Redis · Pydantic.

---

## Quickstart

```bash
cp .env.example .env          # then put your OPENAI_API_KEY in .env
docker compose up -d --build  # db + redis + mock API + app

# seed the catalog: real PayPal-style set (LLM-enriched) + RAG/system tools
# + 500 hard-negative distractors + the eval gold set
docker compose exec app python -m scripts.seed --distractors 500
```

App on `http://localhost:8000`, mock PayPal on `:9000`.

### Talk to it

```bash
# multi-step plan with runtime binding (create_invoice -> {{s1.output.invoice_id}} -> send_invoice)
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message":"send a $50 invoice to john@example.com"}' | jq

# read query
curl -s localhost:8000/chat -d '{"message":"what was my sales volume last month?"}' \
  -H 'content-type: application/json' | jq

# RAG tool, selected like any other tool
curl -s localhost:8000/chat -d '{"message":"how long do refunds take?"}' \
  -H 'content-type: application/json' | jq

# inspect the retrieval layer directly (no planner)
curl -s 'localhost:8000/retrieve?q=is%20there%20an%20open%20dispute%20for%20user_123' | jq
```

**Irreversible tools (refund, send invoice, close dispute) pause for confirmation.**
A `send_invoice` step returns `status: needs_confirmation`. Approve it:

```bash
curl -s localhost:8000/chat -d '{"thread_id":"default","confirm":true}' \
  -H 'content-type: application/json' | jq
```

`"what happened in my last request?"` hits the `system_search` tool over the run logs.

---

## The proof: recall@k vs catalog size N

The accuracy claim is only as good as retrieval recall. This emits the curve over
**hard negatives** (synthetic tools reusing the same verbs/nouns across many fake
vendors — real foreign OpenAPI specs drop into the same path):

```bash
docker compose exec app python -m eval.run_eval --sizes 50 500 5000 --ks 1 5 10 20
# -> eval/results.csv  and  eval/recall_curve.png
```

Retrieval recall is measured **independently of the planner**, so it's the ceiling
the rest of the system inherits. Targets (honest, monotonic decay): recall@10
≥0.97 / 0.92 / 0.85 at N = 50 / 500 / 5000.

### Measured results (committed: [`eval/results.csv`](./eval/results.csv), [`eval/recall_curve.png`](./eval/recall_curve.png))

| N | recall@1 | recall@5 | recall@10 | recall@20 |
|---|---|---|---|---|
| 50 | 0.891 | 1.000 | 1.000 | 1.000 |
| 500 | 0.891 | 0.969 | 0.969 | 0.969 |
| 5000 | 0.891 | **0.969** | 0.969 | 0.969 |

Recall is **flat from 500 → 5000** — scale invariance, not a gesture. recall@5 at
5000 (0.969) clears the target. recall@1 is lower (0.891) by design: hard-negative
neighbors steal rank-1, but the right tool stays in the candidate set and the
planner reranks it — exactly why a hard routing gate is rejected (see `DESIGN.md` §3).

## Scale invariance (no code changes)

Reseed at any N — same code, data only:

```bash
docker compose exec app python -m scripts.seed --distractors 5000
```

---

## Local (non-Docker) dev

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# point .env DATABASE_URL/REDIS_URL/MOCK_BASE_URL at local services, then:
.venv/bin/python -m tests.test_smoke      # pure-logic checks, no DB/API key needed
```

---

## How it works (one turn)

```
msg ─▶ retrieve (embed + hybrid vector/lexical RRF, no LLM) ─▶ confidence stats
     ├─ low score   ─▶ "no tool"
     ├─ low margin  ─▶ clarify
     └─ ok ─▶ plan (1 LLM call: DAG + {{bindings}} | clarify) ─▶ validate (Pydantic)
            ─▶ execute (resolve bindings ▸ HITL gate on irreversible ▸ call mock API
                        ▸ response check ▸ bounded replan ≤2) ─▶ respond
```

Per-turn cost: **1 embedding + 1 planner LLM call** (≤3 reasoning calls worst case).
RAG (`knowledge_retrieval`) and System Search (`system_search`) are ordinary tools
in the same index — the planner selects them like any API.

## Limitations & what I'd do next

Deliberate scope cuts for a take-home, with the honest trade-off and the upgrade path.
These are the things I'd expect a reviewer to probe, so I'm naming them first.

**1. LangGraph is used shallowly.** HITL and clarification pause via a Redis-persisted
pending state + `resume_turn`, not LangGraph's `interrupt()` + a durable checkpointer.
The graph (`retrieve → plan → execute`, with the bounded-replan loop) is real, but the
human-in-the-loop control flow lives beside it rather than inside it.
*Next:* move pauses into the graph with `interrupt()` and the Postgres checkpointer so a
turn is a single resumable graph execution surviving process restarts — which is what
DESIGN.md §9 specifies as the production target.

**2. The eval's distractors are synthetic, not real foreign specs.** DESIGN.md §10 argues
the gold standard for hard negatives is real OpenAPI specs (Stripe/Twilio/…) run through
the same enrichment. The shipped harness uses *templated* neighbors (`charge_card`,
`schedule_disbursement`, … — same semantic field, distinct ops) with many vendor copies.
That makes the catalog clone-dense (a *harder* but less realistic stress), so read
recall@5 = 0.969 as "robust to a large adversarial catalog," not "validated against real
multi-vendor APIs." *Next:* vendor 2–3 real specs through `onboard_openapi()` (the path
already exists) and regenerate the curve; expect recall to move and the lexical/vector
balance to need retuning.

**3. Risk tiers need human curation per vendor.** LLM enrichment mis-tagged money-moving
tools as `write`; the irreversible set is overridden by a hand-curated list in
`scripts/seed.py`. This is intentional (a financial-incident blast radius shouldn't be
model-trusted) but it means onboarding a new vendor needs a human to sign off its
irreversible set — data, not code, yet not zero-touch. *Next:* a review queue surfacing
LLM-suggested tiers for one-click human confirmation.

**4. Test coverage is thin.** `tests/test_smoke.py` covers the pure logic (bindings,
validation/provenance, parsing, distractor gen) and the eval covers retrieval; there are
no tests for the executor's HTTP path, HITL resume, or the graph wiring. *Next:* add an
e2e test against the mock (create→bind→send) and a resume test.

**5. Production-readiness cuts (flagged with `# ponytail:` in code).** One DB connection
per call (no pool), synchronous `httpx`, no auth/rate-limiting on the API, in-repo KB
instead of a docs pipeline, tools execute against a local mock. All fine for a single-node
demo; none are load-bearing for the architecture.

**6. Margin-based clarification is dormant.** `CONF_MARGIN_MIN=0.0` because the clone-dense
catalog produces near-tied scores that would over-trigger it; semantic clarification is
handled by the planner instead. With realistic distractors the margin gate is worth
re-enabling and tuning.
