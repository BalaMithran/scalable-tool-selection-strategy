"""Hybrid retrieval: vector (pgvector cosine) + lexical (Postgres FTS), fused by
Reciprocal Rank Fusion. Multi-vector rows deduped to tools. Returns candidates +
confidence stats (top-1 score, rank1->rank2 margin) which drive clarify/no-tool
decisions WITHOUT any LLM call."""

from dataclasses import dataclass

from app.config import settings
from app.db import connect
from app.embeddings import embed
from app.models import Candidate

RRF_C = 60  # standard RRF constant


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    top1: float
    margin: float  # fused-score gap between rank 1 and rank 2


def _vector_ranks(cur, qvec, pool: int) -> dict[int, int]:
    # EXACT nearest-per-tool via a full scan + MIN aggregate. At this scale
    # (~10^4-10^5 embedding rows) exact is fast and, crucially, correct: an
    # approximate ORDER BY <=> LIMIT lets dense clone clusters crowd a real
    # tool's only row out of the candidate window and silently drops it.
    # ponytail: revisit at 10^6+ rows -> HNSW with raised ef_search + dedup.
    cur.execute(
        """
        SELECT tool_id, MIN(embedding <=> %s::vector) AS dist
        FROM tool_embeddings
        GROUP BY tool_id
        ORDER BY dist ASC
        LIMIT %s
        """,
        (qvec, pool),
    )
    return {r["tool_id"]: i for i, r in enumerate(cur.fetchall())}


def _lexical_ranks(cur, query: str, pool: int) -> dict[int, int]:
    # plainto_tsquery ANDs the terms => high precision. Over a clone-heavy
    # multi-vendor catalog an OR query floods the fusion with 1-shared-token
    # distractors and degrades recall, so we keep lexical strict: it only fires
    # for genuinely term-matching tools, and the vector signal carries recall.
    cur.execute(
        """
        SELECT tool_id, MAX(ts_rank(tsv, plainto_tsquery('english', %s))) AS rank
        FROM tool_embeddings
        WHERE tsv @@ plainto_tsquery('english', %s)
        GROUP BY tool_id
        ORDER BY rank DESC
        LIMIT %s
        """,
        (query, query, pool),
    )
    return {r["tool_id"]: i for i, r in enumerate(cur.fetchall())}


def retrieve(query: str, k: int | None = None, capability: str | None = None) -> RetrievalResult:
    k = k or settings.top_k
    pool = max(k * 4, 40)
    qvec = embed(query)

    with connect() as conn, conn.cursor() as cur:
        vrank = _vector_ranks(cur, qvec, pool)
        lrank = _lexical_ranks(cur, query, pool)

        # Reciprocal Rank Fusion over the union of both result sets.
        fused: dict[int, float] = {}
        for ranks in (vrank, lrank):
            for tool_id, rank in ranks.items():
                fused[tool_id] = fused.get(tool_id, 0.0) + 1.0 / (RRF_C + rank)

        # Soft capability prior (Fork 1): ADDITIVE boost, never removes candidates.
        if capability:
            cur.execute(
                "SELECT id FROM tools WHERE capability = %s", (capability,)
            )
            boost = {r["id"] for r in cur.fetchall()}
            for tid in fused:
                if tid in boost:
                    fused[tid] += 1.0 / RRF_C  # one-rank-worth nudge

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        if not ranked:
            return RetrievalResult(candidates=[], top1=0.0, margin=0.0)

        ids = [tid for tid, _ in ranked]
        cur.execute(
            """SELECT id, vendor, operation_id, display_name, capability,
                      risk_tier, enriched_desc, input_schema
               FROM tools WHERE id = ANY(%s)""",
            (ids,),
        )
        rows = {r["id"]: r for r in cur.fetchall()}

    cands = []
    for tid, score in ranked:
        r = rows.get(tid)
        if not r:
            continue
        cands.append(Candidate(tool_id=tid, score=round(score, 6), **{
            k2: r[k2] for k2 in ("vendor", "operation_id", "display_name",
                                 "capability", "risk_tier", "enriched_desc", "input_schema")
        }))

    scores = [c.score for c in cands]
    top1 = scores[0] if scores else 0.0
    margin = (scores[0] - scores[1]) if len(scores) > 1 else top1
    return RetrievalResult(candidates=cands, top1=top1, margin=margin)
