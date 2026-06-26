"""RAG (knowledge_retrieval) and System Search (system_search) are ordinary tools
in the same index/registry. The planner selects them like any API tool; the
executor dispatches them here instead of over HTTP."""

import numpy as np

from app.db import connect
from app.embeddings import embed, embed_batch

VIRTUAL_TOOLS = ["knowledge_retrieval", "system_search"]

# ponytail: tiny in-repo KB instead of a docs pipeline. Swap for a real corpus +
# table when there are actual docs to index; the retrieval shape is identical.
_KB = [
    ("Fees", "Standard invoices incur a 2.9% + $0.30 fee per transaction. Refunds return the variable fee but not the fixed fee."),
    ("Disputes", "A buyer can open a dispute within 180 days. Sellers should respond within 7 days or the case auto-resolves for the buyer."),
    ("Refunds", "Refunds can be full or partial and are typically processed within 3-5 business days back to the original payment method."),
    ("Payouts", "Payouts to a bank account settle in 1-3 business days. Same-day payout incurs a 1% fee capped at $10."),
    ("Invoicing", "Invoices must be created as a draft, then explicitly sent. Sending an invoice emails the recipient a payment link."),
]
_kb_vecs: list[list[float]] | None = None


def _kb_vectors() -> list[list[float]]:
    global _kb_vecs
    if _kb_vecs is None:
        _kb_vecs = embed_batch([f"{t}: {b}" for t, b in _KB])
    return _kb_vecs


def knowledge_retrieval(args: dict) -> dict:
    q = args.get("query") or args.get("question") or ""
    qv = np.array(embed(q))
    sims = [float(np.dot(qv, np.array(v)) / (np.linalg.norm(qv) * np.linalg.norm(v)))
            for v in _kb_vectors()]
    best = int(np.argmax(sims))
    title, body = _KB[best]
    return {"answer": body, "source": title, "score": round(sims[best], 3)}


def system_search(args: dict, thread_id: str = "default") -> dict:
    """Answer "what happened in my last request?" from run/step logs."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT run_id, user_msg, status, created_at FROM runs "
            "WHERE thread_id = %s ORDER BY created_at DESC LIMIT 1",
            (thread_id,),
        )
        run = cur.fetchone()
        if not run:
            return {"answer": "No prior requests found for this thread."}
        cur.execute(
            "SELECT step_id, status, error FROM step_executions "
            "WHERE run_id = %s ORDER BY id", (run["run_id"],),
        )
        steps = cur.fetchall()
    return {
        "last_request": run["user_msg"],
        "status": run["status"],
        "steps": [{"step": s["step_id"], "status": s["status"], "error": s["error"]} for s in steps],
    }


def dispatch_virtual(operation_id: str, args: dict, thread_id: str) -> dict:
    if operation_id == "knowledge_retrieval":
        return knowledge_retrieval(args)
    if operation_id == "system_search":
        return system_search(args, thread_id)
    raise ValueError(f"not a virtual tool: {operation_id}")
