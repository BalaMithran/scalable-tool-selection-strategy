from fastapi import FastAPI

from app.graph import resume_turn, run_turn
from app.models import ChatRequest, ChatResponse, Plan, StepResult
from app.retrieval import retrieve

app = FastAPI(title="Retrieval-Driven Tool Agent")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/retrieve")
def retrieve_endpoint(q: str, k: int = 15):
    """Inspect the retrieval layer directly (the core of the system)."""
    rr = retrieve(q, k=k)
    return {
        "top1": rr.top1, "margin": rr.margin,
        "candidates": [
            {"operation_id": c.operation_id, "vendor": c.vendor,
             "capability": c.capability, "risk": c.risk_tier, "score": c.score}
            for c in rr.candidates
        ],
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    out = resume_turn(req.thread_id, req.confirm) if req.confirm is not None \
        else run_turn(req.message, req.thread_id)

    status_map = {
        "done": "done", "needs_clarification": "needs_clarification",
        "needs_confirmation": "needs_confirmation", "no_tool": "no_tool",
        "failed": "failed",
    }
    return ChatResponse(
        status=status_map.get(out["status"], "failed"),
        message=out.get("final", ""),
        plan=Plan(**out["plan"]) if out.get("plan") else None,
        steps=[StepResult(**r) for r in out.get("results", [])],
        pending_confirmation=out.get("pending"),
    )
