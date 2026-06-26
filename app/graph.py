"""LangGraph workflow: ingest -> retrieve -> (clarify | no_tool | plan) ->
validate -> execute (with risk gate + bounded replan). HITL and clarification are
pause states the graph returns to the caller; resume re-enters at execute with the
persisted scratchpad. Per-turn cost: 1 embedding + 1 planner LLM call (+<=2 replans)."""

import json
import uuid

import redis
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.db import connect
from app.executor import NeedsConfirmation, StepFailed, execute
from app.models import Clarification, Plan
from app.planner import plan as plan_llm
from app.retrieval import retrieve

_redis = redis.from_url(settings.redis_url)


def _tools_by_opids(opids: list[str]) -> dict[str, dict]:
    if not opids:
        return {}
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT operation_id, http_method, base_url, path_template,
                      risk_tier, input_schema
               FROM tools WHERE operation_id = ANY(%s)""",
            (opids,),
        )
        return {r["operation_id"]: r for r in cur.fetchall()}


def _save_run(state: dict):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO runs (run_id, thread_id, user_msg, plan, status) VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT (run_id) DO UPDATE SET status=EXCLUDED.status, plan=EXCLUDED.plan",
            (state["run_id"], state["thread_id"], state["message"],
             json.dumps(state["plan"]) if state.get("plan") else None, state["status"]),
        )
        cur.execute("DELETE FROM step_executions WHERE run_id = %s", (state["run_id"],))
        for r in state.get("results", []):
            cur.execute(
                "INSERT INTO step_executions (run_id, step_id, status, resolved_args, response, error) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (state["run_id"], r["step_id"], r["status"],
                 json.dumps(r["resolved_args"]), json.dumps(r.get("response")), r.get("error")),
            )


# ---- nodes ----

def n_retrieve(state: dict) -> dict:
    rr = retrieve(state["message"])
    state["candidates"] = rr.candidates
    state["cand_ids"] = {c.operation_id for c in rr.candidates}
    if not rr.candidates or rr.top1 < settings.conf_abs_min:
        state["status"] = "no_tool"
        state["final"] = "No tool confidently matches that request."
    elif rr.margin < settings.conf_margin_min:
        state["status"] = "needs_clarification"
        names = ", ".join(c.display_name for c in rr.candidates[:3])
        state["final"] = f"Did you mean one of these? {names}"
    else:
        state["status"] = "planning"
    return state


def route_retrieve(state: dict) -> str:
    return {"planning": "plan"}.get(state["status"], END)


def n_plan(state: dict) -> dict:
    # On a resume-triggered replan the candidates aren't in state yet; fetch them.
    if "candidates" not in state:
        rr = retrieve(state["message"])
        state["candidates"] = rr.candidates
        state["cand_ids"] = {c.operation_id for c in rr.candidates}
    out = plan_llm(state["message"], state["candidates"], state.get("observation"))
    if isinstance(out, Clarification):
        state["status"] = "needs_clarification"
        state["final"] = out.question
        return state
    # validate: only candidate tools allowed, and bounded step count
    bad = [s.tool for s in out.steps if s.tool not in state["cand_ids"]]
    if bad:
        state["status"] = "failed"
        state["final"] = f"Planner referenced non-candidate tools: {bad}"
        return state
    if len(out.steps) > settings.max_steps:
        state["status"] = "failed"
        state["final"] = f"Plan exceeds the {settings.max_steps}-step budget."
        return state
    state["plan"] = out.model_dump()
    state["status"] = "ready"
    return state


def route_plan(state: dict) -> str:
    return "execute" if state["status"] == "ready" else END


def n_execute(state: dict) -> dict:
    plan = Plan(**state["plan"])
    opids = list({s.tool for s in plan.steps})
    tools = _tools_by_opids(opids)
    scratch = state.get("scratchpad", {})
    try:
        results, _ = execute(plan, tools, state["thread_id"], scratch,
                             start_index=state.get("start_index", 0),
                             confirmed=state.get("confirmed", False))
        state["results"] = state.get("results", []) + [r.model_dump() for r in results]
        state["status"] = "done"
        state["final"] = _summarize(state["results"])
    except NeedsConfirmation as nc:
        idx = next(i for i, s in enumerate(plan.steps) if s.id == nc.step.step_id)
        _redis.set(f"pending:{state['thread_id']}", json.dumps({
            "run_id": state["run_id"], "message": state["message"],
            "plan": state["plan"], "scratchpad": scratch, "start_index": idx,
            "prior_results": state.get("results", []),
        }), ex=3600)
        state["status"] = "needs_confirmation"
        state["pending"] = nc.step.model_dump()
        state["final"] = f"Confirm before I run {nc.step.tool}: {nc.step.resolved_args}"
    except StepFailed as sf:
        if state.get("replan_count", 0) < settings.max_replans:
            state["replan_count"] = state.get("replan_count", 0) + 1
            state["observation"] = sf.msg
            state["status"] = "replan"
            # the replanned plan is fresh; execute it from the top (scratchpad kept)
            state["start_index"] = 0
            state["confirmed"] = False
        else:
            state["status"] = "failed"
            state["final"] = f"Failed after retries: {sf.msg}"
    return state


def route_execute(state: dict) -> str:
    return "plan" if state["status"] == "replan" else END


def _summarize(results: list[dict]) -> str:
    if not results:
        return "Done."
    last = results[-1]
    return f"Done. {len(results)} step(s) executed. Final output: {last.get('response')}"


def build_graph():
    g = StateGraph(dict)
    g.add_node("retrieve", n_retrieve)
    g.add_node("plan", n_plan)
    g.add_node("execute", n_execute)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", route_retrieve, {"plan": "plan", END: END})
    g.add_conditional_edges("plan", route_plan, {"execute": "execute", END: END})
    g.add_conditional_edges("execute", route_execute, {"plan": "plan", END: END})
    return g.compile()


GRAPH = build_graph()


def run_turn(message: str, thread_id: str = "default") -> dict:
    state = {"message": message, "thread_id": thread_id, "run_id": str(uuid.uuid4()),
             "scratchpad": {}, "results": [], "replan_count": 0, "status": "init"}
    out = GRAPH.invoke(state)
    _save_run(out)
    return out


def resume_turn(thread_id: str, confirm: bool) -> dict:
    raw = _redis.get(f"pending:{thread_id}")
    if not raw:
        return {"status": "failed", "final": "No pending confirmation."}
    p = json.loads(raw)
    _redis.delete(f"pending:{thread_id}")
    if not confirm:
        state = {"run_id": p["run_id"], "thread_id": thread_id, "message": p["message"],
                 "plan": p["plan"], "results": p["prior_results"], "status": "failed",
                 "final": "Cancelled by user."}
        _save_run(state)
        return state
    state = {"message": p["message"], "thread_id": thread_id, "run_id": p["run_id"],
             "plan": p["plan"], "scratchpad": p["scratchpad"], "start_index": p["start_index"],
             "confirmed": True, "results": p["prior_results"], "replan_count": 0,
             "status": "ready"}
    # jump straight to execute
    out = n_execute(state)
    while out["status"] == "replan":
        out = n_plan(out)
        if out["status"] == "ready":
            out = n_execute(out)
        else:
            break
    _save_run(out)
    return out
