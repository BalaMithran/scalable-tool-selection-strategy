"""Planner: ONE LLM call. Sees only the retrieved candidates (never the full
catalog). Doubles as the final reranker. Emits a structured DAG plan with
declarative runtime bindings, OR a clarification. No free-form ReAct."""

import json

from openai import OpenAI

from app.config import settings
from app.models import Candidate, Clarification, Plan

_client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None

SYSTEM = """You are a tool-planning agent. Build a plan from ONLY the candidate tools given.

Rules:
- Use only tools whose operation_id is in the candidate list. Never invent tools or parameters.
- Only put a value into an argument if it came from the user's message OR a previous step's output.
- For a value produced at runtime by an earlier step, use a binding: {{<step_id>.output.<field>}}.
  Example: create then send an invoice ->
    s1 create_invoice {amount, recipient}; s2 send_invoice {invoice_id: "{{s1.output.invoice_id}}"}
- If required info is missing or the request is ambiguous between incompatible tools, return a clarification instead of guessing.
- Keep plans minimal: the fewest steps that satisfy the request.

Return ONLY a JSON object, one of:
  {"kind":"plan","steps":[{"id":"s1","tool":"<operation_id>","arguments":{...}}, ...]}
  {"kind":"clarification","question":"...","options":["...","..."]}"""


def plan(user_msg: str, candidates: list[Candidate], observation: str | None = None) -> Plan | Clarification:
    if _client is None:
        raise RuntimeError("OPENAI_API_KEY not set; cannot plan.")

    cand_view = [
        {
            "operation_id": c.operation_id,
            "vendor": c.vendor,
            "what_it_does": c.enriched_desc,
            "risk": c.risk_tier,
            "parameters": c.input_schema.get("properties", {}),
            "required": c.input_schema.get("required", []),
        }
        for c in candidates
    ]
    user = f"User request: {user_msg}\n\nCandidate tools:\n{json.dumps(cand_view, indent=2)}"
    if observation:
        user += f"\n\nA previous attempt failed. Observation:\n{observation}\nReplan to fix it."

    resp = _client.chat.completions.create(
        model=settings.planner_model,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
    )
    try:
        data = json.loads(resp.choices[0].message.content)
        if data.get("kind") == "clarification":
            return Clarification.model_validate(data)
        return Plan.model_validate(data)
    except (json.JSONDecodeError, ValueError):
        return Clarification(question="I couldn't form a valid plan. Can you rephrase?")
