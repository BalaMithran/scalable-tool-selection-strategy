"""LLM enrichment at onboarding. Raw OpenAPI text retrieves poorly; this rewrites
each operation into user-language + synthetic utterances and embeds THAT. This is
the primary accuracy lever (see DESIGN.md)."""

import json

from openai import OpenAI
from pydantic import BaseModel, Field

from app.config import settings

_client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None

PROMPT = """You enrich an API operation so users can find it by natural language.

Operation:
  vendor: {vendor}
  operation_id: {operation_id}
  method: {method} {path}
  raw summary: {summary}
  raw description: {description}
  parameters: {params}

Produce:
- capability_desc: 1-2 plain-language sentences describing what a user accomplishes with this.
- utterances: 6-10 distinct things a real user might type to trigger this (varied phrasing, slang ok).
- capability: a short lowercase category (e.g. invoicing, payments, disputes, reporting, payouts, transactions).
- risk_tier: "read" (no side effects), "write" (reversible mutation), or "irreversible" (moves money / external commitment that cannot be undone).
- param_semantics: object mapping each parameter name to a short plain-language meaning.

Return ONLY a JSON object with keys: capability_desc, utterances, capability, risk_tier, param_semantics.
"""


class Enrichment(BaseModel):
    capability_desc: str
    utterances: list[str] = Field(min_length=3)
    capability: str
    risk_tier: str
    param_semantics: dict[str, str] = Field(default_factory=dict)


def enrich(op: dict) -> Enrichment:
    if _client is None:
        raise RuntimeError("OPENAI_API_KEY not set; cannot enrich.")
    prompt = PROMPT.format(
        vendor=op["vendor"],
        operation_id=op["operation_id"],
        method=op.get("http_method", ""),
        path=op.get("path_template", ""),
        summary=op.get("summary", ""),
        description=op.get("description", ""),
        params=json.dumps(op.get("input_schema", {}))[:1500],
    )
    resp = _client.chat.completions.create(
        model=settings.enrich_model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return Enrichment.model_validate_json(resp.choices[0].message.content)
