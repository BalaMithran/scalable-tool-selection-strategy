"""Onboarding: OpenAPI/Postman -> normalized tool records -> (LLM enrich) ->
multi-vector embeddings -> Postgres. Scale invariance: capability/vendor/risk are
data, never code enums."""

import hashlib
import json
from typing import Any

from app.db import connect
from app.embeddings import embed_batch
from app.enrichment import enrich


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def normalize_openapi(spec: dict, vendor: str, base_url: str) -> list[dict]:
    """Flatten an OpenAPI 3.x spec into one record per operation."""
    out = []
    for path, methods in spec.get("paths", {}).items():
        for method, op in methods.items():
            if method.lower() not in ("get", "post", "put", "patch", "delete"):
                continue
            op_id = op.get("operationId") or f"{method}_{path}".strip("/").replace("/", "_")
            input_schema = _extract_params(op)
            out.append({
                "vendor": vendor,
                "operation_id": op_id,
                "version": "v1",
                "display_name": op.get("summary") or op_id,
                "http_method": method.upper(),
                "path_template": path,
                "base_url": base_url,
                "summary": op.get("summary", ""),
                "description": op.get("description", ""),
                "input_schema": input_schema,
                "output_schema": {},
                "auth_ref": f"{vendor}_key",
            })
    return out


def _extract_params(op: dict) -> dict:
    """Build a flat JSON-schema-ish object of params from path/query + requestBody."""
    props: dict[str, Any] = {}
    required: list[str] = []
    for p in op.get("parameters", []):
        props[p["name"]] = p.get("schema", {"type": "string"})
        if p.get("required"):
            required.append(p["name"])
    body = op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
    if body.get("properties"):
        props.update(body["properties"])
        required += body.get("required", [])
    return {"type": "object", "properties": props, "required": sorted(set(required))}


def onboard_openapi(spec: dict, vendor: str, base_url: str,
                    risk_overrides: dict[str, str] | None = None) -> int:
    """Parse + LLM-enrich + persist. Returns count. Used for the REAL tool set.

    risk_overrides: human-curated risk tiers that WIN over the LLM suggestion.
    The irreversible (money-moving) set is a financial-incident blast radius, so
    it is signed off as data, never left to the model (see DESIGN.md §11)."""
    risk_overrides = risk_overrides or {}
    ops = normalize_openapi(spec, vendor, base_url)
    records = []
    for op in ops:
        e = enrich(op)
        records.append({
            **op,
            "capability": e.capability,
            "risk_tier": risk_overrides.get(op["operation_id"], e.risk_tier),
            "enriched_desc": e.capability_desc,
            "param_semantics": e.param_semantics,
            "utterances": e.utterances,
            "schema_hash": _hash(op["input_schema"]),
        })
    return persist_bulk(records)


def persist_bulk(records: list[dict]) -> int:
    """Embed all texts in big batches, then insert tools + multi-vector rows."""
    texts: list[str] = []
    layout: list[tuple[int, str, str]] = []  # (record_idx, kind, text)
    for i, r in enumerate(records):
        layout.append((i, "description", r["enriched_desc"]))
        texts.append(r["enriched_desc"])
        for u in r.get("utterances", []):
            layout.append((i, "utterance", u))
            texts.append(u)

    vectors = embed_batch(texts)

    with connect() as conn, conn.cursor() as cur:
        tool_ids: list[int] = []
        for r in records:
            cur.execute(
                """INSERT INTO tools (vendor, operation_id, version, display_name,
                       http_method, path_template, base_url, capability, risk_tier,
                       enriched_desc, input_schema, output_schema, param_semantics,
                       auth_ref, schema_hash)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (vendor, operation_id, version) DO UPDATE
                       SET enriched_desc = EXCLUDED.enriched_desc
                   RETURNING id""",
                (r["vendor"], r["operation_id"], r["version"], r["display_name"],
                 r.get("http_method"), r.get("path_template"), r.get("base_url"),
                 r["capability"], r["risk_tier"], r["enriched_desc"],
                 json.dumps(r["input_schema"]), json.dumps(r.get("output_schema", {})),
                 json.dumps(r.get("param_semantics", {})), r.get("auth_ref"),
                 r.get("schema_hash", "")),
            )
            tid = cur.fetchone()["id"]
            tool_ids.append(tid)
            cur.execute("DELETE FROM tool_embeddings WHERE tool_id = %s", (tid,))

        for (rec_idx, kind, text), vec in zip(layout, vectors):
            cur.execute(
                """INSERT INTO tool_embeddings (tool_id, kind, text, embedding, tsv)
                   VALUES (%s,%s,%s,%s, to_tsvector('english', %s))""",
                (tool_ids[rec_idx], kind, text, vec, text),
            )
    return len(records)
