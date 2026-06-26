"""Seed the catalog: real PayPal-style set (LLM-enriched) + virtual tools (RAG,
system_search) + N synthetic hard-negative distractors + the eval gold set.

  python -m scripts.seed --distractors 500

Scale invariance demo: rerun with --distractors 5000 and NO code changes."""

import argparse
import json
from pathlib import Path

import yaml

from app.db import connect
from app.distractors import generate
from app.onboarding import onboard_openapi, persist_bulk

ROOT = Path(__file__).resolve().parent.parent

# Human-signed-off irreversible (money-moving / external commitment) set for PayPal.
# Wins over the LLM's risk suggestion. This is the HITL gate's source of truth.
PAYPAL_IRREVERSIBLE = {
    "send_invoice", "refund_payment", "capture_payment", "create_payout",
    "close_dispute", "cancel_invoice", "cancel_payout",
}

VIRTUAL = [
    {
        "vendor": "system", "operation_id": "knowledge_retrieval", "version": "v1",
        "display_name": "Knowledge retrieval (RAG)", "http_method": None,
        "path_template": None, "base_url": None, "capability": "knowledge",
        "risk_tier": "read",
        "enriched_desc": "Answer general questions about fees, policies, refunds, disputes, payouts and how features work, using the knowledge base.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        "output_schema": {}, "param_semantics": {"query": "the user's question"},
        "auth_ref": None, "schema_hash": "kb",
        "utterances": ["what are the fees", "how do refunds work", "explain disputes",
                       "how long do payouts take", "what is your refund policy",
                       "how does invoicing work"],
    },
    {
        "vendor": "system", "operation_id": "system_search", "version": "v1",
        "display_name": "System search (logs/runs)", "http_method": None,
        "path_template": None, "base_url": None, "capability": "system",
        "risk_tier": "read",
        "enriched_desc": "Look up what happened in the user's recent requests: which tools ran, their status, and any errors.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": []},
        "output_schema": {}, "param_semantics": {"query": "what to look up"},
        "auth_ref": None, "schema_hash": "sys",
        "utterances": ["what happened in my last request", "did my invoice send",
                       "show me my recent activity", "what tools ran just now",
                       "why did my last action fail", "status of my last request"],
    },
]


def seed_gold():
    gold = yaml.safe_load((ROOT / "eval" / "gold.yaml").read_text())
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM eval_gold")
        for item in gold:
            ops = item["expected"] if isinstance(item["expected"], list) else [item["expected"]]
            cur.execute(
                "SELECT id FROM tools WHERE operation_id = ANY(%s) AND vendor IN ('paypal','system')",
                (ops,),
            )
            ids = [r["id"] for r in cur.fetchall()]
            cur.execute(
                "INSERT INTO eval_gold (utterance, expected_tool_ids, capability) VALUES (%s,%s,%s)",
                (item["utterance"], ids, item.get("capability")),
            )
    print(f"seeded {len(gold)} gold examples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distractors", type=int, default=0)
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()

    if not args.skip_real:
        spec = json.loads((ROOT / "data" / "paypal_openapi.json").read_text())
        overrides = {op: "irreversible" for op in PAYPAL_IRREVERSIBLE}
        n = onboard_openapi(spec, vendor="paypal", base_url="", risk_overrides=overrides)  # base_url filled by mock at runtime
        print(f"onboarded {n} real PayPal-style tools (LLM-enriched)")
        persist_bulk(VIRTUAL)
        print(f"onboarded {len(VIRTUAL)} virtual tools (RAG + system_search)")

    if args.distractors:
        recs = generate(args.distractors)
        persist_bulk(recs)
        print(f"seeded {len(recs)} distractor tools")

    seed_gold()

    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) AS c FROM tools")
        print(f"total tools in catalog: {cur.fetchone()['c']}")


if __name__ == "__main__":
    main()
