"""Synthetic distractor tools to stress retrieval up to N=500/5000. These are HARD
negatives: they reuse the same verbs/nouns as the real PayPal set (create payment,
refund, list transactions, open dispute...) across many fake vendors, so they sit
close in embedding space. Templated (no per-tool LLM) to keep seeding cheap.

DESIGN.md note: real foreign OpenAPI specs (Stripe/Twilio/...) drop into the SAME
onboarding path via onboard_openapi(); these templates are a self-contained,
offline stand-in producing the same kind of confusability."""

import hashlib

# (action, resource, capability, risk, params)
# HARD NEGATIVES: same semantic field as the real PayPal ops (charge/refund/bill/
# case/disbursement...) but DISTINCT operations -- not exact clones of the gold
# targets. This measures retrieval quality, not deduplication of identical twins.
_TEMPLATES = [
    ("charge", "card", "payments", "irreversible", {"amount": "number", "card": "string"}),
    ("reverse", "charge", "payments", "irreversible", {"amount": "number"}),
    ("authorize", "card", "payments", "irreversible", {"amount": "number"}),
    ("list", "ledger_entry", "transactions", "read", {}),
    ("get", "ledger_entry", "transactions", "read", {}),
    ("create", "bill", "billing", "write", {"amount": "number", "customer": "string"}),
    ("email", "receipt", "billing", "irreversible", {}),
    ("void", "bill", "billing", "write", {}),
    ("open", "case", "support", "write", {"reason": "string"}),
    ("resolve", "case", "support", "irreversible", {}),
    ("send", "sms", "messaging", "irreversible", {"to": "string", "body": "string"}),
    ("create", "plan", "subscriptions", "write", {"price": "number"}),
    ("cancel", "membership", "subscriptions", "write", {}),
    ("get", "contact", "crm", "read", {}),
    ("create", "lead", "crm", "write", {"email": "string"}),
    ("schedule", "disbursement", "treasury", "irreversible", {"amount": "number", "account": "string"}),
    ("list", "shipment", "logistics", "read", {}),
    ("create", "label", "logistics", "write", {"address": "string"}),
    ("upload", "document", "storage", "write", {"path": "string"}),
    ("create", "meeting", "calendar", "write", {"title": "string", "time": "string"}),
]

_UTTERANCE_TEMPLATES = [
    "{action} a {resource}",
    "can you {action} the {resource} for me",
    "i need to {action} a {resource}",
    "{action} {resource} now",
    "please {action} this {resource}",
]


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def generate(n: int, exclude_vendor: str = "paypal") -> list[dict]:
    """Generate n distractor tool records (persist_bulk-compatible)."""
    records: list[dict] = []
    vendor_idx = 0
    while len(records) < n:
        vendor = f"vendor_{vendor_idx:04d}"
        if vendor == exclude_vendor:
            vendor_idx += 1
            continue
        for action, resource, capability, risk, params in _TEMPLATES:
            if len(records) >= n:
                break
            op_id = f"{action}_{resource}"
            desc = f"{action.capitalize()} a {resource} via {vendor}'s {capability} API."
            utts = [t.format(action=action, resource=resource) for t in _UTTERANCE_TEMPLATES]
            schema = {"type": "object", "properties":
                      {k: {"type": v} for k, v in params.items()},
                      "required": list(params)}
            records.append({
                "vendor": vendor, "operation_id": op_id, "version": "v1",
                "display_name": f"{action} {resource}", "http_method": "POST",
                "path_template": f"/{resource}s", "base_url": f"http://{vendor}.example",
                "capability": capability, "risk_tier": risk,
                "enriched_desc": desc, "input_schema": schema, "output_schema": {},
                "param_semantics": {k: k for k in params}, "auth_ref": f"{vendor}_key",
                "utterances": utts, "schema_hash": _hash(op_id + vendor),
            })
        vendor_idx += 1
    return records[:n]
