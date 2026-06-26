"""Runnable checks for the pure logic (no DB / no OpenAI needed):
binding resolution, arg validation/provenance, OpenAPI parsing, distractor gen.

  python -m tests.test_smoke
"""

import json
from pathlib import Path

from app.distractors import generate
from app.executor import _resolve
from app.onboarding import normalize_openapi
from app.validation import validate_args

ROOT = Path(__file__).resolve().parent.parent


def test_binding_resolution():
    scratch = {"s1": {"output": {"invoice_id": "INV-9", "amount": 50}}}
    assert _resolve("{{s1.output.invoice_id}}", scratch) == "INV-9"      # typed passthrough
    assert _resolve("{{s1.output.amount}}", scratch) == 50               # int preserved
    assert _resolve("id is {{s1.output.invoice_id}}", scratch) == "id is INV-9"  # embedded
    assert _resolve("literal", scratch) == "literal"


def test_validation_and_provenance():
    schema = {"type": "object",
              "properties": {"amount": {"type": "number"}, "recipient": {"type": "string"}},
              "required": ["amount", "recipient"]}
    assert validate_args(schema, {"amount": 50, "recipient": "a@b.com"})[0] is True
    assert validate_args(schema, {"amount": 50})[0] is False               # missing required
    assert validate_args(schema, {"amount": 50, "recipient": "x", "evil": 1})[0] is False  # hallucinated
    # unresolved binding is skipped here (executor catches it at runtime)
    assert validate_args({"type": "object", "properties": {"invoice_id": {"type": "string"}},
                          "required": ["invoice_id"]},
                         {"invoice_id": "{{s1.output.invoice_id}}"})[0] is True


def test_openapi_parse():
    spec = json.loads((ROOT / "data" / "paypal_openapi.json").read_text())
    ops = normalize_openapi(spec, "paypal", "")
    ids = {o["operation_id"] for o in ops}
    assert "create_invoice" in ids and "send_invoice" in ids and "refund_payment" in ids
    ci = next(o for o in ops if o["operation_id"] == "create_invoice")
    assert "amount" in ci["input_schema"]["properties"]


def test_distractors():
    recs = generate(50)
    assert len(recs) == 50
    assert all(r["utterances"] for r in recs)
    assert recs[0]["vendor"] != "paypal"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all smoke tests passed")
