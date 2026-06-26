"""Validation: build a Pydantic model per tool from its stored JSON schema and
validate resolved args before execution. Three anti-hallucination layers live
across the system; this file is layers 2 (schema) and 3 (provenance)."""

import re
from typing import Any, Optional

from pydantic import ValidationError, create_model

_BINDING = re.compile(r"\{\{[\w.]+\}\}")
_JSON_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool,
               "array": list, "object": dict}


def _optional_model(input_schema: dict) -> type:
    """All-optional model, used to typecheck the values that ARE present."""
    fields: dict[str, Any] = {}
    for name, spec in input_schema.get("properties", {}).items():
        py = _JSON_TYPES.get(spec.get("type", "string"), str)
        fields[name] = (Optional[py], None)
    return create_model("ToolArgs", **fields)  # type: ignore[call-overload]


def validate_args(input_schema: dict, args: dict) -> tuple[bool, str | None]:
    """Validate resolved args. A required field supplied as an unresolved binding
    ({{...}}) counts as present (the executor resolves/validates it at runtime)."""
    binding_keys = {k for k, v in args.items()
                    if isinstance(v, str) and _BINDING.search(v)}
    concrete = {k: v for k, v in args.items() if k not in binding_keys}

    # Layer 2a: typecheck the concrete values.
    try:
        _optional_model(input_schema)(**concrete)
    except ValidationError as e:
        return False, e.errors()[0].get("msg", "validation error")

    # Layer 2b: required fields must be present (concrete or via a binding).
    required = set(input_schema.get("required", []))
    present = set(concrete) | binding_keys
    missing = required - present
    if missing:
        return False, f"missing required parameters: {sorted(missing)}"

    # Layer 3 (provenance): reject args not declared in the schema = hallucinated.
    extra = set(args) - set(input_schema.get("properties", {}))
    if extra:
        return False, f"hallucinated/unknown parameters: {sorted(extra)}"
    return True, None
