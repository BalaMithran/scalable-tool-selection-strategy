"""Executor: walks the DAG, resolves runtime bindings from a scratchpad, validates
args (Pydantic), gates irreversible steps behind HITL, invokes the tool (HTTP or
virtual), checks the response is a well-formed JSON object, and supports bounded
replan. Irreversible steps pause execution and return a pending-confirmation; the
caller resumes with the same scratchpad."""

import re
import uuid

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.models import Plan, StepResult
from app.tools_virtual import VIRTUAL_TOOLS, dispatch_virtual
from app.validation import validate_args

_FULL_BINDING = re.compile(r"^\{\{([\w.]+)\}\}$")
_BINDING = re.compile(r"\{\{([\w.]+)\}\}")


class NeedsConfirmation(Exception):
    def __init__(self, step: StepResult):
        self.step = step


class StepFailed(Exception):
    def __init__(self, msg: str):
        self.msg = msg


def _resolve(value, scratchpad: dict):
    """Replace {{step.output.field}} refs from the scratchpad."""
    if not isinstance(value, str):
        return value
    m = _FULL_BINDING.match(value)
    if m:  # whole value is a ref -> return raw (preserves type)
        return _lookup(m.group(1), scratchpad)
    return _BINDING.sub(lambda mm: str(_lookup(mm.group(1), scratchpad)), value)


def _lookup(path: str, scratchpad: dict):
    # path like "s1.output.invoice_id" -> scratchpad["s1"]["output"]["invoice_id"]
    step_id, _, rest = path.partition(".")
    out = scratchpad.get(step_id, {})
    for part in filter(None, rest.split(".")):
        if isinstance(out, dict):
            out = out.get(part)
    return out


def _invoke_http(method, base_url, path_template, args, irreversible) -> dict:
    base_url = base_url or settings.mock_base_url
    path_params = set(re.findall(r"\{(\w+)\}", path_template))
    url_path = path_template
    body = {}
    query = {}
    for k, v in args.items():
        if k in path_params:
            url_path = url_path.replace(f"{{{k}}}", str(v))
        elif method == "GET":
            query[k] = v
        else:
            body[k] = v
    headers = {"Authorization": "Bearer demo"}
    if irreversible:
        headers["Idempotency-Key"] = str(uuid.uuid4())

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.3, max=3), reraise=True)
    def _do():
        r = httpx.request(method, base_url + url_path, params=query or None,
                          json=body or None, headers=headers, timeout=15)
        r.raise_for_status()
        return r.json()

    return _do()


def execute(
    plan: Plan,
    tools: dict[str, dict],          # operation_id -> tool record (with http info)
    thread_id: str,
    scratchpad: dict,
    start_index: int = 0,
    confirmed: bool = False,
) -> tuple[list[StepResult], int]:
    """Execute steps[start_index:]. Returns (results, next_index).
    Raises NeedsConfirmation when an irreversible step needs human sign-off."""
    results: list[StepResult] = []
    for i in range(start_index, len(plan.steps)):
        step = plan.steps[i]
        tool = tools.get(step.tool)
        if tool is None:
            raise StepFailed(f"plan referenced unknown tool '{step.tool}'")

        resolved = {k: _resolve(v, scratchpad) for k, v in step.arguments.items()}

        # unresolved binding -> bounded replan signal
        for k, v in resolved.items():
            if isinstance(v, str) and _BINDING.search(v):
                raise StepFailed(f"could not resolve binding in {step.id}.{k}: {v}")

        ok, err = validate_args(tool["input_schema"], resolved)
        if not ok:
            raise StepFailed(f"arg validation failed for {step.id}: {err}")

        irreversible = tool["risk_tier"] == "irreversible"
        if irreversible and not (confirmed and i == start_index):
            raise NeedsConfirmation(StepResult(
                step_id=step.id, tool=step.tool, resolved_args=resolved,
                status="awaiting_confirm",
            ))

        try:
            if step.tool in VIRTUAL_TOOLS:
                resp = dispatch_virtual(step.tool, resolved, thread_id)
            else:
                resp = _invoke_http(tool["http_method"], tool["base_url"],
                                    tool["path_template"], resolved, irreversible)
        except Exception as e:  # noqa: BLE001
            raise StepFailed(f"execution of {step.id} ({step.tool}) failed: {e}")

        if not isinstance(resp, dict):  # keep outputs object-shaped for bindings
            resp = {"result": resp}
        scratchpad[step.id] = {"output": resp}
        results.append(StepResult(step_id=step.id, tool=step.tool,
                                  resolved_args=resolved, status="ok", response=resp))
        confirmed = False  # confirmation only applies to the one resumed step
    return results, len(plan.steps)
