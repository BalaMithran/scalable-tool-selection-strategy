from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

RiskTier = Literal["read", "write", "irreversible"]


class Candidate(BaseModel):
    tool_id: int
    vendor: str
    operation_id: str
    display_name: str
    capability: str
    risk_tier: RiskTier
    enriched_desc: str
    input_schema: dict[str, Any]
    score: float


class Step(BaseModel):
    id: str
    tool: str = Field(description="operation_id of the tool to call")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Literal values or refs like {{s1.output.invoice_id}}",
    )


class Plan(BaseModel):
    kind: Literal["plan"] = "plan"
    steps: list[Step]


class Clarification(BaseModel):
    kind: Literal["clarification"] = "clarification"
    question: str
    options: list[str] = Field(default_factory=list)


class StepResult(BaseModel):
    step_id: str
    tool: str
    resolved_args: dict[str, Any]
    status: Literal["ok", "failed", "awaiting_confirm", "rejected"]
    response: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class ChatRequest(BaseModel):
    message: str = ""  # optional when answering a pending confirmation
    thread_id: str = "default"
    confirm: Optional[bool] = None  # answer to a pending HITL confirmation


class ChatResponse(BaseModel):
    status: Literal["done", "needs_clarification", "needs_confirmation", "no_tool", "failed"]
    message: str
    plan: Optional[Plan] = None
    steps: list[StepResult] = Field(default_factory=list)
    pending_confirmation: Optional[dict[str, Any]] = None
