"""Public wire types for inference. Domain values follow the loaded model schema."""

from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evaluate(Strict):
    model: str = Field(min_length=1, max_length=160)
    goal: str = Field(min_length=1, max_length=128)
    case_id: str | None = None
    as_of: str | None = None
    known_at: str | None = None
    mode: Literal["inspect", "simulate", "live"] = "inspect"
    facts: dict[str, Any] = Field(default_factory=dict)
    why_not: dict[str, Any] | None = None


class Retrieve(Strict):
    model: str
    query: str = Field(min_length=1, max_length=12000)
    limit: int = Field(default=8, ge=1, le=100)
    as_of: str | None = None
    concept_type: str | None = None
    tags: list[str] | None = None


class ToolFunction(Strict):
    name: str
    parameters: dict
    description: str | None = None
    strict: bool | None = None


class ToolDefinition(Strict):
    type: Literal["function"]
    function: ToolFunction


class ChatRequest(Strict):
    model: str
    messages: list[dict[str, Any]] = Field(min_length=1, max_length=100)
    tools: list[ToolDefinition] = Field(default_factory=list, max_length=32)
    tool_choice: Literal["auto", "none"] = "auto"
    n: Literal[1] = 1
    stream: bool = False
    response_format: dict[str, Any] | None = None
    thinking: Literal["auto", "fast", "deep", "off"] | None = None


class Expression(Strict):
    op: str
    path: str | None = None
    type: str | None = None
    value: Any = None
    args: list["Expression"] | None = None
    name: str | None = None
    returns: str | None = None
    currency: str | None = None
    unit: str | None = None
    values: list[Any] | None = None


class Rule(BaseModel):
    rule_id: str
    goal: str
    when: Expression
    then: dict[str, Any]
    evidence_ids: list[str] = Field(min_length=1)
    required_rule_family: list[str] = Field(default_factory=list)
    priority: int = 100
    valid_from: str | None = None
    valid_to: str | None = None


class ModelDefinition(BaseModel):
    format: str = "lkm/1.0"
    fields: dict[str, dict[str, Any]]
    goals: dict[str, dict[str, Any]]
    rules: list[Rule]
    blocks: list[dict[str, Any]]
    tools: dict[str, dict[str, Any]] = Field(default_factory=dict)
    examples: list[dict[str, Any]] = Field(default_factory=list)
    domain: Literal[
        "general", "medical", "banking", "ecommerce", "insurance", "telecom"
    ] = Field(
        default="general",
        description="Enterprise domain profile: terminology aliases, PII redaction, "
        "escalation triggers, answer threshold and disclaimer.",
    )
