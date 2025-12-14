"""
Standard type definitions for type-safe context engineering.

These Pydantic models serve as the "types" in our type-theoretic framework.
Each model defines constraints that responses must satisfy.
"""

from typing import Literal, Any
from pydantic import BaseModel, Field
from datetime import datetime


class TaskResult(BaseModel):
    """
    Standard result type for task completion.

    This is the most common "response type" - a structured output
    that captures the result of an agent task along with metadata.
    """
    task_id: str = Field(
        description="Unique identifier for this task"
    )
    status: Literal["success", "failed", "needs_review", "in_progress"] = Field(
        description="Current status of the task"
    )
    output: str = Field(
        description="The main output/result of the task"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score (0-1) in the result"
    )
    reasoning: str = Field(
        description="Step-by-step reasoning that led to this result"
    )
    next_actions: list[str] = Field(
        default_factory=list,
        description="Suggested follow-up actions"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "task_id": "auth-001",
                "status": "success",
                "output": "Implemented JWT-based authentication with refresh tokens",
                "confidence": 0.92,
                "reasoning": "1. Analyzed requirements\n2. Chose JWT for stateless auth\n3. Implemented token refresh for security",
                "next_actions": ["Add rate limiting", "Write integration tests"],
                "metadata": {"files_modified": 3}
            }
        }


class CodeReview(BaseModel):
    """
    Type for code review results.

    Refinement type that ensures structured feedback on code.
    """
    file_path: str = Field(
        description="Path to the file being reviewed"
    )
    issues: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of issues found, each with 'line', 'severity', 'description'"
    )
    suggested_fixes: list[str] = Field(
        default_factory=list,
        description="Suggested fixes for the issues"
    )
    approve: bool = Field(
        description="Whether to approve this code"
    )
    summary: str = Field(
        description="Brief summary of the review"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "file_path": "src/auth.py",
                "issues": [
                    {"line": 42, "severity": "warning", "description": "Missing input validation"}
                ],
                "suggested_fixes": ["Add Pydantic validation to user input"],
                "approve": False,
                "summary": "Code is functional but needs input validation before approval"
            }
        }


class AnalysisResult(BaseModel):
    """
    Type for analytical/research tasks.
    """
    question: str = Field(
        description="The question or topic being analyzed"
    )
    findings: list[str] = Field(
        description="Key findings from the analysis"
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Supporting evidence for findings"
    )
    conclusion: str = Field(
        description="Overall conclusion"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the analysis"
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Known limitations of this analysis"
    )


class Decision(BaseModel):
    """
    Type for decision-making tasks.

    Captures a decision along with alternatives considered.
    """
    decision: str = Field(
        description="The decision made"
    )
    alternatives: list[str] = Field(
        description="Alternatives that were considered"
    )
    rationale: str = Field(
        description="Reasoning for this decision over alternatives"
    )
    risks: list[str] = Field(
        default_factory=list,
        description="Risks associated with this decision"
    )
    reversibility: Literal["easily_reversible", "reversible_with_effort", "irreversible"] = Field(
        description="How reversible is this decision"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in this being the right decision"
    )


class Classification(BaseModel):
    """
    Type for classification tasks.
    """
    input_text: str = Field(
        description="The text that was classified"
    )
    label: str = Field(
        description="The assigned classification label"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the classification"
    )
    reasoning: str = Field(
        description="Why this label was chosen"
    )
    alternative_labels: list[dict[str, float]] = Field(
        default_factory=list,
        description="Other possible labels with their probabilities"
    )


class Extraction(BaseModel):
    """
    Type for information extraction tasks.
    """
    source_text: str = Field(
        description="The source text extracted from"
    )
    entities: list[dict[str, Any]] = Field(
        description="Extracted entities with type and value"
    )
    relationships: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Relationships between entities"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Overall extraction confidence"
    )


class PlanStep(BaseModel):
    """
    A single step in a plan.
    """
    step_number: int
    description: str
    dependencies: list[int] = Field(
        default_factory=list,
        description="Step numbers this step depends on"
    )
    estimated_complexity: Literal["low", "medium", "high"]
    outputs: list[str] = Field(
        default_factory=list,
        description="Expected outputs from this step"
    )


class Plan(BaseModel):
    """
    Type for planning tasks.
    """
    goal: str = Field(
        description="The goal this plan achieves"
    )
    steps: list[PlanStep] = Field(
        description="Ordered list of steps"
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions this plan relies on"
    )
    risks: list[str] = Field(
        default_factory=list,
        description="Potential risks to the plan"
    )
    success_criteria: list[str] = Field(
        description="How to know the plan succeeded"
    )


class ConversationTurn(BaseModel):
    """
    Type for conversational responses.
    """
    response: str = Field(
        description="The response text"
    )
    intent_understood: str = Field(
        description="The understood user intent"
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Clarifying questions if needed"
    )
    action_items: list[str] = Field(
        default_factory=list,
        description="Any action items from this turn"
    )
    sentiment: Literal["positive", "neutral", "negative", "mixed"] = Field(
        description="Detected sentiment"
    )
