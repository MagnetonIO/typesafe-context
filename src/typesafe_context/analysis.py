"""
Type safety analysis and failure diagnosis.

This module provides the "novel" functionality that doesn't exist in
other libraries: analyzing prompts BEFORE running them to predict
success, and diagnosing failures AFTER they occur.

This is analogous to static type checking (before) and runtime error
diagnosis (after) in traditional programming languages.
"""

from typing import Type, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from pydantic import BaseModel


class TypeSafetyLevel(Enum):
    """Classification of type safety levels."""
    HIGH = "high"           # >90% expected success
    MEDIUM = "medium"       # 70-90% expected success
    LOW = "low"             # 50-70% expected success
    UNSAFE = "unsafe"       # <50% expected success


class FailureType(Enum):
    """Classification of failure types (type errors)."""
    UNDERDETERMINED = "underdetermined"     # Too few constraints (IDP analog)
    OVERDETERMINED = "overdetermined"       # Contradictory constraints
    NON_CONFLUENT = "non_confluent"         # Multiple valid interpretations (prion analog)
    INSUFFICIENT_EXAMPLES = "insufficient_examples"  # Shallow MSA analog
    FORMAT_VIOLATION = "format_violation"   # Response didn't match type
    CONSTRAINT_VIOLATION = "constraint_violation"  # Explicit constraint broken
    HALLUCINATION = "hallucination"         # Syntactically valid but semantically wrong


@dataclass
class TypeSafetyScore:
    """
    Quantified type safety score for a prompt.

    Higher scores indicate more reliable prompting.
    """
    score: float  # 0.0 to 1.0
    level: TypeSafetyLevel
    components: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_score(cls, score: float) -> "TypeSafetyScore":
        if score >= 0.9:
            level = TypeSafetyLevel.HIGH
        elif score >= 0.7:
            level = TypeSafetyLevel.MEDIUM
        elif score >= 0.5:
            level = TypeSafetyLevel.LOW
        else:
            level = TypeSafetyLevel.UNSAFE
        return cls(score=score, level=level)


@dataclass
class PromptIssue:
    """A specific issue identified in a prompt."""
    issue_type: str
    description: str
    severity: str  # "error", "warning", "info"
    suggestion: str


@dataclass
class PromptAnalysis:
    """
    Complete analysis of a prompt's type safety.

    This is the result of "static type checking" a prompt before
    running it - predicting whether it will work reliably.
    """
    prompt: str
    response_type: str
    type_safety_score: TypeSafetyScore
    issues: list[PromptIssue] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    estimated_success_rate: float = 0.0
    constraint_analysis: dict[str, Any] = field(default_factory=dict)

    def is_safe(self) -> bool:
        """Check if prompt is considered type-safe."""
        return self.type_safety_score.level in [
            TypeSafetyLevel.HIGH,
            TypeSafetyLevel.MEDIUM
        ]


@dataclass
class FailureDiagnosis:
    """
    Diagnosis of why a prompt failed.

    This is runtime type error diagnosis - explaining what went
    wrong and how to fix it.
    """
    failure_type: FailureType
    description: str
    root_cause: str
    suggestions: list[str]
    constraint_violations: list[str] = field(default_factory=list)


def analyze_prompt(
    prompt: str,
    response_type: Type[BaseModel],
    examples: Optional[list[tuple[str, BaseModel]]] = None,
    context: Optional[list[str]] = None,
) -> PromptAnalysis:
    """
    Analyze a prompt for type safety BEFORE running it.

    This performs "static analysis" on the prompt to predict whether
    it will reliably produce valid responses.

    Args:
        prompt: The prompt text
        response_type: Expected response type (Pydantic model)
        examples: Few-shot examples (type annotations)
        context: Additional context

    Returns:
        PromptAnalysis with score, issues, and suggestions
    """
    issues: list[PromptIssue] = []
    suggestions: list[str] = []
    scores: dict[str, float] = {}

    # Get response type schema for analysis
    schema = response_type.model_json_schema()
    required_fields = schema.get("required", [])
    properties = schema.get("properties", {})

    # 1. Check constraint specificity
    prompt_lower = prompt.lower()

    # Count constraint-indicating words
    constraint_words = [
        "must", "should", "exactly", "only", "always", "never",
        "required", "format", "return", "output", "json", "structure"
    ]
    constraint_count = sum(1 for w in constraint_words if w in prompt_lower)

    if constraint_count < 2:
        issues.append(PromptIssue(
            issue_type="underdetermined",
            description="Prompt lacks explicit constraints",
            severity="warning",
            suggestion="Add explicit requirements (e.g., 'Return as JSON with fields...')"
        ))
        scores["constraints"] = 0.5
    else:
        scores["constraints"] = min(1.0, constraint_count / 5)

    # 2. Check for format specification
    format_words = ["json", "format", "structure", "schema", "fields"]
    has_format = any(w in prompt_lower for w in format_words)

    if not has_format:
        issues.append(PromptIssue(
            issue_type="missing_format",
            description="No explicit output format specified",
            severity="warning",
            suggestion=f"Specify the expected format: {list(properties.keys())}"
        ))
        scores["format"] = 0.4
    else:
        scores["format"] = 0.9

    # 3. Check examples (MSA depth)
    num_examples = len(examples) if examples else 0

    if num_examples == 0:
        issues.append(PromptIssue(
            issue_type="no_examples",
            description="No examples provided (MSA depth = 0)",
            severity="info",
            suggestion="Add 2-3 examples to improve reliability"
        ))
        scores["examples"] = 0.5
    elif num_examples < 3:
        scores["examples"] = 0.7
    else:
        scores["examples"] = 0.95

    # 4. Check for potential contradictions
    contradiction_pairs = [
        ("always", "never"),
        ("must", "optional"),
        ("exactly", "approximately"),
        ("only", "also"),
    ]

    for w1, w2 in contradiction_pairs:
        if w1 in prompt_lower and w2 in prompt_lower:
            issues.append(PromptIssue(
                issue_type="potential_contradiction",
                description=f"Potential contradiction: '{w1}' and '{w2}' both present",
                severity="warning",
                suggestion="Review constraints for consistency"
            ))
            scores["consistency"] = 0.6
            break
    else:
        scores["consistency"] = 0.9

    # 5. Check prompt length (too short = underdetermined)
    word_count = len(prompt.split())
    if word_count < 10:
        issues.append(PromptIssue(
            issue_type="too_short",
            description=f"Prompt is very short ({word_count} words)",
            severity="warning",
            suggestion="Add more context and constraints"
        ))
        scores["length"] = 0.4
    elif word_count < 30:
        scores["length"] = 0.7
    else:
        scores["length"] = 0.9

    # 6. Check context availability
    if context and len(context) > 0:
        scores["context"] = 0.9
    else:
        scores["context"] = 0.7

    # Calculate overall score
    overall_score = sum(scores.values()) / len(scores)
    type_safety_score = TypeSafetyScore.from_score(overall_score)
    type_safety_score.components = scores

    # Generate suggestions based on issues
    for issue in issues:
        suggestions.append(issue.suggestion)

    # Additional suggestions
    if overall_score < 0.7:
        suggestions.append("Consider adding more explicit constraints")
        suggestions.append("Add examples demonstrating expected output format")

    return PromptAnalysis(
        prompt=prompt[:100] + "..." if len(prompt) > 100 else prompt,
        response_type=response_type.__name__,
        type_safety_score=type_safety_score,
        issues=issues,
        suggestions=suggestions,
        estimated_success_rate=overall_score,
        constraint_analysis=scores
    )


def diagnose_failure(
    prompt: str,
    response: Optional[str],
    response_type: Type[BaseModel],
    error: Optional[Exception] = None,
) -> FailureDiagnosis:
    """
    Diagnose why a prompt failed to produce a valid response.

    This is runtime type error diagnosis - figuring out what went
    wrong after an inference attempt failed.

    Args:
        prompt: The original prompt
        response: The (invalid) response received, if any
        response_type: The expected response type
        error: The exception raised, if any

    Returns:
        FailureDiagnosis explaining the failure and how to fix it
    """
    schema = response_type.model_json_schema()
    required_fields = schema.get("required", [])

    # No response at all
    if response is None:
        return FailureDiagnosis(
            failure_type=FailureType.UNDERDETERMINED,
            description="No response generated",
            root_cause="Model failed to produce any output",
            suggestions=[
                "Simplify the prompt",
                "Check model availability",
                "Increase timeout"
            ]
        )

    response_lower = response.lower() if response else ""

    # Check for JSON parsing failure
    if error and "json" in str(error).lower():
        return FailureDiagnosis(
            failure_type=FailureType.FORMAT_VIOLATION,
            description="Response was not valid JSON",
            root_cause="Model produced text that couldn't be parsed as JSON",
            suggestions=[
                "Add explicit JSON format instructions",
                "Use structured output mode if available",
                "Add example showing exact JSON format"
            ],
            constraint_violations=["JSON format"]
        )

    # Check for validation error (Pydantic)
    if error and "validation" in str(error).lower():
        error_str = str(error)

        # Try to identify which fields failed
        violations = []
        for field in required_fields:
            if field in error_str:
                violations.append(f"Field '{field}' validation failed")

        return FailureDiagnosis(
            failure_type=FailureType.CONSTRAINT_VIOLATION,
            description="Response failed type validation",
            root_cause="Output didn't match Pydantic schema constraints",
            suggestions=[
                f"Ensure response includes all required fields: {required_fields}",
                "Add field descriptions to help model understand constraints",
                "Provide examples with valid field values"
            ],
            constraint_violations=violations
        )

    # Check for refusal/confusion
    refusal_words = ["i cannot", "i can't", "i'm unable", "as an ai"]
    if any(w in response_lower for w in refusal_words):
        return FailureDiagnosis(
            failure_type=FailureType.NON_CONFLUENT,
            description="Model refused or expressed confusion",
            root_cause="Prompt may be ambiguous or asking for something inappropriate",
            suggestions=[
                "Clarify the task intent",
                "Remove potentially problematic content",
                "Add context explaining why this is legitimate"
            ]
        )

    # Check for preamble (didn't follow format)
    if response and not response.strip().startswith("{"):
        return FailureDiagnosis(
            failure_type=FailureType.FORMAT_VIOLATION,
            description="Response included preamble text before structured output",
            root_cause="Model added explanatory text instead of pure structured output",
            suggestions=[
                "Add instruction: 'Return ONLY valid JSON, no other text'",
                "Use structured output mode",
                "Add example showing format without preamble"
            ],
            constraint_violations=["Pure JSON output"]
        )

    # Generic fallback
    return FailureDiagnosis(
        failure_type=FailureType.UNDERDETERMINED,
        description="Response didn't meet type requirements",
        root_cause="Prompt constraints were insufficient to guide model",
        suggestions=[
            "Add more explicit constraints",
            "Provide more examples",
            "Specify exact output format",
            "Break into smaller, more focused tasks"
        ]
    )


def suggest_improvements(
    analysis: PromptAnalysis,
    target_safety: TypeSafetyLevel = TypeSafetyLevel.HIGH
) -> list[str]:
    """
    Generate specific improvement suggestions to reach target safety level.

    Args:
        analysis: Current prompt analysis
        target_safety: Desired safety level

    Returns:
        List of specific improvements to make
    """
    improvements = []
    scores = analysis.type_safety_score.components

    # Calculate how much improvement needed
    current = analysis.type_safety_score.score
    target = {
        TypeSafetyLevel.HIGH: 0.9,
        TypeSafetyLevel.MEDIUM: 0.7,
        TypeSafetyLevel.LOW: 0.5,
        TypeSafetyLevel.UNSAFE: 0.0
    }[target_safety]

    if current >= target:
        return ["Prompt already meets target safety level"]

    # Prioritize improvements by potential impact
    improvement_map = {
        "examples": (
            "Add 3+ examples demonstrating expected input/output pairs",
            0.95 - scores.get("examples", 0.5)
        ),
        "format": (
            "Explicitly specify output format with field names and types",
            0.9 - scores.get("format", 0.4)
        ),
        "constraints": (
            "Add explicit constraints using 'must', 'exactly', 'required'",
            0.9 - scores.get("constraints", 0.5)
        ),
        "length": (
            "Expand prompt with more context and specific requirements",
            0.9 - scores.get("length", 0.5)
        ),
        "context": (
            "Inject relevant context from previous interactions",
            0.9 - scores.get("context", 0.7)
        ),
    }

    # Sort by potential impact
    sorted_improvements = sorted(
        improvement_map.items(),
        key=lambda x: x[1][1],
        reverse=True
    )

    # Return top improvements that would help
    for key, (suggestion, impact) in sorted_improvements:
        if impact > 0.1:  # Only suggest if meaningful improvement
            improvements.append(suggestion)

    return improvements[:5]  # Top 5 suggestions
