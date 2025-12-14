"""
TypeSafe Context - Type-safe context engineering for AI-native workflows.

This library provides a principled framework for building reliable AI systems
using type theory concepts. Inspired by insights from protein folding and
AlphaFold, it treats prompts as type specifications and responses as terms
that must inhabit those types.

Core Concepts:
- Context as Type: Prompts specify constraints on valid responses
- Response as Term: Model outputs must satisfy type constraints
- Inference as Proof Search: Finding valid responses is constraint satisfaction
- Chaperone Systems: Validation and retry mechanisms enforce type safety

Example:
    from typesafe_context import TypeSafeAgent, TaskResult

    agent = TypeSafeAgent("assistant")
    result = agent.run(
        "Implement user authentication",
        response_type=TaskResult
    )
"""

from typesafe_context.core import (
    TypeSafeAgent,
    TypeSafeClient,
    inference,
)
from typesafe_context.types import (
    TaskResult,
    CodeReview,
    AnalysisResult,
    Decision,
)
from typesafe_context.analysis import (
    analyze_prompt,
    diagnose_failure,
    TypeSafetyScore,
    PromptAnalysis,
    FailureDiagnosis,
)
from typesafe_context.workflows import (
    Workflow,
    Pipeline,
    ParallelGroup,
    Step,
    StepResult,
    WorkflowResult,
    WorkflowStatus,
    ChainOfThought,
    parallel,
    sequential,
    map_reduce,
)
from typesafe_context.memory import (
    MemoryStore,
    MemoryItem,
    ContextFSMemory,
    LocalMemory,
)

__version__ = "0.1.0"
__all__ = [
    # Core
    "TypeSafeAgent",
    "TypeSafeClient",
    "inference",
    # Types
    "TaskResult",
    "CodeReview",
    "AnalysisResult",
    "Decision",
    # Analysis
    "analyze_prompt",
    "diagnose_failure",
    "TypeSafetyScore",
    "PromptAnalysis",
    "FailureDiagnosis",
    # Workflows
    "Workflow",
    "Pipeline",
    "ParallelGroup",
    "Step",
    "StepResult",
    "WorkflowResult",
    "WorkflowStatus",
    "ChainOfThought",
    "parallel",
    "sequential",
    "map_reduce",
    # Memory
    "MemoryStore",
    "MemoryItem",
    "ContextFSMemory",
    "LocalMemory",
]
