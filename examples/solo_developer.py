"""
Solo Developer Example - TypeSafe Context Engineering

For individual developers building AI-powered tools.
Minimal setup, maximum productivity.

Key patterns:
- Simple typed agents for common tasks
- Local memory for session persistence
- Direct integration with your workflow
"""

from pydantic import BaseModel, Field
from typing import Literal, Optional
from typesafe_context import (
    TypeSafeAgent,
    TypeSafeClient,
    TaskResult,
    CodeReview,
    LocalMemory,
    analyze_prompt,
)


# --- 1. Define Your Task Types ---
# Start by defining the structure of outputs you need

class GitCommitMessage(BaseModel):
    """Structured commit message."""
    type: Literal["feat", "fix", "docs", "refactor", "test", "chore"]
    scope: Optional[str] = None
    description: str = Field(max_length=72)
    body: Optional[str] = None
    breaking: bool = False


class CodeExplanation(BaseModel):
    """Explanation of code."""
    summary: str = Field(description="One-line summary")
    purpose: str = Field(description="What the code does")
    key_concepts: list[str] = Field(description="Important concepts used")
    potential_issues: list[str] = Field(default_factory=list)


class RefactorSuggestion(BaseModel):
    """Suggestion for refactoring."""
    current_issue: str
    suggested_change: str
    code_before: str
    code_after: str
    benefit: str
    risk: Literal["low", "medium", "high"]


# --- 2. Create Your Agent ---
# One agent can handle multiple task types

def create_dev_assistant():
    """Create a development assistant agent."""
    client = TypeSafeClient(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        # Falls back to ANTHROPIC_API_KEY env var
    )

    agent = TypeSafeAgent(
        name="dev-assistant",
        client=client,
        system_prompt="""You are a helpful development assistant.
        You help with code review, documentation, and development tasks.
        Be concise and practical.""",
    )

    return agent


# --- 3. Use Typed Inference ---
# Every response matches your Pydantic model

def example_commit_message():
    """Generate a structured commit message."""
    agent = create_dev_assistant()

    diff = """
    - def get_user(id):
    + def get_user(id: int) -> User:
    +     '''Fetch user by ID.'''
          return db.query(User).get(id)
    """

    result = agent.run(
        task=f"Generate a commit message for this change:\n{diff}",
        response_type=GitCommitMessage,
    )

    print(f"Commit: {result.type}({result.scope}): {result.description}")
    # Output: Commit: feat(types): Add type hints to get_user function


def example_explain_code():
    """Get a structured explanation of code."""
    agent = create_dev_assistant()

    code = """
    def memoize(fn):
        cache = {}
        def wrapper(*args):
            if args not in cache:
                cache[args] = fn(*args)
            return cache[args]
        return wrapper
    """

    result = agent.run(
        task=f"Explain this code:\n{code}",
        response_type=CodeExplanation,
    )

    print(f"Summary: {result.summary}")
    print(f"Key concepts: {', '.join(result.key_concepts)}")


# --- 4. Use Memory for Context ---
# Remember decisions across sessions

def example_with_memory():
    """Use memory to maintain context."""
    # Create persistent memory
    memory = LocalMemory(persist_path=".dev_memory.json")

    # Save a decision
    memory.save(
        content="Use pytest for testing, not unittest",
        type="decision",
        tags=["testing", "tooling"],
        summary="Testing framework choice",
    )

    memory.save(
        content="All API responses should use snake_case keys",
        type="decision",
        tags=["api", "style"],
        summary="API style guide",
    )

    # Later, get relevant context
    context = memory.get_context_for_task("Write tests for the API")
    # Returns: ["[decision] Testing framework choice: Use pytest...",
    #          "[decision] API style guide: All API responses..."]

    agent = create_dev_assistant()
    result = agent.run(
        task="Write a test for the user registration endpoint",
        response_type=TaskResult,
        context=context,  # Inject prior decisions
    )


# --- 5. Pre-check Your Prompts ---
# Analyze prompt quality before sending

def example_analyze_prompt():
    """Check prompt type-safety before inference."""
    prompt = "Tell me about the code"

    analysis = analyze_prompt(
        prompt=prompt,
        response_type=CodeReview,
    )

    print(f"Type safety score: {analysis.score.value}/10")
    print(f"Issues: {analysis.issues}")
    # Output: Issues: ["No code provided for review",
    #                  "Missing context about what to focus on"]


# --- 6. Quick Patterns ---
# Common solo dev patterns

def quick_review(code: str) -> CodeReview:
    """Quick code review."""
    agent = create_dev_assistant()
    return agent.run(
        task=f"Review this code:\n```\n{code}\n```",
        response_type=CodeReview,
    )


def quick_refactor(code: str) -> list[RefactorSuggestion]:
    """Get refactoring suggestions."""
    agent = create_dev_assistant()

    class RefactorList(BaseModel):
        suggestions: list[RefactorSuggestion]

    result = agent.run(
        task=f"Suggest refactorings for:\n```\n{code}\n```",
        response_type=RefactorList,
    )
    return result.suggestions


if __name__ == "__main__":
    print("=== Solo Developer Examples ===\n")

    print("1. Commit message generation:")
    example_commit_message()

    print("\n2. Code explanation:")
    example_explain_code()

    print("\n3. Prompt analysis:")
    example_analyze_prompt()
