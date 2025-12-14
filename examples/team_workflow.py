"""
Team Workflow Example - TypeSafe Context Engineering

For small teams (2-10 developers) building collaborative AI workflows.
Shared context, parallel processing, and team conventions.

Key patterns:
- Shared type definitions across team
- Parallel analysis workflows
- ContextFS for shared memory
- Team-specific conventions
"""

from pydantic import BaseModel, Field
from typing import Literal, Optional
from enum import Enum
from typesafe_context import (
    TypeSafeAgent,
    TypeSafeClient,
    Workflow,
    Step,
    parallel,
    sequential,
    ContextFSMemory,
    ChainOfThought,
)


# --- 1. Shared Type Definitions ---
# Define types in a shared module for team consistency

class Priority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SecurityFinding(BaseModel):
    """Security issue found in code."""
    severity: Literal["critical", "high", "medium", "low", "info"]
    category: str = Field(description="OWASP category or custom")
    location: str = Field(description="File and line number")
    description: str
    remediation: str
    cwe_id: Optional[str] = None


class PerformanceIssue(BaseModel):
    """Performance problem identified."""
    severity: Priority
    category: Literal["memory", "cpu", "io", "network", "algorithm"]
    location: str
    description: str
    impact: str
    suggested_fix: str
    estimated_improvement: Optional[str] = None


class TestCoverage(BaseModel):
    """Test coverage analysis."""
    covered_paths: list[str]
    uncovered_paths: list[str]
    coverage_percentage: float = Field(ge=0, le=100)
    critical_gaps: list[str]
    suggestions: list[str]


class CodeQualityReport(BaseModel):
    """Aggregated code quality report."""
    overall_grade: Literal["A", "B", "C", "D", "F"]
    security_score: float = Field(ge=0, le=10)
    performance_score: float = Field(ge=0, le=10)
    maintainability_score: float = Field(ge=0, le=10)
    test_coverage_score: float = Field(ge=0, le=10)
    summary: str
    top_issues: list[str]
    action_items: list[str]


class PRReviewResult(BaseModel):
    """Complete PR review result."""
    approved: bool
    requires_changes: list[str]
    suggestions: list[str]
    security_concerns: list[SecurityFinding]
    performance_concerns: list[PerformanceIssue]
    overall_assessment: str


# --- 2. Team Agent Factory ---
# Consistent agent creation with team settings

class TeamAgentFactory:
    """Factory for creating consistent team agents."""

    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-20250514",
        team_conventions: Optional[str] = None,
    ):
        self.client = TypeSafeClient(provider=provider, model=model)
        self.team_conventions = team_conventions or self._default_conventions()
        self.memory = ContextFSMemory(project_id="team-workflows")

    def _default_conventions(self) -> str:
        return """
        Team Conventions:
        - Use snake_case for Python, camelCase for JavaScript
        - All public functions must have docstrings
        - Security issues are always priority critical or high
        - Performance issues need measured impact
        - All suggestions must be actionable
        """

    def security_agent(self) -> TypeSafeAgent:
        """Create security-focused agent."""
        return TypeSafeAgent(
            name="security-reviewer",
            client=self.client,
            system_prompt=f"""You are a security expert reviewing code.
            Focus on OWASP Top 10 and common vulnerabilities.
            {self.team_conventions}""",
        )

    def performance_agent(self) -> TypeSafeAgent:
        """Create performance-focused agent."""
        return TypeSafeAgent(
            name="performance-reviewer",
            client=self.client,
            system_prompt=f"""You are a performance engineer.
            Identify bottlenecks, memory leaks, and optimization opportunities.
            {self.team_conventions}""",
        )

    def testing_agent(self) -> TypeSafeAgent:
        """Create testing-focused agent."""
        return TypeSafeAgent(
            name="test-reviewer",
            client=self.client,
            system_prompt=f"""You are a QA engineer focused on test coverage.
            Identify untested paths and suggest test cases.
            {self.team_conventions}""",
        )

    def synthesis_agent(self) -> TypeSafeAgent:
        """Create synthesis agent for combining results."""
        return TypeSafeAgent(
            name="synthesis-agent",
            client=self.client,
            system_prompt=f"""You synthesize multiple review results into
            actionable summaries. Be concise and prioritize by impact.
            {self.team_conventions}""",
        )


# --- 3. Parallel Review Workflow ---
# Multiple specialists review code simultaneously

def parallel_code_review(code: str, pr_description: str) -> PRReviewResult:
    """
    Run parallel code review with multiple specialists.

    Like a protein complex where different domains
    fold independently then assemble.
    """
    factory = TeamAgentFactory()

    # Define parallel analysis steps
    workflow = Workflow("pr-review")

    # Phase 1: Parallel specialized analysis
    workflow.parallel([
        Step(
            "security",
            factory.security_agent(),
            f"Review for security issues:\n```\n{code}\n```",
            SecurityFinding,  # Will be wrapped in list
        ),
        Step(
            "performance",
            factory.performance_agent(),
            f"Review for performance issues:\n```\n{code}\n```",
            PerformanceIssue,
        ),
        Step(
            "testing",
            factory.testing_agent(),
            f"Analyze test coverage for:\n```\n{code}\n```\nPR: {pr_description}",
            TestCoverage,
        ),
    ])

    # Phase 2: Synthesize results
    workflow.sequential([
        Step(
            "synthesize",
            factory.synthesis_agent(),
            """Synthesize these review results into a PR decision:
            Security: {security}
            Performance: {performance}
            Testing: {testing}

            Create a complete PR review result.""",
            PRReviewResult,
        ),
    ])

    # Execute with shared memory
    result = workflow.with_memory(factory.memory).run()

    if result.succeeded:
        return result.final_result
    else:
        raise RuntimeError(f"Review failed: {result.steps[-1].error}")


# --- 4. Chain of Thought for Complex Decisions ---
# Progressive reasoning for architectural decisions

class ArchitectureContext(BaseModel):
    """Current architecture understanding."""
    components: list[str]
    data_flows: list[str]
    constraints: list[str]
    tech_stack: list[str]


class DesignOptions(BaseModel):
    """Possible design options."""
    options: list[dict]
    trade_offs: dict
    recommended: str
    reasoning: str


class ImplementationPlan(BaseModel):
    """Detailed implementation plan."""
    phases: list[dict]
    risks: list[str]
    mitigations: list[str]
    success_criteria: list[str]


def architecture_decision(requirement: str) -> list:
    """
    Chain of thought for architecture decisions.

    Progressive structure determination like protein folding:
    context -> options -> plan
    """
    factory = TeamAgentFactory()
    agent = factory.synthesis_agent()

    chain = ChainOfThought(agent, memory=factory.memory)

    results = chain.think(
        f"Analyze current architecture context for: {requirement}",
        ArchitectureContext
    ).think(
        "Based on the architecture context, what are the design options?",
        DesignOptions
    ).think(
        "Create an implementation plan for the recommended option",
        ImplementationPlan
    ).run()

    return results


# --- 5. Shared Memory Patterns ---
# Team context that persists across sessions

class TeamKnowledgeBase:
    """Shared team knowledge using ContextFS."""

    def __init__(self):
        self.memory = ContextFSMemory(project_id="team-knowledge")

    def record_decision(
        self,
        decision: str,
        context: str,
        alternatives: list[str],
        rationale: str,
    ) -> str:
        """Record an architectural decision."""
        content = f"""
        Decision: {decision}
        Context: {context}
        Alternatives Considered: {', '.join(alternatives)}
        Rationale: {rationale}
        """
        return self.memory.save(
            content=content,
            type="decision",
            tags=["architecture", "team-decision"],
            summary=decision[:100],
        )

    def record_convention(self, convention: str, examples: list[str]) -> str:
        """Record a team convention."""
        content = f"""
        Convention: {convention}
        Examples: {chr(10).join(f'- {e}' for e in examples)}
        """
        return self.memory.save(
            content=content,
            type="procedural",
            tags=["convention", "team-standard"],
            summary=convention[:100],
        )

    def get_relevant_context(self, task: str) -> list[str]:
        """Get relevant team context for a task."""
        return self.memory.get_context_for_task(task)


# --- 6. Team Workflow Example ---

def example_team_workflow():
    """Complete team workflow example."""

    # Initialize knowledge base
    kb = TeamKnowledgeBase()

    # Record some team knowledge
    kb.record_decision(
        decision="Use PostgreSQL for primary database",
        context="Need ACID compliance and complex queries",
        alternatives=["MongoDB", "MySQL", "SQLite"],
        rationale="Best balance of features and team expertise",
    )

    kb.record_convention(
        convention="All API endpoints must return consistent error format",
        examples=[
            '{"error": {"code": "NOT_FOUND", "message": "..."}}',
            '{"error": {"code": "VALIDATION", "message": "...", "details": [...]}}'
        ],
    )

    # Now run a review that uses this context
    code = """
    @app.route('/users/<id>')
    def get_user(id):
        user = db.query(f"SELECT * FROM users WHERE id = {id}")
        if not user:
            return {"error": "not found"}, 404
        return user
    """

    # The review will use team context automatically
    result = parallel_code_review(
        code=code,
        pr_description="Add user lookup endpoint",
    )

    print(f"Approved: {result.approved}")
    print(f"Security concerns: {len(result.security_concerns)}")
    print(f"Assessment: {result.overall_assessment}")


if __name__ == "__main__":
    print("=== Team Workflow Examples ===\n")
    example_team_workflow()
