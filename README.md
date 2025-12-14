# TypeSafe Context

**Type-safe context engineering for AI-native workflows**

A principled framework for building reliable AI systems using type theory concepts. Inspired by insights from protein folding and AlphaFold, this library treats prompts as type specifications and responses as terms that must inhabit those types.

## Core Insight

Just as Anfinsen's dogma tells us that a protein's sequence uniquely determines its structure, well-designed prompts with proper type constraints should uniquely determine valid responses. AlphaFold succeeds not because it learned protein physics, but because it learned efficient proof search over the space of structures that satisfy sequence constraints.

This library applies the same principle to AI: **type safety through constraint satisfaction**.

## Installation

```bash
pip install typesafe-context
```

Or with all dependencies:

```bash
pip install typesafe-context[all]
```

## Quick Start

```python
from pydantic import BaseModel, Field
from typesafe_context import TypeSafeAgent, TypeSafeClient

# Define your response type
class CodeReview(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    summary: str

# Create a type-safe agent
client = TypeSafeClient(provider="anthropic", model="claude-sonnet-4-20250514")
agent = TypeSafeAgent(name="reviewer", client=client)

# Get typed responses
result = agent.run(
    task="Review this function for issues:\ndef add(a, b): return a + b",
    response_type=CodeReview
)

# result is guaranteed to be a CodeReview instance
print(f"Approved: {result.approved}")
print(f"Issues: {result.issues}")
```

## Key Features

### Type-Safe Inference

Every response is validated against your Pydantic model:

```python
from typesafe_context import TypeSafeAgent, TaskResult

agent = TypeSafeAgent(name="assistant", client=client)

# Response is guaranteed to match TaskResult schema
result: TaskResult = agent.run(
    "Implement user authentication",
    response_type=TaskResult
)
```

### Prompt Analysis

Check prompt quality before sending to the model:

```python
from typesafe_context import analyze_prompt, CodeReview

analysis = analyze_prompt(
    prompt="Review the code",
    response_type=CodeReview
)

print(f"Type safety score: {analysis.score.value}/10")
print(f"Issues: {analysis.issues}")
# Issues: ["No code provided for review", "Missing focus areas"]
```

### Failure Diagnosis

When inference fails, get actionable diagnostics:

```python
from typesafe_context import diagnose_failure

diagnosis = diagnose_failure(
    prompt="...",
    response="...",
    response_type=CodeReview,
    error=exception
)

print(f"Failure type: {diagnosis.failure_type}")
# FailureType.UNDERDETERMINED - prompt didn't constrain response enough
print(f"Suggestions: {diagnosis.suggestions}")
```

### Workflow Orchestration

Build complex multi-agent workflows:

```python
from typesafe_context import Workflow, Step

workflow = Workflow("code-review")

# Parallel analysis phase
workflow.parallel([
    Step("security", security_agent, "Check for vulnerabilities...", SecurityReport),
    Step("performance", perf_agent, "Analyze performance...", PerfReport),
])

# Sequential synthesis phase
workflow.sequential([
    Step("synthesize", synth_agent, "Combine: {security} {performance}", FinalReport),
])

result = workflow.run()
```

### Memory Integration

Persistent context with ContextFS:

```python
from typesafe_context import ContextFSMemory, TypeSafeAgent

# Create memory-enabled agent
memory = ContextFSMemory(project_id="my-project")
agent = TypeSafeAgent(name="assistant", client=client)

# Get relevant context for task
context = memory.get_context_for_task("Implement auth feature")

# Use context in inference
result = agent.run(
    task="Implement OAuth login",
    response_type=TaskResult,
    context=context  # Prior decisions injected automatically
)

# Save result for future context
memory.save_result(result, tags=["auth", "oauth"])
```

## Architecture

```
typesafe_context/
├── core.py          # TypeSafeAgent, TypeSafeClient, @inference decorator
├── types.py         # Standard Pydantic types (TaskResult, CodeReview, etc.)
├── analysis.py      # Prompt analysis and failure diagnosis
├── workflows.py     # Multi-agent orchestration
└── memory/
    ├── base.py      # Abstract MemoryStore interface
    ├── contextfs.py # ContextFS MCP integration
    └── local.py     # Local file-based memory
```

## Scaling Patterns

This library supports workflows at three scales:

### Solo Developer
- Simple typed agents for common tasks
- Local memory for session persistence
- Direct integration with personal workflow

```python
# See examples/solo_developer.py
from typesafe_context import TypeSafeAgent, LocalMemory
```

### Team Workflow
- Shared type definitions across team
- Parallel analysis workflows
- ContextFS for shared memory

```python
# See examples/team_workflow.py
from typesafe_context import Workflow, Step, parallel
```

### Enterprise Platform
- Type registries for governance
- Audit trails and compliance
- Multi-tenant memory isolation

```python
# See examples/enterprise_platform.py
# TypeRegistry, AuditLog, TenantMemory patterns
```

## Theory

This library is based on the paper "Type-Safe Context Engineering" which establishes:

1. **Context as Type**: Prompts specify constraints that valid responses must satisfy
2. **Response as Term**: Model outputs are terms that inhabit (or fail to inhabit) the specified type
3. **Inference as Proof Search**: Finding valid responses is constraint satisfaction
4. **Chaperone Systems**: Validation and retry mechanisms enforce type safety

The key insight is that LLM inference is analogous to type inference in programming languages. Just as a type checker ensures code satisfies type constraints, this framework ensures AI responses satisfy prompt constraints.

See `paper/` for the full theoretical treatment.

## API Reference

### TypeSafeAgent

```python
TypeSafeAgent(
    name: str,
    client: TypeSafeClient,
    system_prompt: Optional[str] = None,
    max_retries: int = 3,
)
```

### TypeSafeClient

```python
TypeSafeClient(
    provider: Literal["anthropic", "openai"],
    model: str,
    api_key: Optional[str] = None,  # Falls back to env vars
)
```

### Workflow

```python
workflow = Workflow("name")
workflow.parallel([...])  # Run steps concurrently
workflow.sequential([...])  # Run steps in order
workflow.with_memory(memory)  # Attach context memory
result = workflow.run()
```

### Memory

```python
# ContextFS (recommended for production)
memory = ContextFSMemory(project_id="my-project")

# Local (for development/testing)
memory = LocalMemory(persist_path=".memory.json")

# Common operations
memory.save(content, type="decision", tags=["..."])
memory.search(query, limit=5)
memory.get_context_for_task(task_description)
```

## License

MIT

## Authors

Matthew Long and The YonedaAI Collaboration
