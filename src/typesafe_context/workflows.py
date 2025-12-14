"""
Workflow orchestration for type-safe multi-agent systems.

Provides composable patterns for orchestrating multiple agents,
analogous to protein assembly pathways where multiple chains
fold and assemble into functional complexes.
"""

from typing import TypeVar, Generic, Optional, Any, Callable, Union
from dataclasses import dataclass, field
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
import asyncio

from typesafe_context.core import TypeSafeAgent
from typesafe_context.memory.base import MemoryStore


T = TypeVar("T", bound=BaseModel)
U = TypeVar("U", bound=BaseModel)


class WorkflowStatus(str, Enum):
    """Status of a workflow execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class StepResult(Generic[T]):
    """Result of a single workflow step."""
    step_name: str
    status: WorkflowStatus
    result: Optional[T] = None
    error: Optional[str] = None
    duration_ms: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status == WorkflowStatus.COMPLETED and self.result is not None


@dataclass
class WorkflowResult:
    """Result of a complete workflow execution."""
    workflow_name: str
    status: WorkflowStatus
    steps: list[StepResult] = field(default_factory=list)
    final_result: Optional[Any] = None
    total_duration_ms: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status == WorkflowStatus.COMPLETED

    def get_step(self, name: str) -> Optional[StepResult]:
        """Get a specific step result by name."""
        for step in self.steps:
            if step.step_name == name:
                return step
        return None


class Step(Generic[T]):
    """
    A single step in a workflow.

    Steps are the atomic units of work, each producing
    a typed result (like a single protein domain).
    """

    def __init__(
        self,
        name: str,
        agent: TypeSafeAgent,
        task: str,
        response_type: type[T],
        context_builder: Optional[Callable[[dict], list[str]]] = None,
    ):
        """
        Initialize a workflow step.

        Args:
            name: Step identifier
            agent: TypeSafeAgent to execute
            task: Task prompt (can include {placeholders})
            response_type: Expected Pydantic response type
            context_builder: Optional function to build context from prior results
        """
        self.name = name
        self.agent = agent
        self.task = task
        self.response_type = response_type
        self.context_builder = context_builder

    def execute(
        self,
        prior_results: Optional[dict[str, Any]] = None,
        extra_context: Optional[list[str]] = None,
    ) -> StepResult[T]:
        """Execute this step."""
        import time
        start = time.time()

        try:
            # Build context from prior results if builder provided
            context = extra_context or []
            if self.context_builder and prior_results:
                context = self.context_builder(prior_results) + context

            # Format task with prior results
            task = self.task
            if prior_results:
                for key, value in prior_results.items():
                    if isinstance(value, BaseModel):
                        task = task.replace(f"{{{key}}}", value.model_dump_json())
                    else:
                        task = task.replace(f"{{{key}}}", str(value))

            # Execute
            result = self.agent.run(
                task=task,
                response_type=self.response_type,
                context=context if context else None,
            )

            duration = (time.time() - start) * 1000

            return StepResult(
                step_name=self.name,
                status=WorkflowStatus.COMPLETED,
                result=result,
                duration_ms=duration,
            )

        except Exception as e:
            duration = (time.time() - start) * 1000
            return StepResult(
                step_name=self.name,
                status=WorkflowStatus.FAILED,
                error=str(e),
                duration_ms=duration,
            )


class Pipeline:
    """
    Sequential pipeline of steps.

    Like a protein folding pathway where each domain
    must fold before the next can begin.
    """

    def __init__(self, name: str, steps: list[Step]):
        self.name = name
        self.steps = steps
        self._memory: Optional[MemoryStore] = None

    def with_memory(self, memory: MemoryStore) -> "Pipeline":
        """Attach a memory store for context injection."""
        self._memory = memory
        return self

    def run(self, initial_context: Optional[list[str]] = None) -> WorkflowResult:
        """
        Run the pipeline sequentially.

        Each step receives results from all prior steps.
        """
        import time
        start = time.time()

        results: dict[str, Any] = {}
        step_results: list[StepResult] = []

        # Get context from memory if available
        context = initial_context or []
        if self._memory:
            memory_context = self._memory.get_context_for_task(
                " ".join(s.task for s in self.steps)
            )
            context = memory_context + context

        for step in self.steps:
            step_result = step.execute(
                prior_results=results,
                extra_context=context,
            )
            step_results.append(step_result)

            if not step_result.succeeded:
                # Pipeline fails on first error
                return WorkflowResult(
                    workflow_name=self.name,
                    status=WorkflowStatus.FAILED,
                    steps=step_results,
                    total_duration_ms=(time.time() - start) * 1000,
                )

            # Add result for next steps
            results[step.name] = step_result.result

            # Save to memory if available
            if self._memory and step_result.result:
                self._memory.save_result(
                    step_result.result,
                    tags=[self.name, step.name],
                )

        total_duration = (time.time() - start) * 1000

        return WorkflowResult(
            workflow_name=self.name,
            status=WorkflowStatus.COMPLETED,
            steps=step_results,
            final_result=results.get(self.steps[-1].name) if self.steps else None,
            total_duration_ms=total_duration,
        )


class ParallelGroup:
    """
    Parallel execution of independent steps.

    Like co-translational folding where independent
    domains can fold simultaneously.
    """

    def __init__(self, name: str, steps: list[Step], max_workers: int = 4):
        self.name = name
        self.steps = steps
        self.max_workers = max_workers

    def run(
        self,
        shared_context: Optional[list[str]] = None,
        shared_results: Optional[dict[str, Any]] = None,
    ) -> dict[str, StepResult]:
        """
        Run all steps in parallel.

        Returns dict mapping step names to their results.
        """
        results: dict[str, StepResult] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    step.execute,
                    prior_results=shared_results,
                    extra_context=shared_context,
                ): step
                for step in self.steps
            }

            for future in as_completed(futures):
                step = futures[future]
                try:
                    result = future.result()
                    results[step.name] = result
                except Exception as e:
                    results[step.name] = StepResult(
                        step_name=step.name,
                        status=WorkflowStatus.FAILED,
                        error=str(e),
                    )

        return results


class Workflow:
    """
    Complex workflow combining sequential and parallel execution.

    Models the full protein assembly pathway: some steps
    must happen sequentially (folding before assembly),
    while others can happen in parallel (independent domains).

    Example:
        workflow = Workflow("code_review")

        # First, analyze code (parallel analysis)
        workflow.parallel([
            Step("security", agent, "Check security...", SecurityReport),
            Step("style", agent, "Check style...", StyleReport),
            Step("performance", agent, "Check performance...", PerfReport),
        ])

        # Then synthesize (sequential, uses parallel results)
        workflow.sequential([
            Step("synthesize", agent, "Combine reports: {security} {style} {performance}", FinalReport),
        ])

        result = workflow.run()
    """

    def __init__(self, name: str):
        self.name = name
        self._stages: list[Union[Pipeline, ParallelGroup]] = []
        self._memory: Optional[MemoryStore] = None

    def with_memory(self, memory: MemoryStore) -> "Workflow":
        """Attach memory store for context injection."""
        self._memory = memory
        return self

    def sequential(self, steps: list[Step]) -> "Workflow":
        """Add a sequential stage."""
        pipeline = Pipeline(f"{self.name}_seq_{len(self._stages)}", steps)
        if self._memory:
            pipeline.with_memory(self._memory)
        self._stages.append(pipeline)
        return self

    def parallel(self, steps: list[Step], max_workers: int = 4) -> "Workflow":
        """Add a parallel stage."""
        group = ParallelGroup(
            f"{self.name}_par_{len(self._stages)}",
            steps,
            max_workers,
        )
        self._stages.append(group)
        return self

    def run(self, initial_context: Optional[list[str]] = None) -> WorkflowResult:
        """
        Execute the complete workflow.

        Stages execute in order, but steps within parallel
        stages execute concurrently.
        """
        import time
        start = time.time()

        all_results: dict[str, Any] = {}
        all_step_results: list[StepResult] = []
        context = initial_context or []

        # Get memory context
        if self._memory:
            memory_context = self._memory.get_context_for_task(self.name)
            context = memory_context + context

        for stage in self._stages:
            if isinstance(stage, Pipeline):
                # Run pipeline, passing accumulated results
                # Temporarily inject our results
                for step in stage.steps:
                    step_result = step.execute(
                        prior_results=all_results,
                        extra_context=context,
                    )
                    all_step_results.append(step_result)

                    if not step_result.succeeded:
                        return WorkflowResult(
                            workflow_name=self.name,
                            status=WorkflowStatus.FAILED,
                            steps=all_step_results,
                            total_duration_ms=(time.time() - start) * 1000,
                        )

                    all_results[step.name] = step_result.result

            elif isinstance(stage, ParallelGroup):
                # Run parallel group
                parallel_results = stage.run(
                    shared_context=context,
                    shared_results=all_results,
                )

                for name, step_result in parallel_results.items():
                    all_step_results.append(step_result)
                    if step_result.succeeded:
                        all_results[name] = step_result.result

        # Check if any step failed
        failed = any(not sr.succeeded for sr in all_step_results)

        total_duration = (time.time() - start) * 1000

        # Save final result to memory
        if self._memory and all_step_results and not failed:
            last_result = all_step_results[-1].result
            if last_result and isinstance(last_result, BaseModel):
                self._memory.save_result(last_result, tags=[self.name, "final"])

        return WorkflowResult(
            workflow_name=self.name,
            status=WorkflowStatus.COMPLETED if not failed else WorkflowStatus.FAILED,
            steps=all_step_results,
            final_result=all_results.get(all_step_results[-1].step_name) if all_step_results else None,
            total_duration_ms=total_duration,
        )


# Convenience functions for common patterns

def sequential(*steps: Step) -> Pipeline:
    """Create a sequential pipeline from steps."""
    return Pipeline("sequential", list(steps))


def parallel(*steps: Step, max_workers: int = 4) -> ParallelGroup:
    """Create a parallel group from steps."""
    return ParallelGroup("parallel", list(steps), max_workers)


def map_reduce(
    agent: TypeSafeAgent,
    items: list[str],
    map_task: str,
    map_type: type[T],
    reduce_task: str,
    reduce_type: type[U],
    max_workers: int = 4,
) -> U:
    """
    Map-reduce pattern for processing multiple items.

    Like processing multiple protein sequences in parallel,
    then combining results.

    Args:
        agent: Agent to use for all steps
        items: Items to process
        map_task: Task template for map phase (use {item} placeholder)
        map_type: Response type for map phase
        reduce_task: Task template for reduce phase (use {results} placeholder)
        reduce_type: Response type for reduce phase
        max_workers: Parallel workers for map phase

    Returns:
        Final reduced result
    """
    # Map phase - parallel
    map_steps = [
        Step(f"map_{i}", agent, map_task.replace("{item}", item), map_type)
        for i, item in enumerate(items)
    ]

    map_group = ParallelGroup("map", map_steps, max_workers)
    map_results = map_group.run()

    # Collect successful results
    results_json = [
        r.result.model_dump_json()
        for r in map_results.values()
        if r.succeeded and r.result
    ]

    # Reduce phase - sequential
    reduce_step = Step(
        "reduce",
        agent,
        reduce_task.replace("{results}", "\n".join(results_json)),
        reduce_type,
    )

    reduce_result = reduce_step.execute()

    if not reduce_result.succeeded:
        raise RuntimeError(f"Reduce step failed: {reduce_result.error}")

    return reduce_result.result


class ChainOfThought:
    """
    Chain-of-thought workflow for complex reasoning.

    Like progressive protein structure determination:
    primary → secondary → tertiary → quaternary.

    Each step builds on previous reasoning.
    """

    def __init__(self, agent: TypeSafeAgent, memory: Optional[MemoryStore] = None):
        self.agent = agent
        self.memory = memory
        self._steps: list[tuple[str, type[BaseModel]]] = []

    def think(self, prompt: str, response_type: type[T]) -> "ChainOfThought":
        """Add a thinking step."""
        self._steps.append((prompt, response_type))
        return self

    def run(self, initial_context: Optional[list[str]] = None) -> list[BaseModel]:
        """Execute the chain of thought."""
        results: list[BaseModel] = []
        context = initial_context or []

        # Add memory context
        if self.memory:
            memory_context = self.memory.get_context_for_task(
                " ".join(p for p, _ in self._steps)
            )
            context = memory_context + context

        for prompt, response_type in self._steps:
            # Add prior reasoning to context
            if results:
                reasoning_context = [
                    f"Prior reasoning step {i+1}: {r.model_dump_json()}"
                    for i, r in enumerate(results)
                ]
                step_context = context + reasoning_context
            else:
                step_context = context

            result = self.agent.run(
                task=prompt,
                response_type=response_type,
                context=step_context if step_context else None,
            )
            results.append(result)

            # Save to memory
            if self.memory:
                self.memory.save_result(result, tags=["chain_of_thought"])

        return results
