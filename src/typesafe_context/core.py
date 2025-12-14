"""
Core type-safe inference functionality.

This module provides the fundamental building blocks for type-safe
context engineering: clients, agents, and the inference decorator.
"""

from typing import TypeVar, Type, Any, Callable, Optional
from functools import wraps
import uuid
from pydantic import BaseModel
import instructor

T = TypeVar("T", bound=BaseModel)


class TypeSafeClient:
    """
    A type-safe wrapper around LLM clients.

    Uses Instructor to enforce Pydantic models as response types.
    This is the "type checker" - it validates that model outputs
    conform to the specified type.
    """

    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-20250514",
        **kwargs: Any
    ):
        """
        Initialize a type-safe client.

        Args:
            provider: LLM provider ("anthropic", "openai")
            model: Model identifier
            **kwargs: Additional arguments passed to the client
        """
        self.provider = provider
        self.model = model

        if provider == "anthropic":
            import anthropic
            self._client = instructor.from_anthropic(
                anthropic.Anthropic(**kwargs)
            )
        elif provider == "openai":
            import openai
            self._client = instructor.from_openai(
                openai.OpenAI(**kwargs)
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def create(
        self,
        response_model: Type[T],
        messages: list[dict[str, str]],
        max_retries: int = 3,
        **kwargs: Any
    ) -> T:
        """
        Create a type-safe completion.

        Args:
            response_model: The Pydantic model (type) for the response
            messages: Chat messages
            max_retries: Number of retries on validation failure (chaperone)
            **kwargs: Additional arguments

        Returns:
            An instance of response_model, guaranteed to be valid
        """
        if self.provider == "anthropic":
            return self._client.messages.create(
                model=self.model,
                max_tokens=4096,
                response_model=response_model,
                messages=messages,
                max_retries=max_retries,
                **kwargs
            )
        else:  # openai
            return self._client.chat.completions.create(
                model=self.model,
                response_model=response_model,
                messages=messages,
                max_retries=max_retries,
                **kwargs
            )


class TypeSafeAgent:
    """
    An agent with type-safe input/output and optional memory.

    This is the main abstraction for building reliable AI workflows.
    Each agent has:
    - A name/identity
    - A type-safe client for inference
    - Optional memory integration (ContextFS)
    - System prompt (base type/context)
    """

    def __init__(
        self,
        name: str,
        system_prompt: Optional[str] = None,
        client: Optional[TypeSafeClient] = None,
        memory: Optional[Any] = None,  # ContextFS integration
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-20250514",
    ):
        """
        Initialize a type-safe agent.

        Args:
            name: Agent identifier
            system_prompt: Base system prompt (the agent's "type context")
            client: Pre-configured TypeSafeClient
            memory: Optional memory store (ContextFS)
            provider: LLM provider if creating new client
            model: Model if creating new client
        """
        self.name = name
        self.system_prompt = system_prompt or self._default_system_prompt()
        self.client = client or TypeSafeClient(provider=provider, model=model)
        self.memory = memory

    def _default_system_prompt(self) -> str:
        return f"""You are {self.name}, a helpful AI assistant.

You always respond with well-structured, accurate information.
When uncertain, express your uncertainty clearly.
Follow the exact output format specified."""

    def run(
        self,
        task: str,
        response_type: Type[T],
        context: Optional[list[str]] = None,
        examples: Optional[list[tuple[str, T]]] = None,
        max_retries: int = 3,
    ) -> T:
        """
        Run a task with type-safe output.

        Args:
            task: The task description (prompt)
            response_type: The expected response type (Pydantic model)
            context: Additional context to inject (MSA analog)
            examples: Few-shot examples (type annotations)
            max_retries: Retry count on failure (chaperone)

        Returns:
            Response conforming to response_type
        """
        # Build the prompt with context and examples
        prompt_parts = []

        # Add context (like MSA providing evolutionary constraints)
        if context:
            prompt_parts.append("## Relevant Context")
            for ctx in context:
                prompt_parts.append(f"- {ctx}")
            prompt_parts.append("")

        # Add examples (type annotations)
        if examples:
            prompt_parts.append("## Examples")
            for i, (example_input, example_output) in enumerate(examples, 1):
                prompt_parts.append(f"Example {i}:")
                prompt_parts.append(f"Input: {example_input}")
                prompt_parts.append(f"Output: {example_output.model_dump_json(indent=2)}")
                prompt_parts.append("")

        # Add the actual task
        prompt_parts.append("## Task")
        prompt_parts.append(task)

        full_prompt = "\n".join(prompt_parts)

        # Perform type-safe inference
        result = self.client.create(
            response_model=response_type,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": full_prompt}
            ],
            max_retries=max_retries
        )

        # Store to memory if available
        if self.memory is not None:
            self._save_to_memory(task, result)

        return result

    def _save_to_memory(self, task: str, result: BaseModel) -> None:
        """Save result to memory store."""
        if hasattr(self.memory, 'save'):
            self.memory.save(
                content=result.model_dump_json(),
                type="agent_result",
                tags=[self.name],
                summary=f"{self.name}: {task[:50]}..."
            )

    def get_context(self, query: str, limit: int = 5) -> list[str]:
        """Retrieve relevant context from memory."""
        if self.memory is None:
            return []

        if hasattr(self.memory, 'search'):
            results = self.memory.search(query, limit=limit)
            return [r.content for r in results]

        return []


def inference(
    response_type: Type[T],
    max_retries: int = 3,
    inject_context: bool = False,
    examples: Optional[list[tuple[str, T]]] = None,
) -> Callable:
    """
    Decorator for type-safe inference functions.

    Transforms a function that returns a prompt string into a function
    that returns a validated Pydantic model.

    Args:
        response_type: The expected response type
        max_retries: Retry count on validation failure
        inject_context: Whether to inject context from docstring
        examples: Few-shot examples

    Example:
        @inference(response_type=TaskResult, max_retries=3)
        def analyze_code(code: str) -> str:
            '''Analyze the given code for issues.'''
            return f"Analyze this code:\\n{code}"

        result = analyze_code("def foo(): pass")  # Returns TaskResult
    """
    def decorator(func: Callable[..., str]) -> Callable[..., T]:
        # Create a default client (can be overridden)
        _client: Optional[TypeSafeClient] = None

        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            nonlocal _client
            if _client is None:
                _client = TypeSafeClient()

            # Get the prompt from the function
            prompt = func(*args, **kwargs)

            # Build messages
            messages = []

            # Add examples if provided
            if examples:
                example_text = "\n\n".join([
                    f"Input: {ex_in}\nOutput: {ex_out.model_dump_json()}"
                    for ex_in, ex_out in examples
                ])
                messages.append({
                    "role": "system",
                    "content": f"Here are examples of expected outputs:\n\n{example_text}"
                })

            messages.append({"role": "user", "content": prompt})

            return _client.create(
                response_model=response_type,
                messages=messages,
                max_retries=max_retries
            )

        # Allow setting a custom client
        wrapper.set_client = lambda c: setattr(wrapper, '_client', c)

        return wrapper

    return decorator


def generate_task_id(prefix: str = "task") -> str:
    """Generate a unique task ID."""
    return f"{prefix}-{uuid.uuid4().hex[:8]}"
