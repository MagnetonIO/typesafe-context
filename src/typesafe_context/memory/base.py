"""
Base memory store interface.

Defines the abstract interface for memory stores that provide
context (MSA analog) to agents.
"""

from abc import ABC, abstractmethod
from typing import Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from pydantic import BaseModel


@dataclass
class MemoryItem:
    """A single memory item."""
    id: str
    content: str
    type: str = "general"
    tags: list[str] = field(default_factory=list)
    summary: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_context_string(self) -> str:
        """Convert to a string suitable for context injection."""
        if self.summary:
            return f"[{self.type}] {self.summary}: {self.content[:200]}..."
        return f"[{self.type}] {self.content[:200]}..."


class MemoryStore(ABC):
    """
    Abstract base class for memory stores.

    Memory stores provide the "MSA" (type annotations from history)
    that help constrain agent responses based on prior context.
    """

    @abstractmethod
    def save(
        self,
        content: str,
        type: str = "general",
        tags: Optional[list[str]] = None,
        summary: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """
        Save content to memory.

        Args:
            content: The content to save (often JSON from Pydantic model)
            type: Memory type (fact, decision, task_result, etc.)
            tags: Tags for categorization
            summary: Brief summary
            metadata: Additional metadata

        Returns:
            Memory item ID
        """
        pass

    @abstractmethod
    def search(
        self,
        query: str,
        limit: int = 5,
        type: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> list[MemoryItem]:
        """
        Search memory for relevant items.

        Args:
            query: Search query
            limit: Maximum items to return
            type: Filter by type
            tags: Filter by tags

        Returns:
            List of matching memory items
        """
        pass

    @abstractmethod
    def get(self, id: str) -> Optional[MemoryItem]:
        """Get a specific memory item by ID."""
        pass

    @abstractmethod
    def list_recent(
        self,
        limit: int = 10,
        type: Optional[str] = None,
    ) -> list[MemoryItem]:
        """List recent memory items."""
        pass

    def save_result(self, result: BaseModel, tags: Optional[list[str]] = None) -> str:
        """
        Save a Pydantic model result to memory.

        Convenience method for saving typed agent results.
        """
        return self.save(
            content=result.model_dump_json(),
            type="agent_result",
            tags=tags or [],
            summary=str(result)[:100],
            metadata={"model_type": result.__class__.__name__}
        )

    def get_context_for_task(
        self,
        task: str,
        limit: int = 5,
    ) -> list[str]:
        """
        Get relevant context strings for a task.

        Returns formatted strings suitable for prompt injection.
        """
        items = self.search(task, limit=limit)
        return [item.to_context_string() for item in items]
