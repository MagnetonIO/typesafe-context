"""
Local in-memory and file-based memory store.

Simple memory implementation for development and testing,
or for use cases that don't need persistence.
"""

from typing import Optional, Any
from typesafe_context.memory.base import MemoryStore, MemoryItem
from datetime import datetime
import uuid
import json
from pathlib import Path


class LocalMemory(MemoryStore):
    """
    Simple in-memory store with optional file persistence.

    Good for:
    - Development and testing
    - Single-session use cases
    - Lightweight deployments
    """

    def __init__(
        self,
        persist_path: Optional[str] = None,
    ):
        """
        Initialize local memory.

        Args:
            persist_path: Optional path to persist memory to disk
        """
        self._storage: dict[str, MemoryItem] = {}
        self._persist_path = Path(persist_path) if persist_path else None

        # Load from disk if exists
        if self._persist_path and self._persist_path.exists():
            self._load_from_disk()

    def save(
        self,
        content: str,
        type: str = "general",
        tags: Optional[list[str]] = None,
        summary: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Save to local memory."""
        item_id = str(uuid.uuid4())[:12]

        item = MemoryItem(
            id=item_id,
            content=content,
            type=type,
            tags=tags or [],
            summary=summary,
            timestamp=datetime.now(),
            metadata=metadata or {},
        )

        self._storage[item_id] = item

        # Persist if configured
        if self._persist_path:
            self._save_to_disk()

        return item_id

    def search(
        self,
        query: str,
        limit: int = 5,
        type: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> list[MemoryItem]:
        """Search local memory (simple text matching)."""
        query_lower = query.lower()
        matches = []

        for item in self._storage.values():
            # Filter by type
            if type and item.type != type:
                continue

            # Filter by tags
            if tags and not any(t in item.tags for t in tags):
                continue

            # Text search
            if query_lower in item.content.lower():
                matches.append(item)
            elif item.summary and query_lower in item.summary.lower():
                matches.append(item)

            if len(matches) >= limit:
                break

        # Sort by timestamp (most recent first)
        matches.sort(key=lambda x: x.timestamp, reverse=True)

        return matches[:limit]

    def get(self, id: str) -> Optional[MemoryItem]:
        """Get by ID."""
        return self._storage.get(id)

    def list_recent(
        self,
        limit: int = 10,
        type: Optional[str] = None,
    ) -> list[MemoryItem]:
        """List recent items."""
        items = list(self._storage.values())

        if type:
            items = [i for i in items if i.type == type]

        items.sort(key=lambda x: x.timestamp, reverse=True)

        return items[:limit]

    def clear(self) -> None:
        """Clear all memory."""
        self._storage.clear()
        if self._persist_path and self._persist_path.exists():
            self._persist_path.unlink()

    def _save_to_disk(self) -> None:
        """Persist memory to disk."""
        if not self._persist_path:
            return

        data = {
            id: {
                "id": item.id,
                "content": item.content,
                "type": item.type,
                "tags": item.tags,
                "summary": item.summary,
                "timestamp": item.timestamp.isoformat(),
                "metadata": item.metadata,
            }
            for id, item in self._storage.items()
        }

        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._persist_path.write_text(json.dumps(data, indent=2))

    def _load_from_disk(self) -> None:
        """Load memory from disk."""
        if not self._persist_path or not self._persist_path.exists():
            return

        data = json.loads(self._persist_path.read_text())

        for id, item_data in data.items():
            self._storage[id] = MemoryItem(
                id=item_data["id"],
                content=item_data["content"],
                type=item_data.get("type", "general"),
                tags=item_data.get("tags", []),
                summary=item_data.get("summary"),
                timestamp=datetime.fromisoformat(item_data["timestamp"]),
                metadata=item_data.get("metadata", {}),
            )
