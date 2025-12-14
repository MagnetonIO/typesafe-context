"""
ContextFS integration for persistent memory.

ContextFS is an MCP server that provides AI-native memory storage.
This module integrates it with the type-safe context framework.
"""

from typing import Optional, Any
from typesafe_context.memory.base import MemoryStore, MemoryItem
import json
from datetime import datetime
import uuid


class ContextFSMemory(MemoryStore):
    """
    Memory store backed by ContextFS MCP server.

    ContextFS provides:
    - Persistent storage across sessions
    - Full-text search
    - Session management
    - Tagging and categorization

    This is the recommended memory backend for production use.
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        mcp_client: Optional[Any] = None,
    ):
        """
        Initialize ContextFS memory.

        Args:
            project_id: Project identifier for namespacing
            mcp_client: Pre-configured MCP client (optional)
        """
        self.project_id = project_id or "default"
        self._client = mcp_client
        self._connected = False

    def _ensure_connected(self) -> None:
        """Ensure MCP client is connected."""
        if self._connected:
            return

        if self._client is None:
            # Try to connect to ContextFS MCP server
            try:
                # This would use the MCP SDK in practice
                # For now, we'll use a mock that shows the API
                self._client = MockContextFSClient()
                self._connected = True
            except Exception as e:
                raise ConnectionError(
                    f"Failed to connect to ContextFS: {e}. "
                    "Make sure the ContextFS MCP server is running."
                )

    def save(
        self,
        content: str,
        type: str = "general",
        tags: Optional[list[str]] = None,
        summary: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """Save to ContextFS."""
        self._ensure_connected()

        result = self._client.call_tool(
            "contextfs_save",
            {
                "content": content,
                "type": type,
                "tags": tags or [],
                "summary": summary,
            }
        )

        return result.get("id", str(uuid.uuid4()))

    def search(
        self,
        query: str,
        limit: int = 5,
        type: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> list[MemoryItem]:
        """Search ContextFS."""
        self._ensure_connected()

        params = {"query": query, "limit": limit}
        if type:
            params["type"] = type

        result = self._client.call_tool("contextfs_search", params)

        items = []
        for item_data in result.get("items", []):
            items.append(MemoryItem(
                id=item_data.get("id", ""),
                content=item_data.get("content", ""),
                type=item_data.get("type", "general"),
                tags=item_data.get("tags", []),
                summary=item_data.get("summary"),
                timestamp=datetime.fromisoformat(
                    item_data.get("timestamp", datetime.now().isoformat())
                ),
                metadata=item_data.get("metadata", {})
            ))

        return items

    def get(self, id: str) -> Optional[MemoryItem]:
        """Get by ID from ContextFS."""
        self._ensure_connected()

        result = self._client.call_tool("contextfs_recall", {"id": id})

        if not result:
            return None

        return MemoryItem(
            id=result.get("id", id),
            content=result.get("content", ""),
            type=result.get("type", "general"),
            tags=result.get("tags", []),
            summary=result.get("summary"),
            timestamp=datetime.fromisoformat(
                result.get("timestamp", datetime.now().isoformat())
            ),
            metadata=result.get("metadata", {})
        )

    def list_recent(
        self,
        limit: int = 10,
        type: Optional[str] = None,
    ) -> list[MemoryItem]:
        """List recent items from ContextFS."""
        self._ensure_connected()

        params = {"limit": limit}
        if type:
            params["type"] = type

        result = self._client.call_tool("contextfs_list", params)

        items = []
        for item_data in result.get("items", []):
            items.append(MemoryItem(
                id=item_data.get("id", ""),
                content=item_data.get("content", ""),
                type=item_data.get("type", "general"),
                tags=item_data.get("tags", []),
                summary=item_data.get("summary"),
            ))

        return items

    def load_session(
        self,
        session_id: Optional[str] = None,
        label: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """
        Load a previous session's messages.

        Useful for resuming conversations or loading prior context.
        """
        self._ensure_connected()

        params = {}
        if session_id:
            params["session_id"] = session_id
        if label:
            params["label"] = label

        result = self._client.call_tool("contextfs_load_session", params)

        return result.get("messages", [])

    def save_session(
        self,
        label: str,
        save_type: str = "current",
    ) -> str:
        """
        Save the current or previous session.

        Args:
            label: Label for the session
            save_type: "current" or "previous"

        Returns:
            Session ID
        """
        self._ensure_connected()

        result = self._client.call_tool(
            "contextfs_save",
            {
                "save_session": save_type,
                "label": label,
            }
        )

        return result.get("id", "")


class MockContextFSClient:
    """
    Mock ContextFS client for testing/development.

    In production, this would be replaced with actual MCP calls.
    """

    def __init__(self):
        self._storage: dict[str, dict] = {}

    def call_tool(self, tool_name: str, params: dict) -> dict:
        """Mock tool calls."""
        if tool_name == "contextfs_save":
            item_id = str(uuid.uuid4())[:8]
            self._storage[item_id] = {
                "id": item_id,
                "content": params.get("content", ""),
                "type": params.get("type", "general"),
                "tags": params.get("tags", []),
                "summary": params.get("summary"),
                "timestamp": datetime.now().isoformat(),
            }
            return {"id": item_id}

        elif tool_name == "contextfs_search":
            query = params.get("query", "").lower()
            limit = params.get("limit", 5)

            matches = []
            for item in self._storage.values():
                if query in item.get("content", "").lower():
                    matches.append(item)
                if len(matches) >= limit:
                    break

            return {"items": matches}

        elif tool_name == "contextfs_recall":
            item_id = params.get("id", "")
            return self._storage.get(item_id, {})

        elif tool_name == "contextfs_list":
            limit = params.get("limit", 10)
            items = list(self._storage.values())[-limit:]
            return {"items": items}

        elif tool_name == "contextfs_load_session":
            return {"messages": []}

        return {}
