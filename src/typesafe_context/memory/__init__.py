"""
Memory integration for type-safe context engineering.

This module provides integration with various memory/context stores,
with a focus on ContextFS for persistent memory across sessions.
"""

from typesafe_context.memory.base import MemoryStore, MemoryItem
from typesafe_context.memory.contextfs import ContextFSMemory
from typesafe_context.memory.local import LocalMemory

__all__ = [
    "MemoryStore",
    "MemoryItem",
    "ContextFSMemory",
    "LocalMemory",
]
