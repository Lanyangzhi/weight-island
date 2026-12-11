"""ResetWindow: bounded working-memory slot manager for drift-free base-reset weight editing.

Instead of stacking sequential edits on top of previously edited weights (which
accumulates interference and degrades perplexity), ResetWindow maintains a bounded
table of active ``(entity -> value)`` slots. On update or eviction, callers re-solve
the entire active window cleanly starting from the immutable base snapshot ``W_base``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class MemorySlot:
    entity: str
    content: str
    priority: float = 1.0
    updated_at: int = 0
    metadata: dict = field(default_factory=dict)


class ResetWindow:
    """Bounded priority + LRU slot cache with optional eviction callback."""

    def __init__(
        self,
        capacity: int = 12,
        on_evict: Callable[[MemorySlot], None] | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self.on_evict = on_evict
        self._slots: dict[str, MemorySlot] = {}
        self._step: int = 0

    def __len__(self) -> int:
        return len(self._slots)

    def __contains__(self, entity: str) -> bool:
        return entity in self._slots

    def get(self, entity: str) -> MemorySlot | None:
        return self._slots.get(entity)

    def as_dict(self) -> dict[str, str]:
        """Return active ``entity -> content`` mapping in insertion order."""
        return {k: v.content for k, v in self._slots.items()}

    def slots(self) -> list[MemorySlot]:
        return list(self._slots.values())

    def upsert(
        self,
        entity: str,
        content: str,
        priority: float = 1.0,
        metadata: dict | None = None,
    ) -> tuple[str, MemorySlot | None]:
        """Insert or overwrite an entity slot, evicting lowest-(priority, updated_at) if full.

        Note:
            Eviction intentionally uses positive ``updated_at`` so the **oldest**
            lowest-priority entry is evicted first (LRU within equal priority).

        Returns:
            ``(event_type, evicted_slot)`` where ``event_type`` is one of
            ``"add"``, ``"overwrite"``, or ``"evict"``.
        """
        self._step += 1
        meta = dict(metadata) if metadata else {}

        if entity in self._slots:
            slot = self._slots[entity]
            slot.content = content
            slot.priority = float(priority)
            slot.updated_at = self._step
            slot.metadata.update(meta)
            return "overwrite", None

        evicted: MemorySlot | None = None
        event = "add"
        if len(self._slots) >= self.capacity:
            victim_key = min(
                self._slots.keys(),
                key=lambda k: (self._slots[k].priority, self._slots[k].updated_at),
            )
            evicted = self._slots.pop(victim_key)
            event = "evict"
            if self.on_evict is not None:
                self.on_evict(evicted)

        self._slots[entity] = MemorySlot(
            entity=entity,
            content=content,
            priority=float(priority),
            updated_at=self._step,
            metadata=meta,
        )
        return event, evicted

    def remove(self, entity: str) -> MemorySlot | None:
        """Delete an entity slot if present."""
        return self._slots.pop(entity, None)

    def clear(self) -> None:
        """Remove all slots without resetting step counter."""
        self._slots.clear()
