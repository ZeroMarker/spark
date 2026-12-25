from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class Registry:
    """Minimal explicit registry for Spark's 4 orthogonal architecture axes."""

    def __init__(self, axis_name: str) -> None:
        self.axis_name = axis_name
        self._items: dict[str, Callable[..., object]] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def decorator(cls: T) -> T:
            if name in self._items:
                raise KeyError(f"{self.axis_name!r} plugin {name!r} already registered")
            self._items[name] = cls  # type: ignore[assignment]
            return cls

        return decorator

    def get(self, name: str) -> Callable[..., object]:
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(
                f"Unknown {self.axis_name} plugin {name!r}. Available: {available}"
            )
        return self._items[name]

    def available(self) -> list[str]:
        return sorted(self._items)


RESIDUAL_REGISTRY = Registry("residual")
RECURRENCE_REGISTRY = Registry("recurrence")
MIXER_REGISTRY = Registry("mixer")
FFN_REGISTRY = Registry("ffn")
