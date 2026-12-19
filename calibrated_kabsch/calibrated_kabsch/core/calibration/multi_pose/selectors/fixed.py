"""Selector 'fixed': always the same mode, whatever the scores."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FixedSelector:
    """mode: the mode name to return."""

    mode: str = 'avg'
    name: str = 'fixed'

    def choose(self, scores: dict) -> str:
        return self.mode
