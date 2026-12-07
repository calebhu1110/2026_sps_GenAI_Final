"""The roster workflow as an explicit state machine. Pure; no I/O.

    DRAFT_INPUT -> PARSED -> CONFIRMED -> SCHEDULE_DRAFTED -> APPROVED -> PUBLISHED
    any state except CANCELLED -> CANCELLED

Whether a roster can be published is decided here and by the checker, never by
model output: publishing is only possible from APPROVED, and APPROVED is only
reachable through an explicit human approval of a draft that passed the checker.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal


class State(StrEnum):
    DRAFT_INPUT = "DRAFT_INPUT"
    PARSED = "PARSED"
    CONFIRMED = "CONFIRMED"
    SCHEDULE_DRAFTED = "SCHEDULE_DRAFTED"
    APPROVED = "APPROVED"
    PUBLISHED = "PUBLISHED"
    CANCELLED = "CANCELLED"


Action = Literal["parse", "confirm", "draft", "approve", "publish", "cancel", "reset"]
ACTIONS: tuple[Action, ...] = ("parse", "confirm", "draft", "approve", "publish", "cancel", "reset")

# Which states each action may start from. Anything else is illegal.
ALLOWED_FROM: dict[str, frozenset[State]] = {
    # Re-parsing while PARSED replaces the unconfirmed result.
    "parse": frozenset({State.DRAFT_INPUT, State.PARSED}),
    "confirm": frozenset({State.PARSED}),
    # Re-drafting replaces an unapproved draft.
    "draft": frozenset({State.CONFIRMED, State.SCHEDULE_DRAFTED}),
    "approve": frozenset({State.SCHEDULE_DRAFTED}),
    "publish": frozenset({State.APPROVED}),
    "cancel": frozenset(set(State) - {State.CANCELLED}),
    # Start a new round once the current one has ended.
    "reset": frozenset({State.CANCELLED, State.PUBLISHED}),
}

# The forward order shown in the UI.
STEPS: tuple[State, ...] = (
    State.DRAFT_INPUT, State.PARSED, State.CONFIRMED,
    State.SCHEDULE_DRAFTED, State.APPROVED, State.PUBLISHED,
)


class IllegalTransition(Exception):
    def __init__(self, state: State, action: str) -> None:
        super().__init__(f"Cannot {action} in state {state}")
        self.state = state
        self.action = action


def require(state: State, action: str) -> None:
    """Raise IllegalTransition unless `action` may start from `state`."""
    if action not in ALLOWED_FROM or state not in ALLOWED_FROM[action]:
        raise IllegalTransition(state, action)


def can(state: State, action: str) -> bool:
    return action in ALLOWED_FROM and state in ALLOWED_FROM[action]
