"""What the note ledger needs from the current Pipeline page."""
from dataclasses import dataclass
from typing import Literal

from .note_interval import ClosedNoteInterval


@dataclass(frozen=True)
class AcceptedNoteResult:
    """A one-use disposition for the immediately following Pipeline action."""

    source: Literal["battle", "event"]
    closes_interval: bool


@dataclass(frozen=True)
class NoteBoundaryRead:
    scope: tuple[str, ...]
    page: str
    operation_id: str | int
    purpose: Literal["battle_reward", "event_payment", "event_reward"]
    close_interval: bool = False

    @property
    def phase(self):
        return "before" if self.purpose == "event_payment" else "after"


NoteBoundaryOutcome = ClosedNoteInterval | NoteBoundaryRead | None


@dataclass(frozen=True)
class NoteMenuBoundary:
    outcome: NoteBoundaryOutcome
    read_menu_inventory: bool
