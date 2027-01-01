"""What a fetch is doing right now, so that the CLI can draw a bar for it.

A fetch calls `step` and `count` as it goes. They do nothing unless `report_to` gave them a place to
report to.
"""

from collections.abc import Callable
from contextvars import ContextVar
from typing import NamedTuple


class Status(NamedTuple):
    step: str
    """For example `downloading`."""
    done: float = 0
    total: float | None = None
    """None if nobody knows."""
    text: str = ""
    """The count in words, for example `3.1 MB`."""


_report: ContextVar[Callable[[Status], None]] = ContextVar("report", default=lambda status: None)
_step: ContextVar[str] = ContextVar("step", default="")


def report_to(report: Callable[[Status], None]) -> None:
    """Send each status of the current thread to `report`."""
    _report.set(report)


def step(name: str) -> None:
    """Start the step `name`."""
    _step.set(name)
    _report.get()(Status(name))


def count(done: float, total: float | None, text: str) -> None:
    """Say how far the current step is."""
    _report.get()(Status(_step.get(), done, total, text))
