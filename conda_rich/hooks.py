"""
Defines a "rich" reporter backend.
This reporter backend provides Rich-based output for conda.
"""

from __future__ import annotations

import sys

from typing import TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, TaskID, TextColumn
from rich.prompt import Prompt

from conda.base.context import context
from conda.plugins import CondaReporterBackend, hookimpl
from conda.plugins.reporter_backends.events import (
    DetailViewEvent,
    EnvsListEvent,
    FetchSectionEndEvent,
    FetchSectionStartEvent,
    FetchTaskEndEvent,
    FetchTaskProgressEvent,
    FetchTaskStartEvent,
    RenderDataEvent,
    SpinnerEndEvent,
    SpinnerStartEvent,
)
from conda.plugins.types import ReporterRendererBase

if TYPE_CHECKING:
    pass


class RichReporterRenderer(ReporterRendererBase):
    """
    Rich-based implementation for console reporting in conda.
    """

    def __init__(self) -> None:
        self._progress: Progress | None = None
        self._task_ids: dict[int, TaskID] = {}   # task_id → rich TaskID
        self._spinners: dict[str, Live] = {}      # message → Live context

    # ------------------------------------------------------------------
    # render_* event handlers
    # ------------------------------------------------------------------

    def render_data(self, event: RenderDataEvent) -> None:
        text = str(event.data)
        if not text.endswith("\n"):
            text += "\n"
        sys.stdout.write(text)

    def render_detail_view(self, event: DetailViewEvent) -> None:
        data = event.data
        longest_header = max(map(len, data.keys()))
        table_parts = [""]
        for header, value in data.items():
            table_parts.append(f" {header:>{longest_header}} : {value}")
        table_parts.append("\n")
        sys.stdout.write("\n".join(table_parts))

    def render_envs_list(self, event: EnvsListEvent) -> None:
        console = Console(file=sys.stdout)
        with console.capture() as capture:
            console.print("Environments")
            console.print(list(event.prefixes))
        sys.stdout.write(capture.get())

    def render_spinner_start(self, event: SpinnerStartEvent) -> None:
        if context.quiet:
            sys.stdout.write(f"{event.message}: ...working... ")
            sys.stdout.flush()
        else:
            progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                SpinnerColumn("aesthetic"),
            )
            live = Live(progress, transient=True)
            live.__enter__()
            progress.add_task(event.message, start=False)
            self._spinners[event.message] = live

    def render_spinner_end(self, event: SpinnerEndEvent) -> None:
        if context.quiet:
            if event.success:
                sys.stdout.write("done\n")
            else:
                sys.stdout.write("failed\n")
            sys.stdout.flush()
        else:
            live = self._spinners.pop(event.message, None)
            if live is not None:
                live.console.print(f"{event.message} (done)")
                live.__exit__(None, None, None)

    def render_fetch_section_start(self, event: FetchSectionStartEvent) -> None:
        console = Console(file=sys.stdout)
        self._progress = Progress(transient=True, console=console)
        self._task_ids = {}
        self._progress.start()

    def render_fetch_task_start(self, event: FetchTaskStartEvent) -> None:
        if self._progress is None:
            return  # defensive: no-op if section was never started
        description = f"{event.name}-{event.version}" if event.name else ""
        rich_task_id = self._progress.add_task(description, total=1)
        self._task_ids[event.task_id] = rich_task_id

    def render_fetch_task_progress(self, event: FetchTaskProgressEvent) -> None:
        if self._progress is None:
            return
        rich_task_id = self._task_ids.get(event.task_id)
        if rich_task_id is not None:
            self._progress.update(rich_task_id, completed=event.fraction)

    def render_fetch_task_end(self, event: FetchTaskEndEvent) -> None:
        if self._progress is None:
            return
        rich_task_id = self._task_ids.get(event.task_id)
        if rich_task_id is not None:
            self._progress.update(rich_task_id, completed=1.0)
            self._progress.stop_task(rich_task_id)

    def render_fetch_section_end(self, event: FetchSectionEndEvent) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None
            self._task_ids.clear()

    # ------------------------------------------------------------------
    # Synchronous query
    # ------------------------------------------------------------------

    def prompt(
        self, message: str = "Continue?", choices=("yes", "no"), default: str = "yes"
    ) -> str:
        """Implementation of prompt using rich."""
        return Prompt.ask(message, choices=list(choices), default=default)

    # ------------------------------------------------------------------
    # Legacy factory methods — kept so the deprecated base-class path
    # still dispatches correctly during the migration window.
    # ------------------------------------------------------------------

    def detail_view(self, data: dict[str, str | int | bool], **kwargs) -> str:
        longest_header = max(map(len, data.keys()))
        table_parts = [""]
        for header, value in data.items():
            table_parts.append(f" {header:>{longest_header}} : {value}")
        table_parts.append("\n")
        return "\n".join(table_parts)

    def envs_list(self, data, **kwargs) -> str:
        console = Console(file=sys.stdout)
        with console.capture() as capture:
            console.print("Environments")
            console.print(data)
        return capture.get()

    def progress_bar(self, description: str, **kwargs):
        raise NotImplementedError(
            "RichReporterRenderer uses the event-based render_fetch_* methods; "
            "progress_bar() is no longer supported."
        )

    def spinner(self, message, fail_message="failed\n"):
        raise NotImplementedError(
            "RichReporterRenderer uses the event-based render_spinner_* methods; "
            "spinner() is no longer supported."
        )


@hookimpl
def conda_reporter_backends():
    """
    Reporter backend for rich
    """
    yield CondaReporterBackend(
        name="rich",
        description="Rich implementation for console reporting in conda",
        renderer=RichReporterRenderer,
    )
