"""Tests for the conda-rich reporter backend."""
from __future__ import annotations

from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
from rich.live import Live
from rich.progress import Progress

from conda.plugins import CondaReporterBackend
from conda.plugins.reporter_backends.events import (
    DetailViewEvent,
    EnvsListEvent,
    FetchSectionEndEvent,
    FetchSectionStartEvent,
    FetchTaskEndEvent,
    FetchTaskProgressEvent,
    FetchTaskStartEvent,
    SpinnerEndEvent,
    SpinnerStartEvent,
)

from conda_rich.hooks import RichReporterRenderer, conda_reporter_backends


# ---------------------------------------------------------------------------
# hookimpl registration
# ---------------------------------------------------------------------------


def test_conda_reporter_backends():
    """Ensure that a CondaReporterBackend object is yielded from the hook function."""
    hook_obj = next(conda_reporter_backends())

    assert hook_obj is not None
    assert isinstance(hook_obj, CondaReporterBackend)
    assert hook_obj.name == "rich"
    assert hook_obj.description == "Rich implementation for console reporting in conda"
    assert hook_obj.renderer is RichReporterRenderer


# ---------------------------------------------------------------------------
# Fetch section / task events
# ---------------------------------------------------------------------------


def test_render_fetch_section_start():
    """render_fetch_section_start creates and starts a Progress instance."""
    renderer = RichReporterRenderer()
    renderer.render_fetch_section_start(FetchSectionStartEvent())

    assert isinstance(renderer._progress, Progress)
    assert renderer._task_ids == {}

    renderer._progress.stop()  # clean up


def test_render_fetch_task_start_registers_task():
    """render_fetch_task_start adds a rich task and maps task_id."""
    renderer = RichReporterRenderer()
    renderer.render_fetch_section_start(FetchSectionStartEvent())
    event = FetchTaskStartEvent(task_id=1, name="numpy", version="1.26", size=None)
    renderer.render_fetch_task_start(event)

    assert 1 in renderer._task_ids

    renderer._progress.stop()


def test_render_fetch_task_start_without_section_is_noop():
    """render_fetch_task_start without a prior section start is a no-op."""
    renderer = RichReporterRenderer()
    renderer.render_fetch_task_start(
        FetchTaskStartEvent(task_id=9, name="pkg", version="1", size=None)
    )
    assert renderer._task_ids == {}


def test_render_fetch_task_progress():
    """render_fetch_task_progress updates the rich task's completed fraction."""
    renderer = RichReporterRenderer()
    renderer.render_fetch_section_start(FetchSectionStartEvent())
    start_event = FetchTaskStartEvent(task_id=2, name="scipy", version="1.0", size=None)
    renderer.render_fetch_task_start(start_event)

    rich_task_id = renderer._task_ids[2]
    renderer.render_fetch_task_progress(FetchTaskProgressEvent(task_id=2, fraction=0.5))

    task = renderer._progress.tasks[rich_task_id]
    assert task.completed == pytest.approx(0.5)

    renderer._progress.stop()


def test_render_fetch_task_end():
    """render_fetch_task_end completes the rich task to 1.0 and stops it."""
    renderer = RichReporterRenderer()
    renderer.render_fetch_section_start(FetchSectionStartEvent())
    renderer.render_fetch_task_start(
        FetchTaskStartEvent(task_id=3, name="pkg", version="2.0", size=None)
    )

    rich_task_id = renderer._task_ids[3]
    renderer.render_fetch_task_end(FetchTaskEndEvent(task_id=3, success=True))

    task = renderer._progress.tasks[rich_task_id]
    assert task.completed == pytest.approx(1.0)

    renderer._progress.stop()


def test_render_fetch_section_end_clears_state():
    """render_fetch_section_end stops Progress and clears state."""
    renderer = RichReporterRenderer()
    renderer.render_fetch_section_start(FetchSectionStartEvent())
    renderer.render_fetch_task_start(
        FetchTaskStartEvent(task_id=4, name="pkg", version="1", size=None)
    )

    renderer.render_fetch_section_end(FetchSectionEndEvent(success=True))

    assert renderer._progress is None
    assert renderer._task_ids == {}


# ---------------------------------------------------------------------------
# Spinner events — quiet mode
# ---------------------------------------------------------------------------


def test_render_spinner_start_quiet(capsys, mocker):
    """render_spinner_start in quiet mode writes 'message: ...working... '."""
    mock_ctx = mocker.patch("conda_rich.hooks.context")
    mock_ctx.quiet = True

    renderer = RichReporterRenderer()
    renderer.render_spinner_start(SpinnerStartEvent(message="Solving"))

    out, _ = capsys.readouterr()
    assert "Solving" in out
    assert "working" in out


def test_render_spinner_end_quiet_success(capsys, mocker):
    """render_spinner_end in quiet mode writes 'done\\n'."""
    mock_ctx = mocker.patch("conda_rich.hooks.context")
    mock_ctx.quiet = True

    renderer = RichReporterRenderer()
    renderer.render_spinner_end(SpinnerEndEvent(message="Solving", success=True))

    out, _ = capsys.readouterr()
    assert "done" in out


def test_render_spinner_end_quiet_failure(capsys, mocker):
    """render_spinner_end in quiet mode writes 'failed' on failure."""
    mock_ctx = mocker.patch("conda_rich.hooks.context")
    mock_ctx.quiet = True

    renderer = RichReporterRenderer()
    renderer.render_spinner_start(
        SpinnerStartEvent(message="Op", fail_message="oops")
    )
    renderer.render_spinner_end(SpinnerEndEvent(message="Op", success=False))

    out, _ = capsys.readouterr()
    assert "failed" in out


# ---------------------------------------------------------------------------
# Spinner events — animated mode
# ---------------------------------------------------------------------------


def test_render_spinner_start_animated_stores_live(mocker):
    """render_spinner_start in animated mode stores a Live instance."""
    mock_ctx = mocker.patch("conda_rich.hooks.context")
    mock_ctx.quiet = False

    renderer = RichReporterRenderer()
    renderer.render_spinner_start(SpinnerStartEvent(message="Working"))

    assert "Working" in renderer._spinners
    assert isinstance(renderer._spinners["Working"], Live)
    renderer._spinners["Working"].__exit__(None, None, None)


def test_render_spinner_end_animated_removes_live(capsys, mocker):
    """render_spinner_end in animated mode removes the Live and prints '(done)'."""
    mock_ctx = mocker.patch("conda_rich.hooks.context")
    mock_ctx.quiet = False

    renderer = RichReporterRenderer()
    renderer.render_spinner_start(SpinnerStartEvent(message="Working"))
    renderer.render_spinner_end(SpinnerEndEvent(message="Working", success=True))

    assert "Working" not in renderer._spinners
    out, _ = capsys.readouterr()
    assert "done" in out


# ---------------------------------------------------------------------------
# Detail view / envs list
# ---------------------------------------------------------------------------


def test_render_detail_view(capsys):
    """render_detail_view writes formatted key:value output."""
    renderer = RichReporterRenderer()
    renderer.render_detail_view(
        DetailViewEvent(data={"field_one": "one", "field_two": "two"})
    )
    out, _ = capsys.readouterr()
    assert "field_one" in out
    assert "one" in out


def test_render_envs_list(capsys):
    """render_envs_list writes environment list output."""
    renderer = RichReporterRenderer()
    renderer.render_envs_list(EnvsListEvent(prefixes=("one", "two", "three")))
    out, _ = capsys.readouterr()
    assert "Environments" in out


# ---------------------------------------------------------------------------
# Legacy factory methods raise NotImplementedError
# ---------------------------------------------------------------------------


def test_progress_bar_raises():
    renderer = RichReporterRenderer()
    with pytest.raises(NotImplementedError):
        renderer.progress_bar("test")


def test_spinner_raises():
    renderer = RichReporterRenderer()
    with pytest.raises(NotImplementedError):
        renderer.spinner("test")


# ---------------------------------------------------------------------------
# prompt
# ---------------------------------------------------------------------------


def test_prompt(monkeypatch):
    """prompt delegates to rich Prompt.ask."""
    renderer = RichReporterRenderer()
    monkeypatch.setattr("sys.stdin", StringIO("yes\n"))

    assert renderer.prompt() == "yes"
