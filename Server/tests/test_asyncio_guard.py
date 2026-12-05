"""Tests for asyncio event-loop exception guard (issue #1511)."""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from core.asyncio_guard import (
    install_asyncio_exception_guard,
    is_selector_self_pipe_error,
)


def test_is_selector_self_pipe_error_detects_winerror_10054_and_marker():
    exc = ConnectionResetError(10054, "An existing connection was forcibly closed")
    context = {
        "message": "Exception in callback BaseSelectorEventLoop._read_from_self()",
        "exception": exc,
    }
    assert is_selector_self_pipe_error(context) is True


def test_is_selector_self_pipe_error_ignores_unrelated_connection_reset():
    exc = ConnectionResetError(10054, "Peer reset")
    context = {
        "message": "Exception in callback some_other_callback()",
        "exception": exc,
    }
    assert is_selector_self_pipe_error(context) is False


def test_guard_logs_once_and_triggers_fatal_on_repeated_self_pipe_error():
    loop = asyncio.new_event_loop()
    try:
        prev = MagicMock()
        loop.set_exception_handler(prev)
        fatal = MagicMock()

        handler = install_asyncio_exception_guard(
            loop,
            on_fatal=fatal,
            self_pipe_threshold=3,
        )

        context = {
            "message": "Exception in callback BaseSelectorEventLoop._read_from_self()",
            "exception": ConnectionResetError("Connection reset"),
        }

        handler(loop, context)
        handler(loop, context)
        assert prev.call_count == 1
        assert fatal.call_count == 0

        handler(loop, context)
        assert prev.call_count == 1
        assert fatal.call_count == 1
        fatal.assert_called_once_with(loop)

        # Further repeats do not re-trigger fatal or flood previous handler
        handler(loop, context)
        assert prev.call_count == 1
        assert fatal.call_count == 1
    finally:
        loop.close()


def test_guard_rate_limits_generic_loop_exception_floods():
    loop = asyncio.new_event_loop()
    try:
        prev = MagicMock()
        loop.set_exception_handler(prev)
        fatal = MagicMock()

        now = 100.0
        handler = install_asyncio_exception_guard(
            loop,
            on_fatal=fatal,
            flood_window_s=1.0,
            max_repeats_per_window=3,
            clock=lambda: now,
        )

        context = {
            "message": "Repeating loop error",
            "exception": RuntimeError("boom"),
        }

        for _ in range(10):
            handler(loop, context)

        assert prev.call_count == 3
        assert fatal.call_count == 0

        # Window resets after flood_window_s
        now = 101.5
        handler(loop, context)
        assert prev.call_count == 4
    finally:
        loop.close()
