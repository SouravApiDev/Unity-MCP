"""Asyncio event-loop exception guard to prevent unbounded log floods and hung loops.

On Windows with SelectorEventLoop, a reset self-pipe socket (WinError 10054) causes
BaseSelectorEventLoop._read_from_self() to fail on every event-loop tick in an
infinite loop, flooding stderr/launch logs at megabytes per second (issue #1511).
This guard rate-limits repeated identical loop exceptions and triggers a clean exit
if the selector self-pipe fails repeatedly.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("mcp-for-unity-server")

_SELF_PIPE_MARKER = "_read_from_self"
_WINERROR_CONN_RESET = 10054


def is_selector_self_pipe_error(context: dict[str, Any]) -> bool:
    """Return True if the loop exception context represents a broken selector self-pipe."""
    exc = context.get("exception")
    if not isinstance(exc, OSError):
        return False

    is_reset = isinstance(exc, ConnectionResetError) or (
        getattr(exc, "winerror", None) == _WINERROR_CONN_RESET
        or getattr(exc, "errno", None) == _WINERROR_CONN_RESET
    )
    if not is_reset:
        return False

    message = str(context.get("message") or "")
    if _SELF_PIPE_MARKER in message:
        return True

    handle = context.get("handle")
    if handle is not None and _SELF_PIPE_MARKER in repr(handle):
        return True

    tb = exc.__traceback__
    if tb is not None:
        for frame in traceback.extract_tb(tb):
            if frame.name == _SELF_PIPE_MARKER:
                return True

    return False


def _default_fatal_shutdown(loop: asyncio.AbstractEventLoop) -> None:
    """Stop the broken event loop and force process exit if the loop cannot wake."""
    try:
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
    except Exception:
        pass

    def _force_exit() -> None:
        try:
            logging.shutdown()
        finally:
            os._exit(1)

    timer = threading.Timer(2.0, _force_exit)
    timer.daemon = True
    timer.start()


def install_asyncio_exception_guard(
    loop: asyncio.AbstractEventLoop,
    *,
    on_fatal: Callable[[asyncio.AbstractEventLoop], None] | None = None,
    self_pipe_threshold: int = 3,
    flood_window_s: float = 1.0,
    max_repeats_per_window: int = 10,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[asyncio.AbstractEventLoop, dict[str, Any]], None]:
    """Install an exception handler on *loop* that caps log floods and exits on dead self-pipes."""
    previous_handler = loop.get_exception_handler()
    fatal_callback = on_fatal or _default_fatal_shutdown

    state_lock = threading.Lock()
    self_pipe_failures = 0
    fatal_triggered = False
    window_started = clock()
    repeat_counts: dict[tuple[str, str], int] = {}
    suppressed_notices: set[tuple[str, str]] = set()

    def _delegate(target_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        if previous_handler is not None:
            previous_handler(target_loop, context)
        else:
            target_loop.default_exception_handler(context)

    def _guarded_handler(target_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        nonlocal self_pipe_failures, fatal_triggered, window_started

        if is_selector_self_pipe_error(context):
            should_log = False
            trigger_fatal = False
            with state_lock:
                self_pipe_failures += 1
                if self_pipe_failures == 1:
                    should_log = True
                if not fatal_triggered and self_pipe_failures >= self_pipe_threshold:
                    fatal_triggered = True
                    trigger_fatal = True

            if should_log:
                _delegate(target_loop, context)

            if trigger_fatal:
                logger.critical(
                    "Detected %d consecutive selector self-pipe ConnectionResetError failures "
                    "(_read_from_self); stopping server to prevent infinite loop and log bloat.",
                    self_pipe_failures,
                )
                fatal_callback(target_loop)
            return

        exc = context.get("exception")
        exc_name = type(exc).__qualname__ if exc is not None else ""
        msg_key = str(context.get("message") or "")[:200]
        key = (exc_name, msg_key)

        now = clock()
        allow_delegate = True
        log_suppression = False
        with state_lock:
            if now - window_started >= flood_window_s:
                window_started = now
                repeat_counts.clear()
                suppressed_notices.clear()

            count = repeat_counts.get(key, 0) + 1
            repeat_counts[key] = count
            if count > max_repeats_per_window:
                allow_delegate = False
                if key not in suppressed_notices:
                    suppressed_notices.add(key)
                    log_suppression = True

        if allow_delegate:
            _delegate(target_loop, context)
        elif log_suppression:
            logger.error(
                "Suppressing repeated asyncio loop exceptions (%s: %s) to prevent log flooding.",
                exc_name or "Exception",
                msg_key,
            )

    loop.set_exception_handler(_guarded_handler)
    return _guarded_handler
