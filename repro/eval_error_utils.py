#!/usr/bin/env python3
"""Shared structured error reporting for main-table evaluation scripts."""

from __future__ import annotations

import traceback
from typing import Any, Mapping


def generation_error(exc: Exception, probe: Mapping[str, Any], index: int) -> tuple[str, dict[str, Any]]:
    message = str(exc)
    trace = traceback.format_exc()
    lines = [line.strip() for line in message.splitlines() if line.strip()]
    root_cause = "\n".join(lines[-8:]) if lines else repr(exc)
    sample = {
        key: probe[key]
        for key in ("name", "row_index", "question_id", "image_id", "image_path")
        if key in probe
    }
    error = {
        "result_index": index,
        "sample": sample,
        "exception_type": type(exc).__name__,
        "message": message,
        "root_cause_tail": root_cause,
        "traceback": trace,
    }
    return f"[generation_error] {type(exc).__name__}: {root_cause}", error


def add_run_status(summary: dict[str, Any], errors: list[dict[str, Any]]) -> None:
    summary["run_status"] = "failed" if errors else "passed"
    summary["generation_error_count"] = len(errors)
    summary["generation_errors"] = errors


def exit_if_generation_errors(errors: list[dict[str, Any]]) -> None:
    if errors:
        raise SystemExit(2)
