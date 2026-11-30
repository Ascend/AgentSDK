#!/usr/bin/env python3
# coding=utf-8
# -------------------------------------------------------------------------
# This file is part of the AgentSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# AgentSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from aura.trainer.config_validation.models import (
    Severity,
    ValidationIssue,
    ValidationReport,
    merge_validation_reports,
)


_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}
_STAGE_ORDER = {
    "train_executor": 0,
    "fully_async_task_runner": 1,
}


def log_validation_report(report: ValidationReport, logger: Any, show_config_summary: bool = True) -> None:
    """Write an aggregated validation report through a standard logger."""
    summary = (
        "Aura configuration validation completed: "
        f"{report.error_count} error(s), {report.warning_count} warning(s), "
        f"{report.info_count} info item(s), duration={report.duration_ms:.3f} ms, "
        f"stages={list(report.stages)}."
    )
    if report.has_errors:
        logger.error(summary)
    elif report.warning_count:
        logger.warning(summary)
    else:
        logger.info(summary)

    for issue in report.issues:
        log_method = {
            Severity.ERROR: logger.error,
            Severity.WARNING: logger.warning,
            Severity.INFO: logger.info,
        }[issue.severity]
        log_method(_format_issue(issue))

    if show_config_summary:
        logger.info(
            "Aura resolved configuration summary: %s",
            json.dumps(report.config, ensure_ascii=False, sort_keys=True, default=str),
        )


def write_json_report(report: ValidationReport, report_path: str | os.PathLike[str]) -> Path:
    """Atomically export a validation report as UTF-8 JSON."""
    path = Path(report_path)
    with _locked_report_path(path):
        _write_payload_atomic(report.to_dict(), path)
    return path


def write_aggregated_json_report(
    report: ValidationReport,
    report_path: str | os.PathLike[str],
    stage: str,
) -> ValidationReport:
    """Replace one stage result and atomically publish the merged run report."""
    if not report.run_id:
        raise ValueError("an aggregated validation report must have a run_id")
    if report.stages != (stage,):
        raise ValueError("an aggregated validation report must contain exactly its current stage")

    path = Path(report_path)
    with _locked_report_path(path):
        stage_reports: dict[str, ValidationReport] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as stream:
                existing_payload = json.load(stream)
            if existing_payload.get("run_id") == report.run_id:
                raw_stage_reports = existing_payload.get("stage_reports", {})
                if not isinstance(raw_stage_reports, dict):
                    raise TypeError("validation report stage_reports must be a mapping")
                stage_reports = {
                    name: ValidationReport.from_dict(stage_report)
                    for name, stage_report in raw_stage_reports.items()
                }

        stage_reports[stage] = report
        ordered_stage_names = sorted(
            stage_reports,
            key=lambda name: (_STAGE_ORDER.get(name, len(_STAGE_ORDER)), name),
        )
        merged_report = merge_validation_reports(
            *(stage_reports[name] for name in ordered_stage_names)
        )
        payload = merged_report.to_dict()
        payload["stage_reports"] = {
            name: stage_reports[name].to_dict()
            for name in ordered_stage_names
        }
        _write_payload_atomic(payload, path)
    return merged_report


@contextmanager
def _locked_report_path(path: Path):
    """Serialize report updates across threads and, on Linux, processes."""
    resolved_path = path.resolve()
    with _LOCKS_GUARD:
        thread_lock = _PATH_LOCKS.setdefault(resolved_path, threading.Lock())

    with thread_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_name(f".{path.name}.lock")
        with lock_path.open("a+b") as lock_stream:
            file_lock = _load_file_lock()
            if file_lock is not None:
                file_lock.flock(lock_stream.fileno(), file_lock.LOCK_EX)
            try:
                yield
            finally:
                if file_lock is not None:
                    file_lock.flock(lock_stream.fileno(), file_lock.LOCK_UN)


def _load_file_lock():
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows uses the in-process lock.
        return None
    return fcntl


def _write_payload_atomic(payload: dict[str, Any], path: Path) -> None:
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, default=str)
            stream.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _format_issue(issue: ValidationIssue) -> str:
    return (
        f"[{issue.severity.value.upper()}] {issue.rule_id}: {issue.message}; "
        f"path={issue.path}, current={issue.value!r}, expected={issue.expected}, "
        f"source={issue.source}, suggestion={issue.suggestion}"
    )
