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

from collections.abc import Iterable
from concurrent.futures import Future, wait
import logging
from queue import Empty, Queue
from threading import Thread
from time import perf_counter

from aura.trainer.config_validation.context import ValidationContext
from aura.trainer.config_validation.models import (
    ConfigValidationError,
    Severity,
    ValidationIssue,
    ValidationReport,
)
from aura.trainer.config_validation.registry import RuleRegistry, ValidationRule
from aura.trainer.config_validation.reporter import (
    log_validation_report,
    write_aggregated_json_report,
    write_json_report,
)


_SEVERITY_ORDER = {
    Severity.ERROR: 0,
    Severity.WARNING: 1,
    Severity.INFO: 2,
}
_LOGGER = logging.getLogger(__name__)


class ConfigValidator:
    """Execute registered rules and aggregate deterministic results."""

    def __init__(self, registry: RuleRegistry):
        if not isinstance(registry, RuleRegistry):
            raise TypeError("registry must be an instance of RuleRegistry")
        self._registry = registry

    def validate(
        self,
        context: ValidationContext,
        scopes: set[str] | None = None,
    ) -> ValidationReport:
        """Run every applicable rule and return one aggregated report."""
        started_at = perf_counter()
        issues: list[ValidationIssue] = []
        enabled_rules: list[ValidationRule] = []

        for rule in self._registry.get_rules(scopes):
            if rule.default_value_notice and not context.options.show_default_warnings:
                continue
            try:
                if rule.is_enabled(context):
                    enabled_rules.append(rule)
            except Exception as exc:  # A broken rule must not hide other configuration errors.
                issues.append(self._internal_issue(rule, exc, "is_enabled"))

        memory_rules = [rule for rule in enabled_rules if not rule.io_bound]
        io_rules = [rule for rule in enabled_rules if rule.io_bound]

        for rule in memory_rules:
            issues.extend(self._run_rule(rule, context))
        issues.extend(self._run_io_rules(io_rules, context))

        issues.sort(key=lambda issue: (_SEVERITY_ORDER[issue.severity], issue.rule_id, issue.path))
        duration_ms = (perf_counter() - started_at) * 1000

        return ValidationReport(
            issues=tuple(issues),
            duration_ms=duration_ms,
            scopes=tuple(sorted(scopes or {scope for rule in enabled_rules for scope in rule.scopes})),
            config=context.snapshot(),
            sources=dict(context.source_map),
        )

    def validate_or_raise(
        self,
        context: ValidationContext,
        scopes: set[str] | None = None,
    ) -> ValidationReport:
        """Validate, then raise once if strict mode is enabled and errors exist."""
        report = self.validate(context, scopes)
        if context.options.strict and report.has_errors:
            raise ConfigValidationError(report)
        return report

    def execute(
        self,
        context: ValidationContext,
        scopes: set[str] | None = None,
        logger=None,
        stage: str | None = None,
        run_id: str | None = None,
    ) -> ValidationReport:
        """Validate, emit configured reports, and finally enforce strict mode."""
        if (stage is None) != (run_id is None):
            raise ValueError("stage and run_id must be provided together")
        report = self.validate(context, scopes)
        if stage is not None and run_id is not None:
            report = report.with_stage(stage, run_id)

        if logger is not None:
            log_validation_report(report, logger, context.options.show_config_summary)
        if context.options.report_path:
            if stage is None:
                write_json_report(report, context.options.report_path)
            else:
                write_aggregated_json_report(report, context.options.report_path, stage)
        if context.options.strict and report.has_errors:
            raise ConfigValidationError(report)

        return report

    def _run_io_rules(
        self,
        rules: list[ValidationRule],
        context: ValidationContext,
    ) -> list[ValidationIssue]:
        if not rules:
            return []

        deadline = perf_counter() + context.options.io_timeout
        tasks = Queue()
        futures = []
        for rule in rules:
            future = Future()
            futures.append(future)
            tasks.put((future, rule))

        def run_pending_rules():
            while perf_counter() < deadline:
                try:
                    future, rule = tasks.get_nowait()
                except Empty:
                    return
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(self._run_rule(rule, context))
                except BaseException as exc:
                    # Every started Future must finish, even if a rule exits its worker.
                    future.set_result([self._internal_issue(rule, exc, "validate")])

        # ThreadPoolExecutor joins even daemon workers at interpreter shutdown.
        # Use a bounded set of daemon workers so an uninterruptible NFS call
        # cannot keep a failed pre-Ray process alive after the deadline.
        try:
            for index in range(min(context.options.max_io_workers, len(rules))):
                Thread(target=run_pending_rules, daemon=True,
                       name=f"aura-config-validation-{index}").start()
            completed, pending = wait(futures, timeout=max(0.0, deadline - perf_counter()))
        finally:
            for future in futures:
                future.cancel()  # Running calls cannot be interrupted; cancel queued checks.

        issues = []
        for rule, future in zip(rules, futures):
            if future in completed:
                issues.extend(future.result())
            else:
                issues.append(self._io_timeout_issue(rule, context.options.io_timeout))
        if pending:
            _LOGGER.error(
                "I/O validation exceeded io_timeout=%s seconds; unfinished rules: %s. "
                "Check NFS/server connectivity and mounts before retrying.",
                context.options.io_timeout,
                ", ".join(rule.rule_id for rule, future in zip(rules, futures) if future in pending),
            )
        return issues

    @staticmethod
    def _io_timeout_issue(rule: ValidationRule, timeout: float) -> ValidationIssue:
        return ValidationIssue(
            rule_id=f"{rule.rule_id}.timeout",
            severity=Severity.ERROR,
            path=getattr(rule, "path", "<validator>"),
            value={"io_timeout": timeout},
            expected="I/O rule finishes within the shared batch deadline",
            source="internal",
            message=f"I/O rule {rule.rule_id} did not finish within io_timeout={timeout} seconds.",
            suggestion="Check NFS/server connectivity and mounts, then retry. Increase "
                       "config_validation.io_timeout only for known slow but healthy storage.",
        )

    def _run_rule(self, rule: ValidationRule, context: ValidationContext) -> list[ValidationIssue]:
        try:
            result = rule.validate(context)
            return self._normalize_result(rule, result)
        except Exception as exc:  # A broken rule must be visible and must not stop aggregation.
            return [self._internal_issue(rule, exc, "validate")]

    @staticmethod
    def _normalize_result(
        rule: ValidationRule,
        result: Iterable[ValidationIssue] | ValidationIssue | None,
    ) -> list[ValidationIssue]:
        if result is None:
            return []
        if isinstance(result, ValidationIssue):
            result = [result]
        if not isinstance(result, Iterable):
            raise TypeError(f"Rule {rule.rule_id} returned a non-iterable result")

        issues = list(result)
        if any(not isinstance(issue, ValidationIssue) for issue in issues):
            raise TypeError(f"Rule {rule.rule_id} returned an invalid issue")
        return issues

    @staticmethod
    def _internal_issue(rule: ValidationRule, exc: BaseException, phase: str) -> ValidationIssue:
        return ValidationIssue(
            rule_id=f"{rule.rule_id}.internal",
            severity=Severity.ERROR,
            path="<validator>",
            value=type(exc).__name__,
            expected="validation rule completes successfully",
            source="internal",
            message=f"Rule failed during {phase}: {exc}",
            suggestion="Check the validation rule implementation and its input configuration.",
        )
