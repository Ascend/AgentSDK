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
"""Budgets consumed by FullyAsyncRolloutExecutor and the streaming trainer."""
from aura.trainer.config_validation.access import MISSING, get_config_value
from aura.trainer.config_validation.models import Severity, ValidationIssue
from aura.trainer.config_validation.registry import ValidationRule


def positive(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class FullyAsyncRule(ValidationRule):
    scopes = frozenset({"linkage"})

    def is_enabled(self, context):
        return context.work_mode == "fully_async"

    def issue(self, context, path, value, expected, message, namespace="train_config", severity=Severity.ERROR):
        return ValidationIssue(
            rule_id=self.rule_id, severity=severity, path=f"{namespace}.{path}",
            value="<missing>" if value is MISSING else value, expected=expected,
            source=context.source_for(path, namespace), message=message, suggestion=expected,
        )


class FullyAsyncSamplingRule(FullyAsyncRule):
    rule_id = "linkage.fully_async_sampling"

    def validate(self, context):
        def read(path, default=MISSING):
            return get_config_value(context.train_config, path, default=default)

        mini_path = "actor_rollout_ref.actor.ppo_mini_batch_size"
        mini = read(mini_path)
        if not positive(mini):
            return [self.issue(context, mini_path, mini, "a positive non-boolean integer",
                               "SampleQueue consumption requires a positive PPO mini-batch size.")]
        batches = read("async_training.require_batches")
        trigger = read("async_training.trigger_parameter_sync_step")
        stale = read("async_training.staleness_threshold")
        if not positive(batches) or not positive(trigger):
            return []  # The Aura scalar rules report these errors.
        if isinstance(stale, bool) or not isinstance(stale, (int, float)) or not 0 <= stale <= 1:
            return []
        required = mini * batches  # Queue entries are prompt groups, not individual trajectories.
        try:
            capacity = int(required * (1 + stale) * trigger)
        except (ValueError, OverflowError):
            capacity = 0
        issues = []
        if capacity < required * trigger:
            issues.append(self.issue(
                context, "async_training", {"required_samples": required, "max_required_samples": capacity},
                "a finite queue bound covering required_samples * trigger_parameter_sync_step",
                "The derived backpressure budget cannot reach the next parameter publication.",
            ))
        n = read("actor_rollout_ref.rollout.n")
        cards, nodes = read("trainer.n_gpus_per_node"), read("trainer.nnodes")
        strategy = read("actor_rollout_ref.actor.strategy")
        if isinstance(strategy, str) and strategy in {"fsdp", "fsdp2"} and all(
            positive(value) for value in (n, cards, nodes)
        ):
            sp_path = "actor_rollout_ref.actor.ulysses_sequence_parallel_size"
            sp = read(sp_path, 1)
            if not positive(sp) or (cards * nodes) % sp:
                issues.append(self.issue(context, sp_path, sp, "a positive integer dividing the actor world size",
                                         "FSDP sequence parallelism cannot partition the configured actor world."))
            else:
                actor_dp = cards * nodes // sp
                if (mini * n) % actor_dp or (required * n) % actor_dp:
                    issues.append(self.issue(
                        context, mini_path,
                        {"mini_batch_size": mini, "required_prompt_groups": required, "n": n, "actor_dp": actor_dp},
                        "PPO mini-batch and consumed trajectory batch divisible by FSDP actor data parallelism",
                        "The streaming batch cannot be distributed evenly across actor workers.",
                    ))
        return issues


class FullyAsyncStepBudgetRule(FullyAsyncRule):
    rule_id = "linkage.fully_async_step_budget"

    def validate(self, context):
        def read(path):
            return get_config_value(context.train_config, path)

        issues = []
        total = read("total_train_steps")
        if not positive(total):
            issues.append(self.issue(context, "total_train_steps", total, "a positive non-boolean integer",
                                     "The streaming trainer needs an explicit stopping budget."))
        producer = read("extras.data_loader.train_iters")
        if not positive(producer):
            issues.append(self.issue(context, "extras.data_loader.train_iters", producer,
                                     "a positive non-boolean integer", "The prompt producer budget is invalid."))
        if context.rollout_config is not None:
            rollout_iters = get_config_value(context.rollout_config, "train_iters")
            if not positive(rollout_iters) or (positive(producer) and rollout_iters != producer):
                issues.append(self.issue(context, "train_iters", rollout_iters,
                                         "a positive integer equal to extras.data_loader.train_iters",
                                         "The rollout executor and prompt dispatcher budgets disagree.",
                                         namespace="rollout_config"))
            merged_batches = get_config_value(context.rollout_config, "hybrid_batch_num")
            if not positive(merged_batches):
                issues.append(self.issue(context, "hybrid_batch_num", merged_batches,
                                         "a positive non-boolean integer",
                                         "The streaming rollout must consume at least one prompt batch per round.",
                                         namespace="rollout_config"))
        trainer_steps = read("trainer.total_training_steps")
        if trainer_steps is not MISSING and trainer_steps is not None:
            if not positive(trainer_steps) or (positive(total) and trainer_steps != total):
                issues.append(self.issue(context, "trainer.total_training_steps", trainer_steps,
                                         "a positive integer equal to total_train_steps",
                                         "The optimizer step budget disagrees with the streaming trainer."))
        mini = read("actor_rollout_ref.actor.ppo_mini_batch_size")
        batches = read("async_training.require_batches")
        producer_batch = read("extras.data_loader.global_batch_size")
        if not positive(producer_batch):
            issues.append(self.issue(context, "extras.data_loader.global_batch_size", producer_batch,
                                     "a positive non-boolean integer",
                                     "The prompt producer needs a non-empty batch."))
        if all(positive(value) for value in (total, producer, mini, batches, producer_batch)):
            available, required = producer * producer_batch, total * mini * batches
            if available < required:
                issues.append(self.issue(
                    context, "extras.data_loader.train_iters",
                    {"maximum_prompt_groups": available, "required_prompt_groups": required},
                    "train_iters * global_batch_size >= total_train_steps * ppo_mini_batch_size * require_batches",
                    "Even without filtering, the producer cannot supply enough prompt groups to finish training.",
                ))
        epochs = read("trainer.total_epochs")
        if not positive(epochs):
            issues.append(self.issue(context, "trainer.total_epochs", epochs, "a positive non-boolean integer",
                                     "The declared epoch count is invalid."))
        else:
            issues.append(self.issue(context, "trainer.total_epochs", epochs,
                                     "Use total_train_steps for termination; producer rounds need not equal trainer steps.",
                                     "Fully Async consumes prompt groups from SampleQueue and stops by total_train_steps.",
                                     severity=Severity.INFO))
        return issues
