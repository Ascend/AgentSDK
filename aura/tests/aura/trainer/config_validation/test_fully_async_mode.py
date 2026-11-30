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
"""Exercise streaming startup guards on CPU before queues or rollout actors exist."""
import ast
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from aura.trainer.config_validation import ConfigValidationError, ValidationContext
from aura.trainer.config_validation.factory import build_default_registry
from aura.trainer.config_validation.validator import ConfigValidator
from aura.trainer.config_validation import startup


ROOT = Path(__file__).resolve().parents[4]
STREAMING_ENTRY = "trainer/train_adapter/verl/fully_async/train_main.py"
SHARED_RUNNER = "trainer/train_adapter/verl/full_async/train_main.py"


def source_function(relative, name, **namespace):
    path = ROOT / "aura" / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(item for item in tree.body if getattr(item, "name", None) == name)
    node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


@pytest.fixture
def configs(tmp_path):
    model, weights = tmp_path / "model", tmp_path / "weights"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "num_attention_heads": 32, "num_key_value_heads": 8,
    }), encoding="utf-8")
    (model / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    data = tmp_path / "train.bin"
    data.write_bytes(b"dataset")
    train = {
        "total_train_steps": 3,
        "async_training": {"require_batches": 2, "trigger_parameter_sync_step": 2,
                           "staleness_threshold": 0.5, "partial_rollout": False, "use_trainer_do_validate": False},
        "actor_rollout_ref": {
            "hybrid_engine": False,
            "model": {"path": str(model), "use_remove_padding": False},
            "actor": {"strategy": "fsdp2", "ppo_mini_batch_size": 4,
                      "ulysses_sequence_parallel_size": 4, "use_rollout_log_probs": False},
            "rollout": {"name": "vllm", "mode": "async", "n": 2, "tensor_model_parallel_size": 4,
                        "data_parallel_size": 2, "temperature": 1.0, "calculate_log_probs": False},
        },
        "trainer": {"device": "npu", "nnodes": 1, "n_gpus_per_node": 8,
                    "total_epochs": 1, "total_training_steps": None, "test_freq": -1, "project_name": "math"},
        "data": {"train_batch_size": 8, "val_files": []},
        "rollout": {"nnodes": 1, "n_gpus_per_node": 8, "n": 2, "total_rollout_steps": 3, "test_freq": 0},
        "extras": {"max_queue_size": 32, "delta": 2, "update_weights_interval": 1, "validate_num_samples": 0,
                   "weight_save_dir": str(weights), "data_loader": {
                       "train_data_path": str(data), "test_data_path": None, "train_iters": 3,
                       "global_batch_size": 8, "dataset_additional_keys": ["labels"],
                   }},
        "algorithm": {"adv_estimator": "grpo"},
    }
    rollout = {"n_samples_per_prompt": 2, "tokenizer_name_or_path": str(model), "llm_tokenizer_path": str(model),
               "dataset_additional_keys": ["labels"], "global_batch_size": 8, "train_tensor_parallel_size": 4,
               "infer_tensor_parallel_size": 2, "infer_expert_parallel_size": 1, "train_iters": 3, "hybrid_batch_num": 1}
    return OmegaConf.create(train), OmegaConf.create(rollout)


def preflight(configs):
    train, rollout = configs
    return startup.validate_preflight_config(train, rollout_config=rollout, work_mode="fully_async")


def test_valid_streaming_config_does_not_force_one_step_off_boolean_values(configs):
    report = preflight(configs)
    assert report.valid
    assert not any(item.rule_id == "linkage.one_step_off_step_budget" for item in report.issues)
    assert "linkage.fully_async_step_budget" in {item.rule_id for item in report.issues}
    train, rollout = configs
    with pytest.raises(ConfigValidationError) as error:
        startup.validate_preflight_config(train, rollout_config=rollout, work_mode="one_step_off")
    assert {"verl.rollout.calculate_log_probs", "verl.actor.use_rollout_log_probs", "verl.model.use_remove_padding"} <= {
        item.rule_id for item in error.value.report.issues
    }


@pytest.mark.parametrize("namespace,path,value,rule_id", [
    ("train", "async_training.require_batches", 0, "aura.async_training.require_batches"),
    ("train", "async_training.require_batches", True, "aura.async_training.require_batches"),
    ("train", "async_training.trigger_parameter_sync_step", 0, "aura.async_training.trigger_parameter_sync_step"),
    ("train", "async_training.staleness_threshold", float("nan"), "aura.async_training.staleness_threshold"),
    ("train", "async_training.staleness_threshold", 2.0, "aura.async_training.staleness_threshold"),
    ("train", "async_training.staleness_threshold", 10 ** 400, "aura.async_training.staleness_threshold"),
    ("train", "actor_rollout_ref.actor.strategy", {}, "verl.actor.strategy"),
    ("train", "actor_rollout_ref.actor.ppo_mini_batch_size", 0, "linkage.fully_async_sampling"),
    ("train", "actor_rollout_ref.actor.ppo_mini_batch_size", True, "linkage.fully_async_sampling"),
    ("train", "actor_rollout_ref.actor.ulysses_sequence_parallel_size", 3, "linkage.fully_async_sampling"),
    ("train", "total_train_steps", 0, "linkage.fully_async_step_budget"),
    ("train", "extras.data_loader.train_iters", 0, "linkage.fully_async_step_budget"),
    ("train", "extras.data_loader.global_batch_size", 0, "linkage.fully_async_step_budget"),
    ("train", "trainer.total_epochs", 0, "linkage.fully_async_step_budget"),
    ("train", "trainer.total_training_steps", 5, "linkage.fully_async_step_budget"),
    ("train", "trainer.device", "cuda", "verl.trainer.device"),
    ("train", "actor_rollout_ref.hybrid_engine", True, "mode.hybrid_engine"),
    ("train", "actor_rollout_ref.rollout.tensor_model_parallel_size", 3, "verl.rollout.tensor_model_parallel_size"),
    ("train", "extras.data_loader.train_data_path", "/missing/fully-async-data", "paths.train_data"),
    ("rollout", "train_iters", 2, "linkage.fully_async_step_budget"),
    ("rollout", "hybrid_batch_num", 0, "linkage.fully_async_step_budget"),
    ("rollout", "hybrid_batch_num", False, "linkage.fully_async_step_budget"),
    ("rollout", "n_samples_per_prompt", 4, "consistency.rollout.n_samples_per_prompt"),
    ("rollout", "infer_tensor_parallel_size", 3, "paths.qwen3_inference_tp"),
])
def test_invalid_streaming_parameters_are_rejected_before_resource_creation(configs, namespace, path, value, rule_id):
    OmegaConf.update(configs[0 if namespace == "train" else 1], path, value, force_add=True)
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    assert rule_id in {item.rule_id for item in error.value.report.issues}
    assert not any(item.rule_id.endswith(".internal") for item in error.value.report.issues)


def test_streaming_producer_rounds_need_not_equal_training_steps(configs):
    train, rollout = configs
    train.actor_rollout_ref.actor.ppo_mini_batch_size = 2
    train.extras.data_loader.train_iters = rollout.train_iters = 2
    # 2 producer rounds * 8 prompts cover 3 trainer steps * (2 mini * 2 batches).
    assert preflight(configs).valid


def test_insufficient_prompt_production_is_rejected(configs):
    train, rollout = configs
    train.extras.data_loader.train_iters = rollout.train_iters = 1
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    issue = next(item for item in error.value.report.issues
                 if isinstance(item.value, dict) and "maximum_prompt_groups" in item.value)
    assert issue.value == {"maximum_prompt_groups": 8, "required_prompt_groups": 24}


@pytest.mark.parametrize("namespace,path", [
    ("train", "extras.data_loader.global_batch_size"),
    ("rollout", "hybrid_batch_num"),
])
def test_invalid_streaming_budget_reports_each_parameter_once(configs, namespace, path):
    OmegaConf.update(configs[0 if namespace == "train" else 1], path, 0)
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    issues = [item for item in error.value.report.issues
              if item.rule_id == "linkage.fully_async_step_budget" and item.path == f"{namespace}_config.{path}"]
    assert len(issues) == 1


def test_streaming_batch_uses_prompt_groups_and_actual_fsdp_data_parallelism(configs):
    train, _ = configs
    train.data.train_batch_size = 3  # Not the streaming trainer's consumed batch size.
    train.actor_rollout_ref.actor.ppo_mini_batch_size = 1
    train.async_training.require_batches = 1
    assert preflight(configs).valid  # 1 prompt * 2 trajectories / (8 cards / SP=4).
    train.actor_rollout_ref.actor.ulysses_sequence_parallel_size = 1
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    assert "linkage.fully_async_sampling" in {item.rule_id for item in error.value.report.issues}


def test_streaming_validation_is_optional_but_supplied_data_is_checked(configs):
    train, _ = configs
    train.rollout.test_freq = 1
    assert preflight(configs).valid  # No test path, with the default sample count of zero.
    train.extras.validate_num_samples = 5
    assert preflight(configs).valid
    train.extras.data_loader.test_data_path = "/missing/validation-prefix"
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    assert "paths.test_data" in {item.rule_id for item in error.value.report.issues}
    train.extras.data_loader.test_data_path = train.extras.data_loader.train_data_path
    # This test reuses a temporary readable file only to exercise path guards,
    # not to define a real experiment's validation dataset.
    assert preflight(configs).valid
    train.extras.validate_num_samples = 0
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    assert "paths.validation_samples" in {item.rule_id for item in error.value.report.issues}


def test_non_strict_streaming_preflight_preserves_parameter_errors(configs):
    train, _ = configs
    train.config_validation = {"strict": False}
    train.async_training.require_batches = 0
    report = preflight(configs)
    assert not report.valid
    assert "aura.async_training.require_batches" in {item.rule_id for item in report.issues}


def test_derived_queue_capacity_overflow_is_an_explicit_parameter_error(configs):
    train, _ = configs
    train.actor_rollout_ref.actor.ppo_mini_batch_size = 10 ** 400
    with pytest.raises(ConfigValidationError) as error:
        preflight(configs)
    issues = error.value.report.issues
    assert "linkage.fully_async_sampling" in {item.rule_id for item in issues}
    assert not any(item.rule_id.endswith(".internal") for item in issues)


@pytest.mark.parametrize("mini,batches,trigger,stale,required,capacity", [
    (4, 2, 1, 0.0, 8, 8), (4, 4, 4, 0.5, 16, 96), (1, 1, 2, 1.0, 1, 4),
])
def test_queue_bounds_match_actual_fully_async_entry(configs, mini, batches, trigger, stale, required, capacity):
    train, _ = configs
    train.actor_rollout_ref.actor.ppo_mini_batch_size = mini
    train.async_training.update(require_batches=batches, trigger_parameter_sync_step=trigger, staleness_threshold=stale)
    compute = source_function(STREAMING_ENTRY, "_compute_sample_bounds")
    assert compute(train, train.async_training) == (required, capacity)
    context = ValidationContext(train_config=train, work_mode="fully_async")
    rule = next(rule for rule in build_default_registry().get_rules({"linkage"})
                if rule.rule_id == "linkage.fully_async_sampling")
    assert not rule.validate(context)


def test_mode_source_map_and_run_id_reach_shared_runner_and_reports(configs, tmp_path):
    train, rollout = configs
    report_path = tmp_path / "validation.json"
    train.config_validation = {"report_path": str(report_path)}
    sources = {"train_config.actor_rollout_ref.rollout.temperature": "verl_default"}
    dispatched = startup.prepare_train_config_for_dispatch(train, sources, "streaming-run", work_mode="fully_async")
    before = OmegaConf.to_container(dispatched)
    prepared = source_function(STREAMING_ENTRY, "_prepare_fully_async_config")(dispatched, rollout)
    assert OmegaConf.to_container(dispatched) == before
    executor = source_function("trainer/train_executor.py", "_validate_train_executor_config", logger=Mock())
    executor(train, rollout, "fully_async", sources, "streaming-run")
    source_function(SHARED_RUNNER, "_validate_fully_async_config", logger=Mock())(prepared)
    for key in (startup.SOURCE_MAP_TRANSPORT_KEY, startup.REPORT_RUN_ID_TRANSPORT_KEY, startup.WORK_MODE_TRANSPORT_KEY):
        assert key not in prepared
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["valid"]
    assert payload["run_id"] == "streaming-run"
    assert payload["stages"] == ["train_executor", "fully_async_task_runner"]
    assert payload["config"]["work_mode"] == "fully_async"
    assert "defaults.rollout.temperature" in {item["rule_id"] for item in payload["issues"]}
    assert not any(item["rule_id"] == "linkage.one_step_off_step_budget" for item in payload["issues"])


def test_direct_entry_invalid_config_fails_before_importing_or_creating_queues(configs):
    train, rollout = configs
    train.async_training.require_batches = 0
    prepare = source_function(STREAMING_ENTRY, "_prepare_fully_async_config")
    entry = source_function(STREAMING_ENTRY, "start_train", _prepare_fully_async_config=prepare)
    with pytest.raises(ConfigValidationError) as error:
        entry("fully_async", train, rollout, "agent", "infer")
    assert "aura.async_training.require_batches" in {item.rule_id for item in error.value.report.issues}


@pytest.mark.parametrize("mode", ["hybrid", "one_step_off", "invalid"])
def test_direct_streaming_entry_rejects_wrong_route(mode):
    entry = source_function(STREAMING_ENTRY, "start_train")
    with pytest.raises(ValueError, match="fully_async work_mode"):
        entry(mode, {}, {}, "agent", "infer")


@pytest.mark.parametrize("mode", ["one_step_off", "hybrid", "fully_async"])
@pytest.mark.parametrize("as_omegaconf", [True, False])
def test_mode_transport_is_copied_and_consumed(mode, as_omegaconf):
    original = {"trainer": {"project_name": "math"}}
    config = OmegaConf.create(original) if as_omegaconf else deepcopy(original)
    dispatched = startup.prepare_train_config_for_dispatch(config, {}, work_mode=mode)
    assert dispatched is not config
    assert startup.take_dispatched_work_mode(dispatched, default="one_step_off") == mode
    assert startup.WORK_MODE_TRANSPORT_KEY not in dispatched
    assert startup.WORK_MODE_TRANSPORT_KEY not in config


@pytest.mark.parametrize("mode", [False, [], "invalid"])
def test_invalid_mode_transport_is_rejected(mode):
    with pytest.raises(ValueError, match="work_mode"):
        startup.prepare_train_config_for_dispatch({}, {}, work_mode=mode)


def test_shared_runner_rejects_hybrid_transport_before_validation():
    config = startup.prepare_train_config_for_dispatch({}, {}, work_mode="hybrid")
    with pytest.raises(ValueError, match="separated TaskRunner"):
        source_function(SHARED_RUNNER, "_validate_fully_async_config", logger=Mock())(config)


@pytest.mark.parametrize("mode", ["one_step_off", "hybrid"])
def test_legacy_runner_without_mode_transport_keeps_its_default(mode):
    config = {"trainer": {"project_name": "math"}}
    assert startup.take_dispatched_work_mode(config, default=mode) == mode
    assert startup.WORK_MODE_TRANSPORT_KEY not in config
