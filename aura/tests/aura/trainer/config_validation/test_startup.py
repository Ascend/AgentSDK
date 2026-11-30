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
import logging
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from aura.trainer.config_validation import startup
from aura.trainer.config_validation.context import ValidationOptions
from aura.trainer.config_validation.models import ConfigValidationError


def test_startup_stages_are_disjoint_and_cover_all_built_in_rule_scopes():
    assert startup.TRAIN_EXECUTOR_SCOPES.isdisjoint(startup.FULLY_ASYNC_TASK_RUNNER_SCOPES)
    assert startup.TRAIN_EXECUTOR_SCOPES | startup.FULLY_ASYNC_TASK_RUNNER_SCOPES == {
        "aura",
        "verl",
        "consistency",
        "paths",
        "linkage",
        "defaults",
        "mode",
    }
    assert startup.PRE_RAY_SCOPES == {
        "aura",
        "verl",
        "consistency",
        "paths",
        "linkage",
        "defaults",
        "mode",
    }


def test_strict_preflight_rejects_mismatch_before_resource_initialization(tmp_path):
    train_config, rollout_config = _consistent_configs(strict=True, tmp_path=tmp_path)
    rollout_config["n_samples_per_prompt"] = 4

    with pytest.raises(ConfigValidationError) as exc_info:
        startup.validate_preflight_config(
            train_config,
            rollout_config=rollout_config,
            work_mode="one_step_off",
        )

    assert "consistency.rollout.n_samples_per_prompt" in {
        issue.rule_id for issue in exc_info.value.report.issues
    }


def test_non_strict_preflight_returns_errors_without_stopping_startup(tmp_path):
    train_config, rollout_config = _consistent_configs(strict=False, tmp_path=tmp_path)
    rollout_config["n_samples_per_prompt"] = 4

    report = startup.validate_preflight_config(
        train_config,
        rollout_config=rollout_config,
        work_mode="one_step_off",
    )

    assert report.has_errors is True
    assert report.stages == ()
    assert report.run_id is None


def _hybrid_config():
    return {
        "trainer": {"device": "npu", "nnodes": 1, "n_gpus_per_node": 8,
                    "project_name": "qwen3_math"},
        "actor_rollout_ref": {
            "model": {"use_remove_padding": True},
            "actor": {"strategy": "fsdp2", "use_rollout_log_probs": False},
            "rollout": {"name": "vllm", "mode": "sync", "calculate_log_probs": False,
                        "tensor_model_parallel_size": 4, "n": 8, "temperature": 1.0},
        },
        "data": {"train_batch_size": 8},
    }


def test_hybrid_preflight_emits_default_notices_and_does_not_require_one_step_off_fields():
    config = _hybrid_config()
    report = startup.validate_preflight_config(
        config, work_mode="hybrid",
        source_map={"train_config.actor_rollout_ref.rollout.temperature": "verl_default"},
    )
    assert report.valid
    assert report.scopes == tuple(sorted(startup.HYBRID_PRE_RAY_SCOPES))
    assert [issue.rule_id for issue in report.issues] == ["defaults.rollout.temperature"]
    assert startup.HYBRID_TRAIN_EXECUTOR_SCOPES.isdisjoint(startup.HYBRID_TASK_RUNNER_SCOPES)


def test_hybrid_preflight_strictly_rejects_invalid_common_parameters():
    config = _hybrid_config()
    config["trainer"]["device"] = "cuda"
    with pytest.raises(ConfigValidationError) as error:
        startup.validate_preflight_config(config, work_mode="hybrid")
    assert [issue.rule_id for issue in error.value.report.issues] == ["verl.trainer.device"]


@pytest.mark.parametrize("work_mode", ["hybrid", "one_step_off", "fully_async"])
@pytest.mark.parametrize("strict", [True, False])
def test_preflight_errors_emit_details_and_json_before_enforcing_strict(tmp_path, caplog, work_mode, strict):
    config = _hybrid_config()
    config["trainer"]["device"] = "cuda"
    path = tmp_path / "validation.json"
    config["config_validation"] = {
        "strict": strict, "report_path": str(path), "show_config_summary": False,
    }
    kwargs = {"work_mode": work_mode, "source_map": {"train_config.trainer.device": "user_explicit"}}
    with caplog.at_level(logging.INFO):
        if strict:
            with pytest.raises(ConfigValidationError) as error:
                startup.validate_preflight_config(config, **kwargs)
            report = error.value.report
        else:
            report = startup.validate_preflight_config(config, **kwargs)
    assert json.loads(path.read_text(encoding="utf-8")) == report.to_dict()
    issue = next(item for item in report.issues if item.rule_id == "verl.trainer.device")
    assert issue.suggestion
    for detail in (issue.rule_id, f"path={issue.path}", "current='cuda'",
                   f"expected={issue.expected}", "source=user_explicit", f"suggestion={issue.suggestion}"):
        assert detail in caplog.text
    assert "Aura resolved configuration summary" not in caplog.text


def test_preflight_errors_are_logged_without_json_export(caplog, monkeypatch):
    config = _hybrid_config()
    config["trainer"]["device"] = "cuda"
    writer = MagicMock()
    monkeypatch.setattr(startup, "write_json_report", writer)
    with caplog.at_level(logging.ERROR), pytest.raises(ConfigValidationError):
        startup.validate_preflight_config(config, work_mode="hybrid")
    assert "verl.trainer.device" in caplog.text
    assert "suggestion=" in caplog.text
    writer.assert_not_called()


def test_successful_preflight_leaves_reporting_to_later_stages(tmp_path, caplog):
    config = _hybrid_config()
    path = tmp_path / "validation.json"
    path.write_text("existing report", encoding="utf-8")
    config["config_validation"] = {"report_path": str(path)}
    with caplog.at_level(logging.INFO):
        report = startup.validate_preflight_config(
            config, work_mode="hybrid",
            source_map={"train_config.actor_rollout_ref.rollout.temperature": "verl_default"},
        )
    assert report.valid and report.warning_count == 1
    assert path.read_text(encoding="utf-8") == "existing report"
    assert not caplog.records


def test_preflight_json_write_failure_preserves_parameter_error(tmp_path, caplog, monkeypatch):
    config = _hybrid_config()
    config["trainer"]["device"] = "cuda"
    path = tmp_path / "validation.json"
    config["config_validation"] = {"report_path": str(path)}
    writer = MagicMock(side_effect=PermissionError("read-only storage"))
    monkeypatch.setattr(startup, "write_json_report", writer)
    with caplog.at_level(logging.ERROR), pytest.raises(ConfigValidationError) as error:
        startup.validate_preflight_config(config, work_mode="hybrid")
    assert error.value.report.issues[0].rule_id == "verl.trainer.device"
    assert "read-only storage" in caplog.text
    assert str(path) in caplog.text
    assert "suggestion=" in caplog.text


def test_startup_entry_builds_context_and_executes_selected_scopes(monkeypatch):
    registry = MagicMock(name="registry")
    report = MagicMock(name="report")
    validator = MagicMock(name="validator")
    validator.execute.return_value = report
    validator_factory = MagicMock(return_value=validator)
    logger = MagicMock(name="logger")
    train_config = {"config_validation": {"strict": False}}
    rollout_config = {"n_samples_per_prompt": 4}

    monkeypatch.setattr(startup, "build_default_registry", MagicMock(return_value=registry))
    monkeypatch.setattr(startup, "ConfigValidator", validator_factory)

    result = startup.validate_startup_config(
        train_config,
        rollout_config=rollout_config,
        work_mode="one_step_off",
        scopes=frozenset({"paths", "consistency"}),
        source_map={"train_config.trainer.device": "user_explicit"},
        metadata={"task_type": "math"},
        logger=logger,
    )

    assert result is report
    validator_factory.assert_called_once_with(registry)
    context = validator.execute.call_args.args[0]
    assert context.train_config is train_config
    assert context.rollout_config is rollout_config
    assert context.work_mode == "one_step_off"
    assert context.options == ValidationOptions(strict=False)
    assert context.source_map == {"train_config.trainer.device": "user_explicit"}
    assert context.metadata == {"task_type": "math"}
    validator.execute.assert_called_once_with(
        context,
        scopes={"paths", "consistency"},
        logger=logger,
    )


def test_explicit_options_bypass_yaml_option_loading(monkeypatch):
    validator = MagicMock()
    monkeypatch.setattr(startup, "build_default_registry", MagicMock())
    monkeypatch.setattr(startup, "ConfigValidator", MagicMock(return_value=validator))
    load_options = MagicMock(side_effect=AssertionError("YAML options must not be loaded"))
    monkeypatch.setattr(startup, "load_validation_options", load_options)
    options = ValidationOptions(strict=False, show_config_summary=False)

    startup.validate_startup_config({}, scopes={"aura"}, options=options)

    assert validator.execute.call_args.args[0].options is options
    load_options.assert_not_called()


def test_startup_stage_generates_and_forwards_run_id(monkeypatch):
    validator = MagicMock()
    monkeypatch.setattr(startup, "build_default_registry", MagicMock())
    monkeypatch.setattr(startup, "ConfigValidator", MagicMock(return_value=validator))
    monkeypatch.setattr(startup, "new_validation_run_id", MagicMock(return_value="generated-run"))

    startup.validate_startup_config(
        {},
        scopes={"aura"},
        stage=startup.FULLY_ASYNC_TASK_RUNNER_STAGE,
    )

    context = validator.execute.call_args.args[0]
    validator.execute.assert_called_once_with(
        context,
        scopes={"aura"},
        logger=None,
        stage=startup.FULLY_ASYNC_TASK_RUNNER_STAGE,
        run_id="generated-run",
    )


@pytest.mark.parametrize("scopes", [set(), "aura", {""}, {"aura", 1}])
def test_startup_entry_rejects_invalid_scopes(scopes):
    with pytest.raises((TypeError, ValueError), match="scopes"):
        startup.validate_startup_config({}, scopes=scopes)


@pytest.mark.parametrize("as_omegaconf", [False, True])
def test_source_map_transport_uses_a_copy_and_is_removed_before_validation(as_omegaconf):
    original = {"trainer": {"device": "npu"}}
    train_config = OmegaConf.create(original) if as_omegaconf else original
    source_map = {"train_config.trainer.device": "user_explicit"}

    dispatched = startup.prepare_train_config_for_dispatch(train_config, source_map, "run-1")

    assert dispatched is not train_config
    assert startup.SOURCE_MAP_TRANSPORT_KEY not in train_config
    assert startup.REPORT_RUN_ID_TRANSPORT_KEY not in train_config
    assert startup.take_dispatched_source_map(dispatched) == source_map
    assert startup.take_dispatched_report_run_id(dispatched) == "run-1"
    assert startup.SOURCE_MAP_TRANSPORT_KEY not in dispatched
    assert startup.REPORT_RUN_ID_TRANSPORT_KEY not in dispatched


def test_empty_source_map_does_not_copy_or_decorate_train_config():
    train_config = {"trainer": {"device": "npu"}}

    assert startup.prepare_train_config_for_dispatch(train_config, {}) is train_config
    assert startup.take_dispatched_source_map(train_config) == {}
    assert startup.take_dispatched_report_run_id(train_config) is None


def test_report_run_id_is_transported_without_a_source_map():
    train_config = {"trainer": {"device": "npu"}}

    dispatched = startup.prepare_train_config_for_dispatch(train_config, {}, "run-1")

    assert dispatched is not train_config
    assert startup.take_dispatched_source_map(dispatched) == {}
    assert startup.take_dispatched_report_run_id(dispatched) == "run-1"
    assert dispatched == train_config


@pytest.mark.parametrize("run_id", ["", "   ", 1])
def test_invalid_report_run_id_is_rejected(run_id):
    with pytest.raises((TypeError, ValueError), match="report_run_id"):
        startup.prepare_train_config_for_dispatch({}, {}, run_id)


def _consistent_configs(strict, tmp_path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text("{}", encoding="utf-8")
    (model_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    train_data_path = tmp_path / "train-data"
    train_data_path.mkdir()
    (train_data_path / "data.jsonl").write_text('{"prompt": "1+1"}\n', encoding="utf-8")

    weight_save_dir = tmp_path / "weights"

    train_config = {
        "config_validation": {
            "strict": strict,
            "show_config_summary": False,
            "show_default_warnings": False,
        },
        "actor_rollout_ref": {
            "model": {"path": str(model_path)},
            "rollout": {"n": 8, "tensor_model_parallel_size": 8},
        },
        "trainer": {"nnodes": 1, "n_gpus_per_node": 8},
        "rollout": {"n": 8, "nnodes": 1, "n_gpus_per_node": 8, "test_freq": 0},
        "extras": {
            "data_loader": {
                "train_data_path": str(train_data_path),
                "dataset_additional_keys": ["labels"],
                "global_batch_size": 16,
            },
            "weight_save_dir": str(weight_save_dir),
        },
    }
    rollout_config = {
        "n_samples_per_prompt": 8,
        "tokenizer_name_or_path": str(model_path),
        "llm_tokenizer_path": str(model_path),
        "dataset_additional_keys": ["labels"],
        "global_batch_size": 16,
        "train_tensor_parallel_size": 8,
    }
    return train_config, rollout_config


@pytest.mark.parametrize("as_omegaconf", [False, True])
@pytest.mark.parametrize("consumer,key,value,error", [
    (startup.take_dispatched_source_map, startup.SOURCE_MAP_TRANSPORT_KEY, None, TypeError),
    (startup.take_dispatched_source_map, startup.SOURCE_MAP_TRANSPORT_KEY, {"path": False}, ValueError),
    (startup.take_dispatched_report_run_id, startup.REPORT_RUN_ID_TRANSPORT_KEY, False, TypeError),
    (startup.take_dispatched_report_run_id, startup.REPORT_RUN_ID_TRANSPORT_KEY, " ", ValueError),
    (lambda config: startup.take_dispatched_work_mode(config, "hybrid"),
     startup.WORK_MODE_TRANSPORT_KEY, "invalid", ValueError),
])
def test_invalid_dispatched_metadata_is_preserved(as_omegaconf, consumer, key, value, error):
    config = {key: value, "trainer": {"device": "npu"}}
    if as_omegaconf:
        config = OmegaConf.create(config)
        OmegaConf.set_struct(config, True)
    with pytest.raises(error):
        consumer(config)
    assert config == {key: value, "trainer": {"device": "npu"}}


@pytest.mark.parametrize("as_omegaconf", [False, True])
def test_consuming_metadata_preserves_other_fields_and_supports_struct_config(as_omegaconf):
    config = {
        startup.SOURCE_MAP_TRANSPORT_KEY: {"train_config.trainer.device": "user_explicit"},
        startup.REPORT_RUN_ID_TRANSPORT_KEY: "run-1",
        startup.WORK_MODE_TRANSPORT_KEY: "fully_async",
        "trainer": {"device": "npu"},
    }
    if as_omegaconf:
        config = OmegaConf.create(config)
        OmegaConf.set_struct(config, True)
    assert startup.take_dispatched_source_map(config) == {"train_config.trainer.device": "user_explicit"}
    assert startup.take_dispatched_report_run_id(config) == "run-1"
    assert startup.take_dispatched_work_mode(config, "one_step_off") == "fully_async"
    assert config == {"trainer": {"device": "npu"}}
