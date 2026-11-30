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

import logging
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from aura.trainer.config_validation import provenance
from aura.trainer.config_validation import (
    ConfigValidationError, ConfigValidator, ValidationContext, build_default_registry,
)
from aura.trainer.config_validation.sources import AURA_DEFAULT, USER_EXPLICIT, VERL_DEFAULT


TRAIN_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs" / "train"
PRIMARY_CONFIG = TRAIN_CONFIG_ROOT / "verl_train_async_A3_t16_qwen3_4b_math_fsdp.yaml"
VERL_EXAMPLES = sorted(TRAIN_CONFIG_ROOT.glob("verl_train_*.yaml"))
def examples_for_mode(mode):
    return [path for path in VERL_EXAMPLES if
            {instance.executor_kwargs.work_mode for instance in OmegaConf.load(path).train_instances} == {mode}]


ONE_STEP_OFF_EXAMPLES = examples_for_mode("one_step_off")
HYBRID_EXAMPLES = examples_for_mode("hybrid")
FULLY_ASYNC_EXAMPLES = examples_for_mode("fully_async")


def test_example_discovery_covers_every_verl_example():
    assert ONE_STEP_OFF_EXAMPLES and HYBRID_EXAMPLES
    assert FULLY_ASYNC_EXAMPLES
    assert set(VERL_EXAMPLES) == set(ONE_STEP_OFF_EXAMPLES) | set(HYBRID_EXAMPLES) | set(FULLY_ASYNC_EXAMPLES)


@pytest.mark.parametrize("primary_config", FULLY_ASYNC_EXAMPLES, ids=lambda path: path.stem)
def test_fully_async_examples_pass_scalar_and_streaming_budget_rules(tmp_path, primary_config):
    _write_train_wrapper(tmp_path / "example.yaml", _find_verl_config_dir(), primary_config)
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        train_config = compose(config_name="example")
    primary = OmegaConf.load(primary_config)
    primary.verl_conf = train_config
    train_config = primary.verl_conf  # Resolve ${verl_conf.*} against the real outer job.
    # Data paths in shipped examples are deployment placeholders. Validate the
    # complete merged scalar configuration and streaming budgets without I/O.
    context = ValidationContext(train_config=train_config, work_mode="fully_async")
    report = ConfigValidator(build_default_registry()).validate_or_raise(context, scopes={"aura", "verl", "linkage"})
    assert report.valid
    assert "linkage.fully_async_step_budget" in {item.rule_id for item in report.issues}
    for name in ("verl.actor.use_rollout_log_probs", "verl.rollout.calculate_log_probs", "verl.model.use_remove_padding"):
        rule = next(rule for rule in build_default_registry().get_rules({"verl"}) if rule.rule_id == name)
        assert not rule.is_enabled(context)


@pytest.mark.parametrize("primary_config", ONE_STEP_OFF_EXAMPLES, ids=lambda path: path.stem)
def test_all_one_step_off_examples_pass_merged_verl_rules(tmp_path, primary_config):
    _write_train_wrapper(tmp_path / "example.yaml", _find_verl_config_dir(), primary_config)
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        train_config = compose(config_name="example")
    primary = OmegaConf.load(primary_config)
    for instance in primary.train_instances:
        mode = instance.executor_kwargs.work_mode
        context = ValidationContext(train_config=train_config, work_mode=mode)
        # Paths are user-supplied placeholders; exercise all default VERL rules
        # without changing the model, topology, or actor settings in the example.
        validator = ConfigValidator(build_default_registry())
        report = validator.validate(context, scopes={"verl"})
        assert report.valid, [(issue.rule_id, issue.message, issue.value) for issue in report.issues]
        validator.validate_or_raise(context, scopes={"verl"})
        assert mode == "one_step_off"
        assert train_config.actor_rollout_ref.actor.use_rollout_log_probs is True


@pytest.mark.parametrize("primary_config", HYBRID_EXAMPLES, ids=lambda path: path.stem)
def test_hybrid_examples_keep_recomputed_log_probs(tmp_path, primary_config):
    _write_train_wrapper(tmp_path / "example.yaml", _find_verl_config_dir(), primary_config)
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        train_config = compose(config_name="example")
    assert train_config.actor_rollout_ref.actor.use_rollout_log_probs is False
    rule = next(rule for rule in build_default_registry().get_rules({"verl"})
                if rule.rule_id == "verl.actor.use_rollout_log_probs")
    for instance in OmegaConf.load(primary_config).train_instances:
        mode = instance.executor_kwargs.work_mode
        assert mode == "hybrid"
        context = ValidationContext(train_config=train_config, work_mode=mode)
        assert rule.is_enabled(context) is False
        assert ConfigValidator(build_default_registry()).validate_or_raise(context, scopes={"verl"}).valid


@pytest.mark.parametrize("primary_config", [PRIMARY_CONFIG, HYBRID_EXAMPLES[0], FULLY_ASYNC_EXAMPLES[0]],
                         ids=lambda path: path.stem)
def test_real_hydra_provenance_and_startup_infer_math_temperature_notice(tmp_path, caplog, primary_config):
    from aura.trainer.config_validation.startup import validate_preflight_config, validate_startup_config

    primary = OmegaConf.load(primary_config)
    # Exercise an actual inherited temperature, not an explicit equal-valued override.
    primary.verl_conf.actor_rollout_ref.rollout.pop("temperature", None)
    source = tmp_path / "source.yaml"
    OmegaConf.save(primary, source)
    _write_train_wrapper(tmp_path / "example.yaml", _find_verl_config_dir(), source)
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        train_config = compose(config_name="example")
    primary.verl_conf = train_config
    source_maps = provenance.build_hydra_train_source_maps(
        primary, primary_config_path=source, aura_config_dir=TRAIN_CONFIG_ROOT / "verl_conf",
    )
    instance = primary.train_instances[0]
    source_map = source_maps[instance.name]
    assert source_map["train_config.actor_rollout_ref.rollout.temperature"] == VERL_DEFAULT
    with caplog.at_level(logging.WARNING):
        report = validate_startup_config(
            train_config, work_mode=instance.executor_kwargs.work_mode,
            source_map=source_map, scopes={"defaults"}, logger=logging.getLogger(__name__),
        )
    assert "defaults.rollout.temperature" in {issue.rule_id for issue in report.issues}
    notices = [record.getMessage() for record in caplog.records
               if record.levelno == logging.WARNING and "[WARNING] defaults.rollout.temperature:" in record.getMessage()]
    assert len(notices) == 1
    assert "source=verl_default" in notices[0]
    assert "suggestion=Explicitly set rollout temperature for the math or code task." in notices[0]
    if instance.executor_kwargs.work_mode == "hybrid":
        report = validate_preflight_config(train_config, work_mode="hybrid", source_map=source_map)
        assert report.valid
        assert "defaults.rollout.temperature" in {issue.rule_id for issue in report.issues}


@pytest.mark.parametrize("primary_config", ONE_STEP_OFF_EXAMPLES, ids=lambda path: path.stem)
def test_merged_one_step_off_examples_reject_false_rollout_log_probs(tmp_path, primary_config):
    _write_train_wrapper(tmp_path / "example.yaml", _find_verl_config_dir(), primary_config)
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        train_config = compose(
            config_name="example",
            overrides=["actor_rollout_ref.actor.use_rollout_log_probs=false"],
        )
    context = ValidationContext(train_config=train_config, work_mode="one_step_off")
    with pytest.raises(ConfigValidationError) as error:
        ConfigValidator(build_default_registry()).validate_or_raise(context, scopes={"verl"})
    assert [issue.rule_id for issue in error.value.report.issues] == ["verl.actor.use_rollout_log_probs"]


def test_real_hydra_composition_preserves_all_source_layers_and_instances(tmp_path, monkeypatch):
    verl_config_dir = _find_verl_config_dir()
    wrapper_name = "provenance_train"
    _write_train_wrapper(tmp_path / f"{wrapper_name}.yaml", verl_config_dir)
    overrides = (
        "verl_conf.config_validation.show_config_summary=false",
        "verl_conf.actor_rollout_ref.model.path=/home/work/models/Qwen3-4B",
        "verl_conf.extras.data_loader.train_data_path=/home/work/datasets/gsm8k-output",
        "train_instances.0.executor_kwargs.rollout_config.llm_tokenizer_path=/home/work/models/Qwen3-4B",
    )
    train_overrides = [override.removeprefix("verl_conf.") for override in overrides[:3]]

    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        composed_train = compose(config_name=wrapper_name, overrides=train_overrides)

    conf = OmegaConf.load(PRIMARY_CONFIG)
    conf.verl_conf = composed_train
    OmegaConf.update(
        conf,
        "train_instances.0.executor_kwargs.rollout_config.llm_tokenizer_path",
        "/home/work/models/Qwen3-4B",
    )
    copied_instance = OmegaConf.create(OmegaConf.to_container(conf.train_instances[0], resolve=False))
    copied_instance.name = "RL-QWEN3-4B-WITH-MATH-COPY"
    conf.train_instances.append(copied_instance)

    hydra_runtime = SimpleNamespace(
        job=SimpleNamespace(config_name=PRIMARY_CONFIG.stem),
        overrides=SimpleNamespace(task=overrides),
    )
    monkeypatch.setattr(HydraConfig, "get", MagicMock(return_value=hydra_runtime))

    source_maps = provenance.build_current_hydra_train_source_maps(conf)

    original_name = "RL-QWEN3-4B-WITH-MATH"
    copied_name = "RL-QWEN3-4B-WITH-MATH-COPY"
    assert set(source_maps) == {original_name, copied_name}
    assert source_maps[original_name] is not source_maps[copied_name]

    original_sources = source_maps[original_name]
    assert {VERL_DEFAULT, AURA_DEFAULT, USER_EXPLICIT}.issubset(set(original_sources.values()))
    assert original_sources["train_config.config_validation.strict"] == AURA_DEFAULT
    assert original_sources["train_config.config_validation.show_config_summary"] == USER_EXPLICIT
    assert original_sources["train_config.trainer.device"] == USER_EXPLICIT
    assert original_sources["rollout_config.llm_tokenizer_path"] == USER_EXPLICIT
    assert conf.verl_conf.config_validation.show_config_summary is False
    assert conf.verl_conf.actor_rollout_ref.model.path == "/home/work/models/Qwen3-4B"

    copied_sources = source_maps[copied_name]
    assert copied_sources["train_config.config_validation.strict"] == AURA_DEFAULT
    assert copied_sources["train_config.config_validation.show_config_summary"] == USER_EXPLICIT


def test_current_hydra_source_builder_rejects_config_name_path_traversal(monkeypatch):
    hydra_runtime = SimpleNamespace(
        job=SimpleNamespace(config_name="../outside"),
        overrides=SimpleNamespace(task=()),
    )
    build_source_maps = MagicMock(side_effect=AssertionError("outside config must not be loaded"))
    monkeypatch.setattr(HydraConfig, "get", MagicMock(return_value=hydra_runtime))
    monkeypatch.setattr(provenance, "build_hydra_train_source_maps", build_source_maps)

    assert provenance.build_current_hydra_train_source_maps({}) == {}
    build_source_maps.assert_not_called()


def _find_verl_config_dir() -> Path:
    candidates = [Path("/verl/verl/trainer/config")]
    # Collection-time mocks must not hide an installed (possibly editable)
    # package. Discover its files without importing its heavyweight runtime.
    with patch.dict(sys.modules):
        sys.modules.pop("verl", None)
        spec = find_spec("verl")
    if spec is not None and spec.submodule_search_locations:
        candidates.extend(Path(location) / "trainer" / "config" for location in spec.submodule_search_locations)

    for candidate in candidates:
        if (candidate / "ppo_trainer.yaml").is_file():
            return candidate.resolve()
    raise AssertionError("The container must provide verl/trainer/config/ppo_trainer.yaml")


@pytest.mark.parametrize("mock_kind", ["module", "magic_mock"])
def test_verl_config_discovery_ignores_and_restores_module_mocks(tmp_path, monkeypatch, mock_kind):
    package = tmp_path / "verl"
    config_dir = package / "trainer" / "config"
    config_dir.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('verl must not be imported')\n", encoding="utf-8")
    (config_dir / "ppo_trainer.yaml").write_text("trainer: {}\n", encoding="utf-8")
    mocked_verl = ModuleType("verl") if mock_kind == "module" else MagicMock()
    monkeypatch.setitem(sys.modules, "verl", mocked_verl)
    monkeypatch.syspath_prepend(str(tmp_path))
    # Exercise discovery even when the container also has a /verl checkout.
    real_is_file = Path.is_file
    monkeypatch.setattr(
        Path, "is_file",
        lambda path: False if str(path).replace("\\", "/") == "/verl/verl/trainer/config/ppo_trainer.yaml"
        else real_is_file(path),
    )

    assert _find_verl_config_dir() == config_dir.resolve()
    assert sys.modules["verl"] is mocked_verl


def _write_train_wrapper(path: Path, verl_config_dir: Path, primary_config: Path = PRIMARY_CONFIG) -> None:
    primary = OmegaConf.load(primary_config)
    user_train_layer = OmegaConf.to_container(primary.verl_conf, resolve=False)
    wrapper = OmegaConf.create(
        {
            "hydra": {
                "searchpath": [
                    # Hydra strips file:// directly; as_uri() adds an extra
                    # leading slash to Windows drive paths that it cannot open.
                    f"file://{verl_config_dir.resolve().as_posix()}",
                    f"file://{(TRAIN_CONFIG_ROOT / 'verl_conf').resolve().as_posix()}",
                ]
            },
            "defaults": [primary.defaults[0], "_self_"],
            **user_train_layer,
        }
    )
    OmegaConf.save(config=wrapper, f=path)
