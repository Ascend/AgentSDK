"""Execute repository method bodies on CPU; mock only accelerator/Ray work."""
import ast
import asyncio
import copy
import os
import socket
import threading
from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf

from aura.trainer.config_validation import startup


SOURCE = Path(__file__).resolve().parents[4] / "aura"
EXECUTOR = "trainer/train_executor.py"
RUNNER = "trainer/train_adapter/verl/full_async/train_main.py"
HYBRID_RUNNER = "trainer/train_adapter/verl/hybrid/train_main.py"
STREAMING_ENTRY = "trainer/train_adapter/verl/fully_async/train_main.py"
TRAINER = "trainer/train_adapter/verl/full_async/full_async_trainer.py"


def load_body(relative, name, methods=None, **namespace):
    tree = ast.parse((SOURCE / relative).read_text(encoding="utf-8"))
    node = copy.deepcopy(next(item for item in tree.body if getattr(item, "name", None) == name))
    node.decorator_list = []
    if methods is not None:
        node.bases = [ast.Name(id="Base", ctx=ast.Load())]
        node.keywords = []
        node.body = [item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and item.name in methods]
        assert {item.name for item in node.body} == set(methods)
        for item in node.body:
            item.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
                        names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    namespace.setdefault("Base", type("Base", (), {"__init__": lambda self, *a, **kw: None}))
    exec(compile(ast.fix_missing_locations(module), str(SOURCE / relative), "exec"), namespace)
    return namespace[name]


def test_production_validation_calls_are_confined_to_startup_owners():
    watched = {"validate_preflight_config", "validate_startup_config", "validate_pre_ray_train_configs",
               "_validate_train_executor_config", "_validate_fully_async_config", "_validate_hybrid_config",
               "_prepare_fully_async_config", "ConfigValidator"}
    calls = Counter()

    class Visitor(ast.NodeVisitor):
        def __init__(self, relative, aliases):
            self.relative, self.aliases, self.owners = relative, aliases, []

        def visit_ClassDef(self, node):
            self.owners.append(node.name)
            self.generic_visit(node)
            self.owners.pop()

        def visit_FunctionDef(self, node):
            self.owners.append(node.name)
            self.generic_visit(node)
            self.owners.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            name = (node.func.id if isinstance(node.func, ast.Name)
                    else node.func.attr if isinstance(node.func, ast.Attribute) else None)
            name = self.aliases.get(name, name)
            if name in watched:
                calls[(self.relative, ".".join(self.owners), name)] += 1
            self.generic_visit(node)

    for path in SOURCE.rglob("*.py"):
        relative = path.relative_to(SOURCE).as_posix()
        if relative.startswith("trainer/config_validation/"):
            continue  # Framework internals, not training/rollout entry points.
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = {alias.asname or alias.name: alias.name for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) for alias in node.names}
        Visitor(relative, aliases).visit(tree)
    assert calls == Counter({
        ("start.py", "main", "validate_pre_ray_train_configs"): 1,
        ("start.py", "validate_pre_ray_train_configs", "validate_preflight_config"): 1,
        (EXECUTOR, "_validate_train_executor_config", "validate_startup_config"): 1,
        (EXECUTOR, "TrainExecutor.__init__", "_validate_train_executor_config"): 1,
        (RUNNER, "_validate_fully_async_config", "validate_startup_config"): 1,
        (RUNNER, "FullyAsyncTaskRunner._initialize_components", "_validate_fully_async_config"): 1,
        (HYBRID_RUNNER, "_validate_hybrid_config", "validate_startup_config"): 1,
        (HYBRID_RUNNER, "HybridTaskRunner.run", "_validate_hybrid_config"): 1,
        (STREAMING_ENTRY, "start_train", "_prepare_fully_async_config"): 1,
        (STREAMING_ENTRY, "_prepare_fully_async_config", "validate_preflight_config"): 1,
    })


@pytest.mark.parametrize("instances", [1, 2])
@pytest.mark.parametrize("mode", ["one_step_off", "hybrid", "fully_async"])
def test_preflight_once_per_eligible_training_instance(monkeypatch, instances, mode):
    validate = Mock()
    monkeypatch.setattr(startup, "validate_preflight_config", validate)
    entry = load_body("start.py", "validate_pre_ray_train_configs", Mapping=Mapping)
    jobs = [{"name": str(index), "executor_kwargs": {
        "train_engine": "verl", "work_mode": mode, "train_config": {}, "rollout_config": {},
    }} for index in range(instances)]
    jobs.append({"name": "other", "executor_kwargs": {"train_engine": "verl", "work_mode": "dummy_train"}})
    entry({"train_instances": jobs}, {})
    assert validate.call_count == instances


@pytest.mark.parametrize("mode", ["one_step_off", "hybrid", "fully_async"])
def test_executor_validates_once_per_instance_not_on_fit(monkeypatch, mode):
    validate = Mock()
    monkeypatch.setattr(startup, "new_validation_run_id", lambda: "cpu-run")
    cls = load_body(EXECUTOR, "TrainExecutor", {"__init__", "fit"},
                    OmegaConf=OmegaConf, logger=Mock(), _validate_train_executor_config=validate)
    for expected_count in (1, 2):
        executor = cls(mode, "verl", {}, {}, "agent", "infer")
        assert validate.call_count == expected_count
        executor._run_train_and_rollout = AsyncMock()
        for _ in range(3):
            asyncio.run(executor.fit())
        assert executor._run_train_and_rollout.await_count == 3
        assert validate.call_count == expected_count


def test_runner_validation_failure_precedes_heavy_initialization():
    validate = Mock(side_effect=RuntimeError("invalid startup config"))
    tokenizer = Mock()
    cls = load_body(RUNNER, "FullyAsyncTaskRunner", {"__init__", "_initialize_components"},
                    threading=threading, os=os, socket=socket, OmegaConf=Mock(), logger=Mock(),
                    pprint=Mock(), hf_tokenizer=tokenizer, _validate_fully_async_config=validate)
    with pytest.raises(RuntimeError, match="invalid startup config"):
        cls()._initialize_components({})
    validate.assert_called_once()
    tokenizer.assert_not_called()


def test_hybrid_runner_validation_failure_precedes_worker_initialization():
    validate = Mock(side_effect=RuntimeError("invalid hybrid config"))
    cls = load_body(HYBRID_RUNNER, "HybridTaskRunner", {"run"}, _validate_hybrid_config=validate)
    runner = cls()
    runner.add_actor_rollout_worker = Mock()
    with pytest.raises(RuntimeError, match="invalid hybrid config"):
        runner.run({})
    validate.assert_called_once_with({})
    runner.add_actor_rollout_worker.assert_not_called()


@pytest.mark.parametrize("mode,scopes", [
    ("one_step_off", startup.TRAIN_EXECUTOR_SCOPES),
    ("hybrid", startup.HYBRID_TRAIN_EXECUTOR_SCOPES),
    ("fully_async", startup.TRAIN_EXECUTOR_SCOPES),
])
def test_executor_selects_mode_specific_startup_scopes(mode, scopes, monkeypatch):
    validate = Mock()
    monkeypatch.setattr(startup, "validate_startup_config", validate)
    logger = Mock()
    helper = load_body(EXECUTOR, "_validate_train_executor_config", logger=logger)
    helper({}, {}, mode, {}, "run-1")
    validate.assert_called_once_with({}, rollout_config={}, work_mode=mode, scopes=scopes,
                                     source_map={}, logger=logger, stage=startup.TRAIN_EXECUTOR_STAGE,
                                     run_id="run-1")


@pytest.mark.parametrize("relative,helper,mode,scopes,stage", [
    (RUNNER, "_validate_fully_async_config", "one_step_off", startup.FULLY_ASYNC_TASK_RUNNER_SCOPES,
     startup.FULLY_ASYNC_TASK_RUNNER_STAGE),
    (HYBRID_RUNNER, "_validate_hybrid_config", "hybrid", startup.HYBRID_TASK_RUNNER_SCOPES,
     startup.HYBRID_TASK_RUNNER_STAGE),
    (RUNNER, "_validate_fully_async_config", "fully_async", startup.FULLY_ASYNC_TASK_RUNNER_SCOPES,
     startup.FULLY_ASYNC_TASK_RUNNER_STAGE),
])
def test_runner_validation_consumes_transport_metadata(relative, helper, mode, scopes, stage, monkeypatch):
    validate = Mock()
    monkeypatch.setattr(startup, "validate_startup_config", validate)
    source_map = {"train_config.trainer.device": "user_explicit"}
    config = startup.prepare_train_config_for_dispatch(
        {"trainer": {"project_name": "math"}}, source_map, "run-1", work_mode=mode,
    )
    logger = Mock()
    load_body(relative, helper, logger=logger)(config)
    validate.assert_called_once_with(config, work_mode=mode, scopes=scopes, source_map=source_map,
                                     logger=logger, stage=stage, run_id="run-1")
    assert startup.SOURCE_MAP_TRANSPORT_KEY not in config
    assert startup.REPORT_RUN_ID_TRANSPORT_KEY not in config
    assert startup.WORK_MODE_TRANSPORT_KEY not in config


@pytest.mark.parametrize("boundary,mode", [
    ("pre_ray", "one_step_off"), ("pre_ray", "hybrid"),
    ("executor", "one_step_off"), ("executor", "hybrid"),
    ("runner", "one_step_off"), ("runner", "hybrid"),
    ("pre_ray", "fully_async"), ("executor", "fully_async"), ("runner", "fully_async"),
])
@pytest.mark.parametrize("field,name,expected_task", [
    ("project_name", "qwen3_math", "math"),
    ("experiment_name", "CODE_eval", "code"),
    ("project_name", "general_chat", None),
    ("experiment_name", "encoder_decode", None),
])
def test_real_startup_boundaries_infer_task_metadata_without_manual_input(
    boundary, mode, field, name, expected_task, monkeypatch,
):
    from aura.trainer.config_validation import ConfigValidator, build_default_registry

    monkeypatch.delenv("WORK_MODE", raising=False)
    monkeypatch.delenv("RL_TRAIN_BACKEND", raising=False)
    validator = Mock()
    validator.validate.return_value = Mock(has_errors=False)
    monkeypatch.setattr(startup, "ConfigValidator", Mock(return_value=validator))
    config = OmegaConf.create({
        "trainer": {field: name},
        "actor_rollout_ref": {
            "hybrid_engine": mode == "hybrid",
            "rollout": {"temperature": 1.0},
        },
    })
    source_map = {"train_config.actor_rollout_ref.rollout.temperature": "verl_default"}

    if boundary == "pre_ray":
        entry = load_body("start.py", "validate_pre_ray_train_configs", Mapping=Mapping)
        entry({"train_instances": [{"name": "train", "executor_kwargs": {
            "train_engine": "verl", "work_mode": mode,
            "train_config": config, "rollout_config": {},
        }}]}, {"train": source_map})
        validator.validate.assert_called_once()
        context = validator.validate.call_args.args[0]
    else:
        if boundary == "executor":
            helper = load_body(EXECUTOR, "_validate_train_executor_config", logger=Mock())
            helper(config, {}, mode, source_map, "task-metadata-run")
        else:
            relative, helper_name = (
                (RUNNER, "_validate_fully_async_config") if mode != "hybrid"
                else (HYBRID_RUNNER, "_validate_hybrid_config")
            )
            config = startup.prepare_train_config_for_dispatch(
                config, source_map, "task-metadata-run", work_mode=mode,
            )
            load_body(relative, helper_name, logger=Mock())(config)
        validator.execute.assert_called_once()
        context = validator.execute.call_args.args[0]

    assert context.metadata == ({"task_type": expected_task} if expected_task else {})
    assert context.source_map == source_map
    # Check the inferred context against the real notice rules. Each boundary's
    # own scopes are tested separately; not every stage emits default notices.
    report = ConfigValidator(build_default_registry()).validate(context, scopes={"defaults"})
    notices = {issue.rule_id for issue in report.issues}
    assert ("defaults.rollout.temperature" in notices) == (expected_task is not None)
    assert report.has_errors is False


def test_runner_polling_does_not_repeat_startup_validation():
    validate = Mock()
    ray = Mock()
    cls = load_body(RUNNER, "FullyAsyncTaskRunner", {"__init__", "run", "_run_training_loop",
                    "_drain_futures", "_handle_completed_future", "_cancel_all"},
                    threading=threading, ray=ray, logger=Mock())
    runner = cls()
    trainer = Mock()
    future = object()
    trainer.fit.remote.return_value = future

    def initialize(config):
        validate(config)  # Startup boundary; heavyweight initialization is mocked.
        runner.components["trainer"] = trainer

    runner._initialize_components = Mock(side_effect=initialize)
    polls = []

    def wait(futures, **kwargs):
        polls.append(validate.call_count)
        return ([], futures) if len(polls) < 6 else ([future], [])

    ray.wait.side_effect = wait
    runner.run({})
    runner._initialize_components.assert_called_once_with({})
    validate.assert_called_once_with({})
    trainer.fit.remote.assert_called_once()
    assert polls == [1] * 6


@pytest.mark.parametrize("steps", [1, 3, 20])
@pytest.mark.parametrize("mode", ["one_step_off", "fully_async"])
def test_real_trainer_loop_has_zero_configuration_validation_calls(monkeypatch, steps, mode):
    from aura.trainer.config_validation import ConfigValidator
    guards = []
    for owner, name in ((startup, "validate_startup_config"), (startup, "validate_preflight_config"),
                        (ConfigValidator, "validate"), (ConfigValidator, "execute")):
        guard = Mock(side_effect=AssertionError("Configuration validation reached the training loop"))
        monkeypatch.setattr(owner, name, guard)
        guards.append(guard)
    stop = type("TrainingStopException", (Exception,), {})
    cls = load_body(TRAINER, "FullyAsyncTrainer", {"fit", "fit_step", "prepare_training"}, logger=Mock(),
                    marked_timer=lambda *a, **kw: nullcontext(), TrainingStopException=stop)
    trainer = cls()
    trainer.global_steps = trainer.epoch = trainer.current_param_version = 0
    trainer.total_train_steps = steps
    trainer.local_trigger_step = 1
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(test_freq=-1))
    trainer.progress_bar, trainer.controller = Mock(), Mock()
    trainer._checkpoint_loaded = False
    trainer.load_checkpoint = Mock()
    trainer._uses_streaming = Mock(return_value=False)
    trainer._maybe_sync_final_weights = AsyncMock()
    trainer._shutdown_sample_queue = Mock()
    trainer._replay_session = None  # The test bypasses the trainer constructor.
    trainer.sample_queue = Mock() if mode == "fully_async" else None
    batch, completed = object(), []

    async def generate():
        await asyncio.sleep(0)  # Allow wait_for to catch a non-terminating loop.
        return batch

    trainer._fit_generate = generate
    for name in ("_fit_compute_reward", "_fit_compute_log_prob", "_fit_compute_ref_log_prob",
                 "_fit_compute_critic", "_fit_compute_advantage", "_fit_update_critic", "_fit_update_actor"):
        setattr(trainer, name, Mock(return_value=batch))
    for name in ("_fit_start_profile", "_fit_update_local_step", "_fit_dump_data", "_fit_save_checkpoint",
                 "_fit_stop_profile", "_fit_torch_memory"):
        setattr(trainer, name, Mock())
    trainer._fit_update_weights, trainer._fit_validate = AsyncMock(), AsyncMock()
    trainer._fit_collect_metrics = Mock(side_effect=lambda _: completed.append(trainer.metrics["training/global_step"]))
    trainer._fit_postprocess_step = lambda: setattr(trainer, "global_steps", trainer.global_steps + 1)

    async def run():
        await asyncio.wait_for(trainer.fit(), timeout=2)

    asyncio.run(run())
    assert completed == list(range(1, steps + 1))
    trainer.controller.finish_training.assert_called_once()
    trainer.progress_bar.close.assert_called_once()
    for guard in guards:
        guard.assert_not_called()
