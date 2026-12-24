# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Actual worker methods with CPU tasks; no model/NPU or external agent service."""
import asyncio
import json
import importlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.mark.parametrize("case", [
    "first_trajectory_write_creates_nested_output_and_keeps_existing_records",
    "actual_worker_emits_three_source_batches_in_order_despite_stragglers_and_failure",
    "actual_worker_task_error_cancels_remaining_work_and_never_emits_unfinished_prefix",
    "worker_sorts_numeric_task_ids_before_prompt_group_normalization",
    "online_rollout_batches_feed_training_with_native_fields",
    "resume_loads_actor_weights_before_dispatch_and_keeps_data_cursor",
    "resume_rejects_unpublished_weights_and_prefix_cache_failure",
    "direct_inference_checkpoint_initializes_version_and_dispatch_credit",
])
def test_worker_in_clean_process(case, tmp_path, run_python):
    # Other suites replace worker dependencies and retain references on parent
    # packages. Keep the real worker import and those mocks in separate processes.
    code = """
import asyncio
import inspect
from pathlib import Path
import runpy
import sys

namespace = runpy.run_path(sys.argv[1])
result = namespace[sys.argv[2]](Path(sys.argv[3]))
if inspect.isawaitable(result):
    asyncio.run(result)
"""
    run_python(
        code, Path(__file__).resolve(), case, tmp_path, timeout=60,
        inherit_pythonpath=True, env_overrides={"GTS_STATS_ENABLE": "0"},
    )


def first_trajectory_write_creates_nested_output_and_keeps_existing_records(tmp_path):
    from aura.trainer.rollout.rollout_worker import RolloutWorker

    cls = RolloutWorker.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.traj_output_path = str(tmp_path / "new-run" / "outputs")
    worker.perf_timestamp = "fixed"
    worker.iteration = 1
    worker.write_file([{"prompt_id": 0}], "trajectories")
    worker.iteration = 2
    worker.write_file([{"prompt_id": 1}], "trajectories")
    text = (tmp_path / "new-run/outputs/rollout_trajectories_fixed.json").read_text()
    decoder = json.JSONDecoder()
    first, offset = decoder.raw_decode(text)
    second, _ = decoder.raw_decode(text[offset:].lstrip())
    assert first == {"iteration": "1", "trajectories": [{"prompt_id": "0"}]}
    assert second == {"iteration": "2", "trajectories": [{"prompt_id": "1"}]}


def worker_and_tasks():
    from aura.trainer.rollout.rollout_worker import RolloutWorker

    cls = RolloutWorker.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker._trajectory_tasks = set()
    worker.retry_limit = 1
    worker.trajectory_timeout = 2
    worker.rollout_engine = SimpleNamespace(server_addresses=[])
    worker.use_stepwise_advantage = False
    worker._replay_config = None
    worker.global_batch_size = 2
    worker.n_samples_per_prompt = 2
    worker.agent_service = "cpu-test"
    worker.streaming_metadata = {
        i: {"prompt_id": i // 2, "batch_group": i // 4,
            "_delivery": {"stream": "cpu-source", "sequence": 11 + i // 4}}
        for i in range(12)
    }
    tasks = [SimpleNamespace(task_id=str(i), prompt_id=i // 2) for i in range(12)]
    return worker, tasks


def resume_loads_actor_weights_before_dispatch_and_keeps_data_cursor(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    from aura.controllers.rollout_controller.rollout_server import RolloutServer
    from aura.controllers.rollout_controller.rollout_weight_manager import RolloutWeightManager
    from aura.controllers.train_controller.train_controller import TrainController
    from aura.data_manager.streaming_train_loader import build_streaming_dataloader

    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps({"input_ids": [i], "labels": [i]}) + "\n" for i in (1, 2, 3)))
    config = SimpleNamespace(
        data_loader={"streaming": True, "data_files": [str(source)],
                     "checkpoint_dir": str(tmp_path / "cursor"), "max_pending_batches": 1},
        global_batch_size=1, num_workers=0, no_shuffle=True, seq_length=8, dataset_additional_keys=[],
    )
    stream, _, _ = build_streaming_dataloader(config)
    actor = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(actor.parameters())
    for step in (1, 2):
        batch = next(stream)
        loss = actor(torch.tensor(batch["prompts"], dtype=torch.float32)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        stream.commit(step)
    stream.save_checkpoint(2)
    checkpoint = {"model": actor.state_dict(), "optimizer": optimizer.state_dict()}
    torch.save(checkpoint, tmp_path / "actor.pt")
    stream.iterator.close()

    restored = torch.load(tmp_path / "actor.pt", weights_only=True)
    actor = torch.nn.Linear(1, 1)
    actor.load_state_dict(restored["model"])
    optimizer = torch.optim.AdamW(actor.parameters())
    optimizer.load_state_dict(restored["optimizer"])
    assert all(int(state["step"]) == 2 for state in optimizer.state.values())
    resumed, _, _ = build_streaming_dataloader(config, resume_step=2)
    inference = torch.nn.Linear(1, 1)
    with torch.no_grad():
        for parameter in inference.parameters():
            parameter.zero_()

    manager_cls = RolloutWeightManager.__ray_metadata__.modified_class
    manager = manager_cls(str(tmp_path / "weights"), "unused", False, 1, 1, 1, True, False, "test")
    manager._do_weights_update = manager._do_weights_update_with_fsdp
    export = tmp_path / "iter_0000002"
    export.mkdir()
    save_file(actor.state_dict(), str(export / "model.safetensors"))
    worker, _ = worker_and_tasks()
    worker.weight_save_dir = str(tmp_path / "weights")
    worker.current_weights_version = worker.rollout_weight_version = 0
    worker.rollout_weight_manager = SimpleNamespace(
        get_weights_version=SimpleNamespace(remote=AsyncMock(side_effect=manager.get_weights_version)),
    )
    events = []

    async def load_weights(path):
        inference.load_state_dict(load_file(str(Path(path) / "model.safetensors")))
        events.append("loaded")
        return True

    worker.rollout_engine = SimpleNamespace(
        get_weight_offloaded=lambda: False, update_weights=load_weights,
    )
    server = RolloutServer(None, manager, SimpleNamespace(
        restore_weights=SimpleNamespace(remote=worker.restore_weights),
    ))
    controller = TrainController.__new__(TrainController)
    controller.replay_demand_mode = False
    controller.clean_train_updated_weights = lambda: events.append("cleanup")

    def publish(version):
        assert version == 2
        manager.sync_weights_update(str(export))
        events.append("published")

    def confirm(version):
        request = SimpleNamespace(json=AsyncMock(return_value={"parameter_version": version}))
        assert asyncio.run(server.restore_weights(request)) == {"parameter_version": version}
        assert worker.current_weights_version == worker.rollout_weight_version == version

    def dispatch():
        assert manager.weights_version == manager.max_possible_version == 2
        assert all(torch.equal(value, inference.state_dict()[name]) for name, value in actor.state_dict().items())
        assert int(next(resumed)["prompts"][0][0]) == 3
        events.append("dispatch")

    controller.update_rollout_weights = publish
    controller.restore_rollout_weights = confirm
    controller.send_initial_batch_groups_to_rollout = dispatch
    controller.unlock_rollout_unit = lambda: events.append("unlock")
    controller.initialize_rollout(resume_parameter_version=2)
    assert events == ["cleanup", "published", "loaded", "dispatch", "unlock"]
    worker.service_mode = "infer"
    worker.use_on_policy = True
    worker.first_gen_update_model_weights = AsyncMock()
    worker.update_model_weights = AsyncMock(side_effect=AssertionError("Cannot wait for a newer policy before generation"))
    worker.update_model_weights_fully_async = AsyncMock(
        side_effect=AssertionError("Cannot wait for a newer policy before generation"),
    )
    asyncio.run(worker._do_update_model_weights())
    worker.first_gen_update_model_weights.assert_awaited_once_with(1)
    assert worker._restored_weights_ready is False
    asyncio.run(worker.restore_weights(2))
    worker.first_gen_update_model_weights.reset_mock()
    asyncio.run(worker._do_update_model_weights_fully_async())
    worker.first_gen_update_model_weights.assert_awaited_once_with(1)
    resumed.iterator.close()


async def resume_rejects_unpublished_weights_and_prefix_cache_failure(tmp_path):
    worker, _ = worker_and_tasks()
    worker.weight_save_dir = str(tmp_path)
    worker.current_weights_version = worker.rollout_weight_version = 0
    worker.rollout_weight_manager = SimpleNamespace(
        get_weights_version=SimpleNamespace(remote=AsyncMock(return_value=2)),
    )
    worker.rollout_engine = SimpleNamespace(
        get_weight_offloaded=lambda: False, update_weights=AsyncMock(return_value=False),
    )
    with pytest.raises(ValueError, match="have not been published"):
        await worker.restore_weights(3)
    worker.rollout_engine.update_weights.assert_not_awaited()
    with pytest.raises(RuntimeError, match="prefix cache"):
        await worker.restore_weights(2)
    worker.rollout_engine.update_weights.assert_awaited_once()


async def direct_inference_checkpoint_initializes_version_and_dispatch_credit(tmp_path):
    worker, _ = worker_and_tasks()
    worker.rollout_engine = SimpleNamespace(get_weight_offloaded=lambda: True, wake_up=AsyncMock())
    worker.rollout_weight_manager = SimpleNamespace(update_max_version=SimpleNamespace(remote=AsyncMock()))
    await worker.record_restored_inference_version(2)
    worker.rollout_engine.wake_up.assert_awaited_once()
    worker.rollout_weight_manager.update_max_version.remote.assert_awaited_once_with(add_version_num=2)
    assert worker._restored_weights_ready
    assert worker.current_weights_version == worker.rollout_weight_version == 2

    # Only the legacy entry point lacks a prior version credit.
    import ray

    worker.train_backend = "verl"
    worker.streaming_metadata = {}
    advance = worker.rollout_weight_manager.update_max_version.remote = MagicMock()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RESUME_ITERATION", "2")
        patch.setattr(ray, "get", lambda ref: ref)
        await worker.first_gen_update_model_weights(3)
        advance.assert_called_once_with(add_version_num=3)
        advance.reset_mock()
        worker.current_weights_version = 0
        await worker.first_gen_update_model_weights(3)
        advance.assert_called_once_with(add_version_num=5)
        assert worker.current_weights_version == 2


async def actual_worker_emits_three_source_batches_in_order_despite_stragglers_and_failure(tmp_path):
    worker, tasks = worker_and_tasks()
    worker.use_stepwise_advantage = True  # Dummy groups are supported only for stepwise advantage.
    completed = []

    async def generate(task, **kwargs):
        index = int(task.task_id)
        await asyncio.sleep(0.05 if index == 0 else 0)
        completed.append(index)
        return None if index == 6 else {"idx": index, "prompt_id": index // 2, "trajectory_reward": 1}

    router = SimpleNamespace(generate_trajectory=generate, clear_cache=AsyncMock())
    worker._do_update_model_weights = AsyncMock(return_value=0.1)
    worker.get_data_for_generation = lambda: ([], list(range(12)), 0.0)
    worker.get_agents = AsyncMock(return_value=(tasks, router))
    worker._do_offload_model_weights = AsyncMock()
    observed = []

    def accept(indexes, start, resharding, trajectories):
        observed.append((worker.streaming_delivery.copy(), indexes, trajectories))

    worker.handle_full_batch_trajectories = accept
    assert await worker.generate_sequences(actual_batch_num=3) == 6
    assert completed[-1] == 0
    assert [delivery["sequence"] for delivery, _, _ in observed] == [11, 12, 13]
    assert [indexes for _, indexes, _ in observed] == [list(range(start, start + 4)) for start in (0, 4, 8)]
    assert [[int(row["idx"]) for row in trajectories] for _, _, trajectories in observed] == [
        list(range(start, start + 4)) for start in (0, 4, 8)
    ]
    assert [row["trajectory_reward"] for row in observed[1][2]] == [1, 1, 0.0, 0.0]
    router.clear_cache.assert_awaited_once_with("cpu-test")
    worker._do_offload_model_weights.assert_awaited_once()


async def actual_worker_task_error_cancels_remaining_work_and_never_emits_unfinished_prefix(tmp_path):
    worker, tasks = worker_and_tasks()
    cancelled = []

    async def generate(task, **kwargs):
        if task.task_id == "0":
            raise OSError("agent disconnected")
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(task.task_id)
            raise

    router = SimpleNamespace(generate_trajectory=generate, clear_cache=AsyncMock())
    worker._do_update_model_weights = AsyncMock(return_value=0.0)
    worker.get_data_for_generation = lambda: ([], list(range(12)), 0.0)
    worker.get_agents = AsyncMock(return_value=(tasks, router))
    worker._do_offload_model_weights = AsyncMock()
    worker.handle_full_batch_trajectories = lambda *args: pytest.fail("Unfinished batch must not be trained")
    with pytest.raises(RuntimeError, match="source batch was not committed"):
        await worker.generate_sequences(actual_batch_num=3)
    assert cancelled
    router.clear_cache.assert_awaited_once()
    worker._do_offload_model_weights.assert_awaited_once()


def worker_sorts_numeric_task_ids_before_prompt_group_normalization(tmp_path):
    worker, _ = worker_and_tasks()
    worker.iteration = 0
    worker.stepwise_normalization = lambda trajectories: None

    class Checked(Exception):
        pass

    def transform(trajectories):
        assert [int(row["idx"]) for row in trajectories] == [8, 9, 10, 11]
        assert [row["prompt_id"] for row in trajectories] == [4, 4, 5, 5]
        raise Checked

    worker._transform_agent_trajectories = transform
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(importlib.import_module("aura.base.analysis.data_analysis"), "json_save_data", lambda *args: None)
        with pytest.raises(Checked):
            worker.handle_full_batch_trajectories([8, 9, 10, 11], 0, 0, [
                {"idx": str(i), "prompt_id": i // 2, "prompt_tokens": [i // 2],
                 "response_tokens": [1], "response_masks": [1]} for i in (11, 9, 10, 8)
            ])


async def online_rollout_batches_feed_training_with_native_fields(tmp_path):
    import ray
    import torch
    from fastapi import UploadFile

    from aura.controllers.rollout_controller import rollout_client
    from aura.controllers.train_controller.train_server import TrainServer
    from aura.data_manager.infer_data import InferDataManager

    worker, tasks = worker_and_tasks()
    tasks = tasks[:8]
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.train_backend = "verl"
    worker.service_mode = "infer"
    worker.rollout_weight_manager = object()
    worker.remove_padding_and_split_to_list = None
    worker.data_manager = InferDataManager()
    worker.iteration = 0
    worker.traj_output_path = str(tmp_path / "diagnostics")
    worker.perf_timestamp = "online"
    worker.visualize_trajectory = lambda batch: None
    worker.run_trajectories_perf_metric = lambda trajectories: {
        f"traj/{reward}_{stat}": 0.0
        for reward in ("res_reward", "toolcall_reward") for stat in ("mean", "min", "max")
    }

    async def generate(task, **kwargs):
        index = int(task.task_id)
        even = index % 2 == 0
        first = 2 * task.prompt_id
        if index == 0:
            await asyncio.sleep(0.02)
        result = {
            "idx": index,
            "prompt_id": task.prompt_id,
            "prompt_tokens": torch.tensor([10 + first] if task.prompt_id % 2 == 0 else [30 + first, 11 + first]),
            "response_tokens": torch.tensor([20 + index, 40 + index, 50 + index] if even else [20 + index]),
            "response_masks": torch.tensor([1, 0, 1] if even else [1]),
            "trajectory_reward": float(index + 1),
            "chat_completions": [],
        }
        if index < 4:
            result["logprobs"] = [-0.1, 0.0, -0.3] if even else [-0.4]
        return result

    router = SimpleNamespace(generate_trajectory=generate, clear_cache=AsyncMock())
    worker._do_update_model_weights = AsyncMock(return_value=0.0)
    worker.get_data_for_generation = lambda: ([], list(range(len(tasks))), 0.0)
    worker.get_agents = AsyncMock(return_value=(tasks, router))
    worker._do_offload_model_weights = AsyncMock()

    uploads = []

    def send(address, outputs, metric):
        handle = BytesIO()
        torch.save(outputs, handle)
        handle.seek(0)
        uploads.append((UploadFile(file=handle, filename="rollout.pt"), metric))

    model = torch.nn.Embedding(128, 1, device="cpu")
    torch.nn.init.zeros_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False, fused=False)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(ray, "get_actor", lambda *args, **kwargs: MagicMock())
        monkeypatch.setattr(rollout_client, "send_outputs_to_train_server_remote", send)
        server = TrainServer(1, 2, 2, streaming=True)
        await worker.generate_sequences(actual_batch_num=2)
        assert len(uploads) == 2

        for index, (file, metrics) in enumerate(uploads):
            await server.receive_minibatch(file=file, **metrics)
            assert server.last_delivery["sequence"] == 11 + index
            response = await server.pop_minibatch()
            batch = torch.load(BytesIO(response.body), map_location="cpu", weights_only=False)
            assert batch["prompt_ids"] == [2 * index, 2 * index, 2 * index + 1, 2 * index + 1]
            offset = 4 * index
            assert batch["input_ids"][:2].tolist() == [
                [0, 10 + offset, 20 + offset, 40 + offset, 50 + offset],
                [0, 10 + offset, 21 + offset, 0, 0],
            ]
            assert batch["position_ids"][:2].tolist() == [[0, 0, 1, 2, 3], [0, 0, 1, 0, 0]]
            assert batch["attention_mask"][:2].tolist() == [[0, 1, 1, 1, 1], [0, 1, 1, 0, 0]]
            assert batch["response_mask"][:2].tolist() == [[1, 0, 1], [1, 0, 0]]
            assert batch["token_level_rewards"][0].tolist() == [0, 0, offset + 1]
            assert [length.item() for length in batch["prompt_length"]] == [1, 1, 2, 2]
            if index == 0:
                torch.testing.assert_close(
                    batch["rollout_log_probs"][:2], torch.tensor([[-0.1, 0.0, -0.3], [-0.4, 0.0, 0.0]]),
                )
            else:
                assert "rollout_log_probs" not in batch

            before = model.weight.detach().clone()
            optimizer.zero_grad()
            error = model(batch["responses"]).squeeze(-1) - batch["token_level_rewards"]
            loss = (error.square() * batch["response_mask"]).mean()
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            assert not torch.equal(before, model.weight)
