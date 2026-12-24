# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Separated verl controller routes real source batches without double sampling."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from aura.trainer.train_adapter.verl.full_async.controller_data import (
    controller_dataloader, data_optimized, optimized_controller_dataloader, synchronize_data_mode,
)


def test_data_mode_sync_accepts_existing_rollout_option_and_preserves_default():
    for mode in (False, True):
        config = OmegaConf.create({"extras": {}})
        OmegaConf.set_struct(config, True)
        assert synchronize_data_mode(config, {"data_optimized": mode}) is mode
        assert data_optimized(config) is mode
    assert data_optimized(OmegaConf.create({"extras": {}})) is False


@pytest.mark.parametrize("trainer,rollout", [(True, False), (False, True), ("true", True), (None, "true")])
def test_mismatched_or_non_boolean_sampling_contract_is_refused(trainer, rollout):
    extras = {} if trainer is None else {"data_optimized": trainer}
    with pytest.raises(ValueError, match="boolean|match"):
        synchronize_data_mode(OmegaConf.create({"extras": extras}), {"data_optimized": rollout})


def test_original_optimized_iterator_is_adapted_without_mutating_source_config(monkeypatch):
    name = "aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataloader"
    module = ModuleType(name)
    original_iterator = iter([{"input_ids": [1]}])

    def factory(config, validation, consumed, *, resume_step):
        assert config.data_path == "/indexed/rl"
        assert (validation, consumed, resume_step) == (5, 4, None)
        return original_iterator

    module.optimize_train_dataloader = factory
    monkeypatch.setitem(sys.modules, name, module)
    config = OmegaConf.create({"train_data_path": "/indexed/rl"})
    OmegaConf.set_struct(config, True)
    assert optimized_controller_dataloader(config, 5, 4) == (original_iterator, None, None)
    assert "data_path" not in config


@pytest.fixture
def real_source_factories(monkeypatch):
    """Load the real factories, substituting only unavailable indexed dependencies."""
    from torch.utils.data import Dataset

    def forbidden(*args, **kwargs):
        pytest.fail("Streaming route invoked the indexed dataset builder")

    for name in ("mindspeed_rl", "mindspeed_rl.datasets", "third_party.rl"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    for name, attributes in {
        "mindspeed_rl.datasets.build_dataset": {"build_train_valid_test_datasets": forbidden},
        "mindspeed_rl.datasets.prompt_dataset": {"PromptDataset": Dataset},
        "mindspeed_rl.datasets.dataloader": {"PromptDataLoader": forbidden},
        "aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataset": {"TrainDataset": Dataset},
        "aura.trainer.train_adapter.mindspeed_rl.utils.data_loader_validate": {
            "build_validate_test_dataloader": forbidden,
        },
    }.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    root = Path(__file__).resolve().parents[2] / "aura/trainer/train_adapter/mindspeed_rl"
    for suffix in ("utils/default_train_dataloader", "one_step_off_policy/train_dataloader"):
        name = "aura.trainer.train_adapter.mindspeed_rl." + suffix.replace("/", ".")
        spec = importlib.util.spec_from_file_location(name, root / (suffix + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)


@pytest.mark.parametrize("grouped", [False, True])
def test_real_dispatch_and_rollout_n2_produce_four_samples_and_aligned_metadata(
    real_source_factories, tmp_path, grouped,
):
    from aura.base.utils.pad_process import put_prompts_experience
    from aura.controllers.train_controller.dispatch_actor import DispatchActor
    from aura.data_manager.streaming_train_loader import expand_streaming_metadata
    from aura.trainer.rollout.rollout_executor import OneStepOffRolloutExecutor

    rows = []
    for prompt_id in range(2):
        for _ in range(2 if grouped else 1):
            rows.append({"input_ids": [prompt_id + 1, 9], "labels": [7],
                         "prompt_id": prompt_id, "mini_batch_id": 0, "batch_group": 0})
    source = tmp_path / "source.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loader_config = OmegaConf.create({
        "data_loader": {"streaming": True, "data_files": [str(source)], "num_chunks": 1,
                        "chunk_size": 4, "checkpoint_dir": str(tmp_path / "state")},
        "global_batch_size": 2, "num_workers": 0, "no_shuffle": True,
        "dataset_additional_keys": ["labels"], "seq_length": 4, "seed": 0,
    })
    config = SimpleNamespace(extras=SimpleNamespace(data_optimized=grouped))
    actor = DispatchActor.__ray_metadata__.modified_class(
        2, 0, 2, 1, loader_config, controller_dataloader(config), 0, grouped, "localhost:9",
    )
    from aura.controllers.utils.array_batch import decode_array_batch, encode_array_batch

    batch = decode_array_batch(encode_array_batch(actor._get_from_data_iters()))
    executor = OneStepOffRolloutExecutor.__new__(OneStepOffRolloutExecutor)
    executor.data_optimized = grouped
    executor.n_samples_per_prompt = 2
    executor.dataset_additional_keys = ["labels"]
    executor.padding_dict_to_tensor_dict = lambda value: value
    executor.put_prompts_experience = put_prompts_experience
    output, indexes = executor.get_batch_dict(batch)
    assert indexes == [0, 1, 2, 3]
    assert len(output["prompts"]) == 4
    metadata = expand_streaming_metadata(batch, indexes, 2, grouped)
    assert [metadata[index]["prompt_id"] for index in indexes] == [0, 0, 1, 1]
    assert all(value["_delivery"]["sequence"] == 1 for value in metadata.values())
    assert actor.train_data_iters.loader.dataset.identity["n_samples_per_prompt"] == 2
    actor.train_data_iters.iterator.close()


def test_original_indexed_grouped_rollout_retains_labels_and_numpy_ids():
    import numpy as np
    from aura.trainer.rollout.rollout_executor import OneStepOffRolloutExecutor

    executor = OneStepOffRolloutExecutor.__new__(OneStepOffRolloutExecutor)
    executor.data_optimized = True
    executor.dataset_additional_keys = ['labels']
    executor.padding_dict_to_tensor_dict = lambda value: value
    # The actual original TrainDataLoader does not include batch_group.
    batch = {'input_ids': [torch.tensor([i, 9]) for i in (1, 1, 2, 2)],
             'attention_mask': [torch.ones(2) for _ in range(4)],
             'labels': [torch.tensor([i]) for i in (7, 7, 8, 8)],
             'prompt_id': [np.int64(i) for i in (0, 0, 1, 1)],
             'mini_batch_id': [np.int64(i) for i in (0, 0, 1, 1)]}
    output, indexes = executor.get_batch_dict(batch)
    assert indexes == [0, 1, 2, 3]
    assert [value.tolist() for value in output['prompts']] == [[1, 9], [1, 9], [2, 9], [2, 9]]
    assert [value.tolist() for value in output['labels']] == [[7], [7], [8], [8]]
    assert [value.tolist() for value in output['prompt_length']] == [[2]] * 4
    assert 'prompt_id' not in output and 'mini_batch_id' not in output


@pytest.mark.parametrize("native", [False, True])
def test_optimized_prompt_batches_expand_once_and_keep_native_metadata(native):
    from aura.base.utils.pad_process import padding_dict_to_tensor_dict, remove_padding_tensor_dict_to_dict
    from aura.trainer.rollout.rollout_executor import OneStepOffRolloutExecutor
    from aura.trainer.train_adapter.verl.data.batch_adapter import METADATA, TOKEN_IDS, adapt_collated_batch

    executor = OneStepOffRolloutExecutor.__new__(OneStepOffRolloutExecutor)
    executor.data_optimized = True
    executor.n_samples_per_prompt = 3
    executor.dataset_additional_keys = ["labels"]
    executor.padding_dict_to_tensor_dict = padding_dict_to_tensor_dict
    rows = {"prompt_id": [0, 1], "mini_batch_id": [0, 0], "batch_group": [0, 0]}
    tokens = [torch.tensor([7, 9]), torch.tensor([7, 9])]
    if native:
        batch = adapt_collated_batch({
            **rows, TOKEN_IDS: tokens, "sample_uid": ["a", "b"], "labels": ["yes", "no"],
            "raw_prompt": [[{"role": "user", "content": "same question"}]] * 2,
        }, ["labels"])
    else:
        batch = {**rows, "input_ids": tokens, "prompts": tokens, "labels": [torch.tensor([1]), torch.tensor([2])]}
    packed, indexes = executor.get_batch_dict(executor.merge_batch_list([batch]))
    restored = remove_padding_tensor_dict_to_dict(packed)
    assert indexes == list(range(6))
    if native:
        assert restored["sample_uid"] == ["a"] * 3 + ["b"] * 3
        assert restored["labels"] == ["yes"] * 3 + ["no"] * 3
        assert [row["sample_uid"] for row in restored[METADATA]] == restored["sample_uid"]
    else:
        assert [label.item() for label in restored["labels"]] == [1] * 3 + [2] * 3
