# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("verl", reason="Requires the pinned verl source/dependency")
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn

from aura.data_manager.streaming_dataset import StreamingBatchLoader
from aura.data_manager.streaming_verl import RLStreamingDataset, StreamingTrainerMixin


@pytest.fixture(autouse=True)
def preserve_environment():
    # datasets' multiprocessing map replaces os.environ with a copy. Keep
    # decorators collected by other test modules bound to the active mapping.
    environment = os.environ
    with patch.dict(environment):
        try:
            yield
        finally:
            os.environ = environment


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(range(sum(len(message["content"]) for message in messages)))


@pytest.fixture(params=["jsonl", "parquet"])
def source_config(request, tmp_path):
    rows = [
        {
            "prompt": [{"role": "user", "content": "q" * (i + 1)}],
            "extra_info": {"index": i},
            "data_source": "local",
            "reward_model": {"ground_truth": str(i)},
        }
        for i in range(12)
    ]
    path = tmp_path / f"data.{request.param}"
    if request.param == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
    else:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = OmegaConf.create(
        {
            "shuffle": False,
            "seed": 1,
            "max_prompt_length": 8,
            "filter_overlong_prompts": True,
            "filter_overlong_prompts_workers": 1,
            "chunk_size": 2,
            "num_chunks": 6,
        }
    )
    return str(path), config


def test_streamed_records_match_pinned_verl_eager_format(source_config):
    path, config = source_config
    streamed = list(RLStreamingDataset(path, Tokenizer(), config))
    eager = RLHFDataset(path, Tokenizer(), config)
    assert len(streamed) == len(eager) == 8
    for observed, expected in zip(streamed, eager):
        assert observed.keys() == expected.keys()
        for key in observed:
            if isinstance(observed[key], torch.Tensor):
                assert torch.equal(observed[key], expected[key])
            else:
                assert observed[key] == expected[key]


def test_filtered_stream_resume_and_epoch_reset(source_config):
    path, config = source_config
    dataset = RLStreamingDataset(path, Tokenizer(), config)
    loader = StreamingBatchLoader(dataset, 2, collate_fn)
    iterator = iter(loader)
    next(iterator)
    state = loader.state_dict()
    next(iterator)
    resumed_dataset = RLStreamingDataset(path, Tokenizer(), config)
    resumed = StreamingBatchLoader(resumed_dataset, 2, collate_fn)
    resumed.load_state_dict(state)
    assert [int(index) for batch in resumed for index in batch["index"]] == list(range(2, 8))
    resumed_dataset.set_epoch(1)
    assert len(list(resumed)) == 4
    iterator.close()


def test_hybrid_loader_does_not_create_a_random_sampler(source_config):
    path, data_config = source_config
    dataset = RLStreamingDataset(path, Tokenizer(), data_config)
    data_config.train_batch_size = 2
    data_config.dataloader_num_workers = 0
    data_config.val_batch_size = 2
    config = OmegaConf.create(
        {
            "data": data_config,
            "trainer": {"total_training_steps": 20, "total_epochs": 2},
            "actor_rollout_ref": {"actor": {"optim": {}}},
            "critic": {"optim": {}},
        }
    )
    trainer = type("Trainer", (StreamingTrainerMixin,), {})()
    trainer.config = config
    trainer._create_dataloader(dataset, list(dataset), collate_fn, None)
    dataset.set_epoch(1)
    assert isinstance(trainer.train_dataloader, StreamingBatchLoader)
    assert trainer.train_dataloader.sampler is None
    assert trainer.total_training_steps == 20
    assert config.actor_rollout_ref.actor.optim.total_training_steps == 20
    assert len(list(trainer.train_dataloader)) == 4


def test_restore_even_at_estimated_epoch_boundary(source_config, tmp_path):
    path, data_config = source_config
    dataset = RLStreamingDataset(path, Tokenizer(), data_config)
    loader = StreamingBatchLoader(dataset, 2, collate_fn)
    iterator = iter(loader)
    next(iterator)
    saved_state = loader.state_dict()
    iterator.close()
    folder = tmp_path / "global_step_6"
    folder.mkdir()
    torch.save(saved_state, folder / "data.pt")

    class BaseTrainer:
        def _load_checkpoint(self):
            self.global_steps = 6  # estimate says epoch ended, real filtered dataset did not

    trainer = type("Trainer", (StreamingTrainerMixin, BaseTrainer), {})()
    trainer.train_dataloader = StreamingBatchLoader(RLStreamingDataset(path, Tokenizer(), data_config), 2, collate_fn)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path), resume_mode="auto"))
    trainer._load_checkpoint()
    assert [int(index) for batch in trainer.train_dataloader for index in batch["index"]] == list(range(2, 8))


@pytest.mark.parametrize("limit", [0, 3])
def test_sample_limit_and_length_estimate_agree(source_config, limit):
    path, config = source_config
    dataset = RLStreamingDataset(path, Tokenizer(), config, max_samples=limit)
    assert len(dataset) == (limit or 12)
    assert len(list(dataset)) == (limit or 8)


def test_hybrid_uses_manifest_chunk_size_without_scanning_data(source_config, tmp_path):
    path, config = source_config
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "chunk_size": 6,
                                    "chunks": [{"path": path.rsplit("/", 1)[-1]}]}), encoding="utf-8")
    config.pop("chunk_size")
    config.manifest = str(manifest)
    dataset = RLStreamingDataset([], Tokenizer(), config)
    assert len(dataset) == 6
    assert len(list(dataset)) == 8  # Length is a scheduling estimate, not an iterator bound.


def test_verl_limit_is_applied_before_filtering(tmp_path):
    path = tmp_path / "prefix.jsonl"
    rows = [{"prompt": [{"role": "user", "content": text}], "data_source": "test"}
            for text in ["too long", "q", "q", "q", "q"]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = OmegaConf.create({"shuffle": False, "max_prompt_length": 2, "filter_overlong_prompts_workers": 1})
    streamed = list(RLStreamingDataset(str(path), Tokenizer(), config, max_samples=3))
    eager = RLHFDataset(str(path), Tokenizer(), config, max_samples=3)
    assert len(streamed) == len(eager) == 2


def test_verl_malformed_prompt_is_skipped_like_the_eager_filter(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps({"prompt": None}) + "\n" +
                    json.dumps({"prompt": [{"role": "user", "content": "q"}]}) + "\n", encoding="utf-8")
    config = OmegaConf.create({"shuffle": False, "max_prompt_length": 2})
    dataset = RLStreamingDataset(str(path), Tokenizer(), config)
    assert len(list(dataset)) == 1
    assert dataset.source.emitted == 2
