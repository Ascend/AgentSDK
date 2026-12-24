#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the AgentSDK project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

AgentSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

        http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import sys
import pytest
import torch
from types import ModuleType
from unittest.mock import MagicMock, patch


@pytest.fixture(autouse=True)
def cpu_collation(monkeypatch):
    # These assertions exercise CPU batching, independent of optional accelerator registration.
    monkeypatch.setattr(torch.accelerator, 'is_available', lambda: False)


class MockBaseDataset:
    def __init__(self, dataset, dataset_type):
        self.dataset = dataset
        self.dataset_type = dataset_type

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


_vendor = ModuleType('mindspeed_rl')
_vendor.__path__ = []
_datasets = ModuleType('mindspeed_rl.datasets')
_datasets.__path__ = []
_base = ModuleType('mindspeed_rl.datasets.base_dataset')
_base.BaseDataset = MockBaseDataset
_indexed = ModuleType('mindspeed_rl.datasets.indexed_dataset')
_indexed.get_packed_indexed_dataset = MagicMock()
_build = ModuleType('mindspeed_rl.datasets.build_dataset')
_build.build_train_valid_test_datasets = MagicMock()
with patch.dict(sys.modules, {
    # Package initialization registers training-worker patches unrelated to data.
    'aura.trainer.train_adapter.mindspeed_rl.patch': ModuleType(
        'aura.trainer.train_adapter.mindspeed_rl.patch'),
    'mindspeed_rl': _vendor,
    'mindspeed_rl.datasets': _datasets,
    'mindspeed_rl.datasets.base_dataset': _base,
    'mindspeed_rl.datasets.indexed_dataset': _indexed,
    'mindspeed_rl.datasets.build_dataset': _build,
}):
    import aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataloader as _train_module
    from aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataloader import (
        TrainDataLoader, optimize_train_dataloader,
    )


class TestTrainDataLoader:

    @pytest.mark.parametrize('group_size', [12, 16])
    @pytest.mark.parametrize('consumed, skipped', [(0, 0), (8, 1), (9, 1), (16, 2)])
    def test_legacy_optimized_keeps_whole_groups_and_resume_offset(self, group_size, consumed, skipped):
        config = MagicMock(global_batch_size=8, num_workers=0, seed=42, no_shuffle=True,
                           dataset_additional_keys=[], train_data_path='/legacy/train')
        groups = [[{'input_ids': [group, row], 'attention_mask': [1, 1],
                    'prompt_id': group * group_size + row, 'mini_batch_id': row // 4,
                    'batch_group': group} for row in range(group_size)] for group in range(3)]
        with patch.object(_train_module, 'build_train_valid_test_datasets', return_value=(groups, None, None)), \
             patch.object(_train_module.logger, 'warning') as warning:
            iterator, _, _ = optimize_train_dataloader(config, 0, consumed)
            batches = list(iterator)
            assert [len(batch['prompts']) for batch in batches] == [group_size] * (3 - skipped)
            assert [batch['batch_group'] for batch in batches] == [
                [group] * group_size for group in range(skipped, 3)]
            assert batches[0]['mini_batch_id'] == [row // 4 for row in range(group_size)]
            assert warning.called == bool(consumed % 8)

    @pytest.mark.parametrize('consumed', [None, -1, 1.5, '8'])
    def test_invalid_resume_count_has_field_name(self, consumed):
        with pytest.raises(ValueError, match='consumed_train_samples'):
            optimize_train_dataloader(MagicMock(global_batch_size=8), 0, consumed)

    def test_train_data_loader_init(self):

        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[
            {'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1], 'prompt_id': 0, 'mini_batch_id': 0}
        ])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=2,
            seed=42,
            dataset_additional_keys=[],
            no_shuffle=False,
        )
        assert loader is not None
        assert loader.dataset_additional_keys == []
        assert loader.groups_per_step == 1

    def test_train_data_loader_with_shuffle(self):

        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[
            {'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1], 'prompt_id': 0, 'mini_batch_id': 0}
        ])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=2,
            seed=42,
            dataset_additional_keys=[],
            no_shuffle=False,
        )
        assert loader is not None

    def test_train_data_loader_without_shuffle(self):

        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[
            {'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1], 'prompt_id': 0, 'mini_batch_id': 0}
        ])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=2,
            seed=42,
            dataset_additional_keys=[],
            no_shuffle=True,
        )
        assert loader is not None

    def test_train_data_loader_collator_with_labels(self):

        sample = {
            'input_ids': [1, 2, 3],
            'attention_mask': [1, 1, 1],
            'labels': [1, 2, 3],
            'prompt_id': 0,
            'mini_batch_id': 0,
        }
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[sample])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=0,
            seed=42,
            dataset_additional_keys=[],
            no_shuffle=True,
        )

        data_iter = iter(loader)
        batch = next(data_iter)

        assert 'input_ids' in batch
        assert 'attention_mask' in batch
        assert 'labels' in batch
        assert 'prompt_id' in batch
        assert 'mini_batch_id' in batch

    def test_train_data_loader_collator_without_labels(self):

        sample = {
            'input_ids': [1, 2, 3],
            'attention_mask': [1, 1, 1],
            'prompt_id': 0,
            'mini_batch_id': 0,
        }
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[sample])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=0,
            seed=42,
            dataset_additional_keys=[],
            no_shuffle=True,
        )

        data_iter = iter(loader)
        batch = next(data_iter)

        assert 'input_ids' in batch
        assert 'attention_mask' in batch
        assert 'labels' not in batch
        assert 'prompt_id' in batch
        assert 'mini_batch_id' in batch

    def test_train_data_loader_collator_with_additional_keys(self):

        sample = {
            'input_ids': [1, 2, 3],
            'attention_mask': [1, 1, 1],
            'prompt_id': 0,
            'mini_batch_id': 0,
            'response_mask': [1, 1, 1],
        }
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[sample])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=0,
            seed=42,
            dataset_additional_keys=['response_mask'],
            no_shuffle=True,
        )

        data_iter = iter(loader)
        batch = next(data_iter)

        assert 'response_mask' in batch

    def test_train_data_loader_collator_with_groups_per_step(self):

        sample = {
            'input_ids': [1, 2, 3],
            'attention_mask': [1, 1, 1],
            'prompt_id': 0,
            'mini_batch_id': 0,
        }
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=100)
        mock_dataset.__getitem__ = MagicMock(return_value=[sample])

        loader = TrainDataLoader(
            dataset=mock_dataset,
            num_workers=0,
            seed=42,
            dataset_additional_keys=[],
            no_shuffle=True,
            groups_per_step=2,
        )

        assert loader.groups_per_step == 2

    def test_optimize_train_dataloader(self):

        actor_config = MagicMock()
        actor_config.data_path = '/path/to/data'
        actor_config.train_data_path = None
        actor_config.train_iters = 100
        actor_config.split = '90,10,0'
        actor_config.seq_length = 2048
        actor_config.num_workers = 0
        actor_config.dataset_additional_keys = []
        actor_config.no_shuffle = False
        actor_config.global_batch_size = 8
        actor_config.seed = 42

        mock_train_ds = MagicMock()
        mock_train_ds.__len__ = MagicMock(return_value=100)
        mock_train_ds.ordinal_to_index = {i: i * 8 for i in range(100)}
        mock_train_ds.group_ends = [(i + 1) * 8 for i in range(100)]
        mock_train_ds.__getitem__ = MagicMock(return_value=[
            {'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1], 'prompt_id': 0, 'mini_batch_id': 0}
        ] * 8)

        with patch.object(_train_module, 'build_train_valid_test_datasets') as mock_build:
            mock_build.return_value = (mock_train_ds, None, None)
            result = optimize_train_dataloader(actor_config, 1000, 0)
            assert result is not None
            assert len(result) == 3
            assert sum(1 for _ in result[0]) == 100

    def test_optimize_train_dataloader_with_consumed_samples(self):

        actor_config = MagicMock()
        actor_config.data_path = '/path/to/data'
        actor_config.train_data_path = None
        actor_config.train_iters = 100
        actor_config.split = '90,10,0'
        actor_config.seq_length = 2048
        actor_config.num_workers = 0
        actor_config.dataset_additional_keys = []
        actor_config.no_shuffle = False
        actor_config.global_batch_size = 8
        actor_config.seed = 42

        mock_train_ds = MagicMock()
        mock_train_ds.__len__ = MagicMock(return_value=100)
        mock_train_ds.ordinal_to_index = {i: i * 8 for i in range(100)}
        mock_train_ds.group_ends = [(i + 1) * 8 for i in range(100)]
        mock_train_ds.__getitem__ = MagicMock(return_value=[
            {'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1], 'prompt_id': 0, 'mini_batch_id': 0}
        ] * 8)

        with patch.object(_train_module, 'build_train_valid_test_datasets') as mock_build:
            mock_build.return_value = (mock_train_ds, None, None)
            result = optimize_train_dataloader(actor_config, 1000, 16)
            assert result is not None
            assert len(result) == 3
            assert sum(1 for _ in result[0]) == 98
