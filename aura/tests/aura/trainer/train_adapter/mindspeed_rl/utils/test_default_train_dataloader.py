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

import pytest
import sys
import torch  # Preload extension modules before temporary import isolation.
from types import ModuleType
from unittest.mock import MagicMock, patch


_vendor = ModuleType('mindspeed_rl')
_vendor.__path__ = []
_datasets = ModuleType('mindspeed_rl.datasets')
_datasets.__path__ = []
_build = ModuleType('mindspeed_rl.datasets.build_dataset')
_build.build_train_valid_test_datasets = MagicMock()
_prompt = ModuleType('mindspeed_rl.datasets.prompt_dataset')
_prompt.PromptDataset = object
_loader = ModuleType('mindspeed_rl.datasets.dataloader')
_loader.PromptDataLoader = MagicMock(side_effect=lambda *args, **kwargs: [1, 2, 3])
_validation = ModuleType('aura.trainer.train_adapter.mindspeed_rl.utils.data_loader_validate')
_validation.build_validate_test_dataloader = MagicMock()
_third_party = ModuleType('third_party')
_third_party.__path__ = []
with patch.dict(sys.modules, {
    # Package initialization registers training-worker patches unrelated to data.
    'aura.trainer.train_adapter.mindspeed_rl.patch': ModuleType(
        'aura.trainer.train_adapter.mindspeed_rl.patch'),
    'ray': ModuleType('ray'),
    'third_party': _third_party,
    'third_party.rl': ModuleType('third_party.rl'),
    'mindspeed_rl': _vendor,
    'mindspeed_rl.datasets': _datasets,
    'mindspeed_rl.datasets.build_dataset': _build,
    'mindspeed_rl.datasets.prompt_dataset': _prompt,
    'mindspeed_rl.datasets.dataloader': _loader,
    'aura.trainer.train_adapter.mindspeed_rl.utils.data_loader_validate': _validation,
}):
    import aura.trainer.train_adapter.mindspeed_rl.utils.default_train_dataloader as _module
    default_train_dataloader = _module.default_train_dataloader


class TestDefaultTrainDataloader:

    @pytest.mark.parametrize('consumed, expected', [(0, [1, 2, 3]), (7, [1, 2, 3]),
                                                   (8, [2, 3]), (9, [2, 3]), (17, [3])])
    def test_legacy_resume_keeps_floor_division(self, consumed, expected):
        config = MagicMock(global_batch_size=8, test_data_path=None)
        with patch.object(_module, 'build_train_valid_test_datasets', return_value=([], None, None)), \
             patch.object(_module, 'PromptDataLoader', return_value=[1, 2, 3]), \
             patch.object(_module.logger, 'warning') as warning:
            iterator, _, _ = default_train_dataloader(config, 0, consumed)
            assert list(iterator) == expected
            assert warning.called == bool(consumed % 8)

    @pytest.mark.parametrize('consumed', [None, -1, 1.5, '8'])
    def test_invalid_resume_count_has_field_name(self, consumed):
        with pytest.raises(ValueError, match='consumed_train_samples'):
            default_train_dataloader(MagicMock(global_batch_size=8), 0, consumed)

    def test_default_train_dataloader(self):

        data_loader_config = MagicMock()
        data_loader_config.train_data_path = '/path/to/train'
        data_loader_config.split = '90,5,5'
        data_loader_config.seq_length = 2048
        data_loader_config.train_iters = 1000
        data_loader_config.global_batch_size = 8
        data_loader_config.seed = 42
        data_loader_config.num_workers = 2
        data_loader_config.dataset_additional_keys = []
        data_loader_config.no_shuffle = False
        data_loader_config.test_data_path = None

        mock_train_ds = MagicMock()
        with patch.object(_module, 'build_train_valid_test_datasets',
                   return_value=(mock_train_ds, None, None)):
            data_iters, val_dataloader, test_dataloader = default_train_dataloader(
                data_loader_config, 100, 0
            )
            assert data_iters is not None
            assert val_dataloader is None
            assert test_dataloader is None

    def test_default_train_dataloader_with_test_data(self):

        data_loader_config = MagicMock()
        data_loader_config.train_data_path = '/path/to/train'
        data_loader_config.split = '90,5,5'
        data_loader_config.seq_length = 2048
        data_loader_config.train_iters = 1000
        data_loader_config.global_batch_size = 8
        data_loader_config.seed = 42
        data_loader_config.num_workers = 2
        data_loader_config.dataset_additional_keys = []
        data_loader_config.no_shuffle = False
        data_loader_config.test_data_path = '/path/to/test'

        mock_train_ds = MagicMock()
        with patch.object(_module, 'build_train_valid_test_datasets',
                   return_value=(mock_train_ds, None, None)):
            with patch.object(_module, 'build_validate_test_dataloader',
                       return_value=(MagicMock(), MagicMock())):
                data_iters, val_dataloader, test_dataloader = default_train_dataloader(
                    data_loader_config, 100, 0
                )
                assert data_iters is not None
                assert val_dataloader is not None
                assert test_dataloader is not None

    def test_default_train_dataloader_with_resumption(self):

        data_loader_config = MagicMock()
        data_loader_config.train_data_path = '/path/to/train'
        data_loader_config.split = '90,5,5'
        data_loader_config.seq_length = 2048
        data_loader_config.train_iters = 1000
        data_loader_config.global_batch_size = 8
        data_loader_config.seed = 42
        data_loader_config.num_workers = 2
        data_loader_config.dataset_additional_keys = []
        data_loader_config.no_shuffle = False
        data_loader_config.test_data_path = None

        mock_train_ds = MagicMock()
        mock_dataloader = MagicMock()
        mock_iter = iter([1, 2, 3])
        mock_dataloader.__iter__ = MagicMock(return_value=mock_iter)

        with patch.object(_module, 'build_train_valid_test_datasets',
                   return_value=(mock_train_ds, None, None)):
            with patch.object(_module, 'PromptDataLoader',
                       return_value=mock_dataloader):
                data_iters, val_dataloader, test_dataloader = default_train_dataloader(
                    data_loader_config, 100, 16
                )
                assert data_iters is not None
                assert next(data_iters) == 3
