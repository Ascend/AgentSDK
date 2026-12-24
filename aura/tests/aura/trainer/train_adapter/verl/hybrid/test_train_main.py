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
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from omegaconf import OmegaConf


class TestHybridTrainMain:
    """
    Tests for verl hybrid train_main module.
    Covers:
      - HybridTaskRunner.run
      - start_train function
    """

    def setup_method(self):
        """
        Patch sys.modules and set up mocks before each test.
        """
        self.original_modules = sys.modules.copy()

        # Basic external modules mocks
        mock_ray = MagicMock()
        mock_ray.remote = lambda cls: cls

        mock_fs = MagicMock()
        mock_fs.copy_to_local.return_value = "/local/path"

        mock_dataset = MagicMock()
        mock_dataset.collate_fn = MagicMock()

        mock_hf_processor = MagicMock()
        mock_hf_tokenizer = MagicMock()

        mock_config = MagicMock()
        mock_config.validate_config = MagicMock()

        # Utils mocks
        mock_utils = MagicMock()
        mock_utils.fs = mock_fs
        mock_utils.dataset = MagicMock(rl_dataset=mock_dataset)
        mock_utils.hf_processor = mock_hf_processor
        mock_utils.hf_tokenizer = mock_hf_tokenizer
        mock_utils.config = mock_config

        # PPO reward / utils mocks
        mock_reward = MagicMock()
        mock_reward.load_reward_manager = MagicMock()

        mock_ppo_utils = MagicMock()
        mock_ppo_utils.need_critic.return_value = True
        mock_ppo_utils.need_reference_policy.return_value = True

        # FakeTaskRunner for mocking TaskRunner behavior
        class FakeTaskRunner:
            add_actor_rollout_worker = MagicMock(return_value=(MagicMock(), MagicMock()))
            add_critic_worker = MagicMock()
            add_reward_model_resource_pool = MagicMock()
            add_ref_policy_worker = MagicMock()
            init_resource_pool_mgr = MagicMock()
            create_rl_dataset = MagicMock()
            create_rl_sampler = MagicMock()

        # Mocked PPO main functions
        def fake_run_ppo(*args, **kwargs):
            return None

        mock_main_ppo = MagicMock()
        mock_main_ppo.TaskRunner = FakeTaskRunner
        mock_main_ppo.create_rl_dataset = FakeTaskRunner.create_rl_dataset
        mock_main_ppo.create_rl_sampler = FakeTaskRunner.create_rl_sampler
        mock_main_ppo.run_ppo = fake_run_ppo

        # Trainer mock
        mock_trainer = MagicMock()
        mock_trainer.main_ppo = mock_main_ppo
        mock_trainer.ppo = MagicMock(reward=mock_reward, utils=mock_ppo_utils)

        # Verl module mock
        mock_verl = MagicMock()
        mock_verl.trainer = mock_trainer
        mock_verl.utils = mock_utils

        # HybridTrainer mock
        mock_hybrid_trainer = MagicMock()
        mock_hybrid_trainer.init_workers = MagicMock()
        mock_hybrid_trainer.fit = MagicMock()
        self.mock_hybrid_trainer = mock_hybrid_trainer

        # Loggers mock
        mock_logger = MagicMock()
        mock_loggers = MagicMock()
        mock_loggers.return_value.get_logger.return_value = mock_logger

        # Patch sys.modules
        self.mock_modules = {
            "ray": mock_ray,
            "verl": mock_verl,
            "verl.trainer": mock_trainer,
            "verl.trainer.main_ppo": mock_main_ppo,
            "verl.trainer.ppo": mock_trainer.ppo,
            "verl.trainer.ppo.reward": mock_reward,
            "verl.trainer.ppo.utils": mock_ppo_utils,
            "verl.utils": mock_utils,
            "verl.utils.fs": mock_fs,
            "verl.utils.dataset": mock_utils.dataset,
            "verl.utils.dataset.rl_dataset": mock_dataset,
            "verl.utils.config": mock_config,
            "verl.utils.hf_processor": mock_hf_processor,
            "verl.utils.hf_tokenizer": mock_hf_tokenizer,
            "aura.trainer.train_adapter.verl.hybrid.ray_trainer": MagicMock(
                HybridTrainer=MagicMock(return_value=mock_hybrid_trainer)
            ),
            "aura.base.log.loggers": MagicMock(Loggers=mock_loggers),
        }

        self.module_patcher = patch.dict(sys.modules, self.mock_modules)
        self.module_patcher.start()

        # Import the module under test inside patched context
        import aura.trainer.train_adapter.verl.hybrid.train_main as tm
        importlib.reload(tm)

        # These unit tests isolate worker orchestration; the real startup guard
        # is exercised separately with CPU-only repository method bodies.
        self.validation_patcher = patch.object(tm, "_validate_hybrid_config")
        self.mock_validate_config = self.validation_patcher.start()

        self.module = tm
        self.mock_tokenizer = mock_hf_tokenizer.return_value
        self.mock_processor = mock_hf_processor.return_value
        self.mock_collate = mock_dataset.collate_fn
        self.HybridTaskRunner = tm.HybridTaskRunner
        self.start_train = tm.start_train
        self.shutdown_trainer_rollout_servers = tm._shutdown_trainer_rollout_servers
        self.shutdown_trainer_dataloaders = tm._shutdown_trainer_dataloaders

    def teardown_method(self):
        """
        Stop all patches and restore original sys.modules.
        """
        patch.stopall()
        sys.modules.clear()
        sys.modules.update(self.original_modules)

    def test_run_full(self):
        """
        Test running HybridTaskRunner.run with a sample config.
        """
        config_dict = {
            "actor_rollout_ref": {
                "model": {"path": "hdfs://test/path", "use_shm": True}
            },
            "data": {
                "train_files": ["hdfs://test/train.parquet"],
                "val_files": ["hdfs://test/validation.parquet"],
                "trust_remote_code": True,
            },
            "reward_model": {"reward_kwargs": {"p": 1}},
            "extras": {"data_loader": {"format": "parquet"}},
        }

        config = OmegaConf.create(config_dict)
        runner = self.HybridTaskRunner()
        runner.role_worker_mapping = {"actor": MagicMock()}

        runner.run(config)

        self.module.create_rl_dataset.assert_has_calls([
            call(config.data.train_files, config.data, self.mock_tokenizer,
                 self.mock_processor, is_train=True, max_samples=-1),
            call(config.data.val_files, config.data, self.mock_tokenizer,
                 self.mock_processor, is_train=False, max_samples=-1),
        ])
        assert self.module.create_rl_dataset.call_count == 2
        trainer_options = self.module.HybridTrainer.call_args.kwargs
        assert trainer_options["collate_fn"] is self.mock_collate
        assert trainer_options["tokenizer"] is self.mock_tokenizer
        assert trainer_options["processor"] is self.mock_processor
        self.mock_hybrid_trainer.init_workers.assert_called_once_with()
        self.mock_hybrid_trainer.fit.assert_called_once_with()

    def test_start_train(self):
        """
        Test start_train function executes without errors.
        """
        self.start_train("local", {"key": "value"}, {"key": "value"}, MagicMock(), MagicMock())

    def test_shutdown_trainer_dataloaders_stops_persistent_workers(self):
        train_iterator = MagicMock()
        val_iterator = MagicMock()
        train_dataloader = SimpleNamespace(_iterator=train_iterator)
        val_dataloader = SimpleNamespace(_iterator=val_iterator)
        trainer = SimpleNamespace(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
        )

        self.shutdown_trainer_dataloaders(trainer)

        train_iterator._shutdown_workers.assert_called_once_with()
        val_iterator._shutdown_workers.assert_called_once_with()
        assert train_dataloader._iterator is None
        assert val_dataloader._iterator is None

    def test_shutdown_trainer_rollout_servers_calls_manager(self):
        rollout_manager = SimpleNamespace(shutdown_servers=MagicMock())
        trainer = SimpleNamespace(async_rollout_manager=rollout_manager)

        self.shutdown_trainer_rollout_servers(trainer)

        rollout_manager.shutdown_servers.assert_called_once_with()

    def test_shutdown_trainer_rollout_servers_ignores_cleanup_failure(self):
        rollout_manager = SimpleNamespace(
            shutdown_servers=MagicMock(side_effect=RuntimeError("cleanup failed"))
        )
        trainer = SimpleNamespace(async_rollout_manager=rollout_manager)

        self.shutdown_trainer_rollout_servers(trainer)

        rollout_manager.shutdown_servers.assert_called_once_with()

    def test_run_cleans_dataloaders_when_training_fails(self):
        train_iterator = MagicMock()
        self.mock_hybrid_trainer.train_dataloader = SimpleNamespace(_iterator=train_iterator)
        self.mock_hybrid_trainer.val_dataloader = SimpleNamespace(_iterator=None)
        self.mock_hybrid_trainer.fit.side_effect = RuntimeError("training failed")

        config = OmegaConf.create(
            {
                "actor_rollout_ref": {"model": {"path": "hdfs://test/path", "use_shm": True}},
                "data": {
                    "train_files": ["hdfs://test/train.parquet"],
                    "val_files": ["hdfs://test/validation.parquet"],
                    "trust_remote_code": True,
                },
            }
        )
        runner = self.HybridTaskRunner()
        runner.role_worker_mapping = {"actor": MagicMock()}

        with pytest.raises(RuntimeError, match="training failed"):
            runner.run(config)

        train_iterator._shutdown_workers.assert_called_once_with()
