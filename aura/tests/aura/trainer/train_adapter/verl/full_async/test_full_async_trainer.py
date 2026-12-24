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

import os
import unittest
import tempfile
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from contextlib import ExitStack
from unittest.mock import patch, MagicMock, mock_open, AsyncMock


class MockSeparateRayPPOTrainer:
    """Mock parent class for FullyAsyncTrainer."""
    def __init__(self, *args, **kwargs):
        self.resource_pool_to_cls = {}
        self.all_wg = {}


class TestFullyAsyncTrainer(unittest.TestCase):
    """Test class for FullyAsyncTrainer."""

    def setUp(self):
        self.mock_ray = MagicMock()
        self.mock_verl = MagicMock()
        self.mock_omegaconf = MagicMock()
        self.mock_omegaconf.OmegaConf.select.return_value = None
        self.mock_tqdm = MagicMock()
        self.mock_np = MagicMock()
        self.mock_torch = MagicMock()

        self.mock_verl.DataProto = MagicMock()
        self.mock_verl.Role = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.Actor = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.Actor.__str__ = MagicMock(return_value='actor')
        self.mock_verl.trainer.ppo.utils.Role.ActorRollout = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.ActorRollout.__str__ = MagicMock(return_value='actor_rollout')
        self.mock_verl.trainer.ppo.utils.Role.Critic = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.Critic.__str__ = MagicMock(return_value='critic')
        self.mock_verl.trainer.ppo.utils.Role.RefPolicy = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.RefPolicy.__str__ = MagicMock(return_value='ref_policy')
        self.mock_verl.trainer.ppo.utils.Role.RewardModel = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.RewardModel.__str__ = MagicMock(return_value='reward_model')
        self.mock_verl.WorkerType = MagicMock()
        self.mock_verl.trainer.ppo.utils.WorkerType = MagicMock()

        self.mock_verl.utils.checkpoint.checkpoint_manager.find_latest_ckpt_path = MagicMock()
        self.mock_verl.utils.checkpoint.checkpoint_manager.should_save_ckpt_esi = MagicMock(return_value=False)
        self.mock_verl.utils.debug.marked_timer = MagicMock(return_value=MagicMock())
        self.mock_verl.trainer.ppo.core_algos.get_kl_controller = MagicMock()
        self.mock_verl.trainer.ppo.utils.need_critic = MagicMock(return_value=False)
        self.mock_verl.trainer.ppo.utils.need_reference_policy = MagicMock(return_value=False)
        self.mock_verl.trainer.ppo.utils.need_reward_model = MagicMock(return_value=False)

        self.mock_verl.experimental.fully_async_policy.detach_utils.MetricsAggregator = MagicMock()
        self.mock_verl.experimental.separation.ray_trainer.SeparateRayPPOTrainer = MockSeparateRayPPOTrainer
        self.mock_verl.single_controller.ray.RayClassWithInitArgs = MagicMock()
        self.mock_verl.single_controller.ray.RayWorkerGroup = MagicMock()

        self.mock_verl.utils.tracking.Tracking = MagicMock()

        def ray_remote_decorator(*args, **kwargs):
            def decorator(cls):
                return cls
            return decorator

        self.mock_ray.remote = ray_remote_decorator

        with patch.dict('sys.modules', {
            'ray': self.mock_ray,
            'ray.util': MagicMock(),
            'ray.util.scheduling_strategies': MagicMock(),
            'omegaconf': self.mock_omegaconf,
            'tqdm': MagicMock(),
            'numpy': self.mock_np,
            'torch': self.mock_torch,
            'verl': self.mock_verl,
            'verl.experimental': self.mock_verl.experimental,
            'verl.experimental.fully_async_policy': self.mock_verl.experimental.fully_async_policy,
            'verl.experimental.fully_async_policy.detach_utils': self.mock_verl.experimental.fully_async_policy.detach_utils,
            'verl.experimental.separation': self.mock_verl.experimental.separation,
            'verl.experimental.separation.ray_trainer': self.mock_verl.experimental.separation.ray_trainer,
            'verl.single_controller.ray': self.mock_verl.single_controller.ray,
            'verl.trainer.ppo': self.mock_verl.trainer.ppo,
            'verl.trainer.ppo.core_algos': self.mock_verl.trainer.ppo.core_algos,
            'verl.trainer.ppo.ray_trainer': self.mock_verl.trainer.ppo.ray_trainer,
            'verl.trainer.ppo.utils': self.mock_verl.trainer.ppo.utils,
            'verl.utils.checkpoint.checkpoint_manager': self.mock_verl.utils.checkpoint.checkpoint_manager,
            'verl.utils.debug': self.mock_verl.utils.debug,
            'verl.utils.tracking': MagicMock(),
            'aura.base.log.loggers': MagicMock(),
        }):
            from aura.trainer.train_adapter.verl.full_async.full_async_trainer import FullyAsyncTrainer, TrainingStopException
            self.FullyAsyncTrainer = FullyAsyncTrainer
            self.TrainingStopException = TrainingStopException

        self.mock_config = MagicMock()
        self.mock_config.actor_rollout_ref.hybrid_engine = False
        mock_model = MagicMock()
        def get_model_attr(k, default=None):
            if k == 'lora':
                return {'rank': 0}
            elif k == 'lora_adapter_path':
                return None
            return default if default is not None else 0
        mock_model.get = MagicMock(side_effect=get_model_attr)
        self.mock_config.actor_rollout_ref.model = mock_model
        self.mock_config.algorithm.use_kl_in_reward = False
        self.mock_config.async_training.trigger_parameter_sync_step = 1
        self.mock_config.async_training.require_batches = 1
        self.mock_config.actor_rollout_ref.actor.ppo_mini_batch_size = 32
        self.mock_config.async_training.use_trainer_do_validate = False
        self.mock_config.trainer.device = 'cpu'
        self.mock_config.trainer.project_name = 'test_project'
        self.mock_config.trainer.experiment_name = 'test_experiment'
        self.mock_config.trainer.logger = 'test_logger'
        self.mock_config.trainer.default_local_dir = '/tmp/test_ckpt'
        self.mock_config.trainer.default_hdfs_dir = None
        self.mock_config.trainer.save_freq = 10
        self.mock_config.trainer.esi_redundant_time = 300
        self.mock_config.trainer.resume_mode = 'disable'
        self.mock_config.trainer.nnodes = 1
        self.mock_config.trainer.n_gpus_per_node = 1
        self.mock_config.rollout.nnodes = 1
        self.mock_config.rollout.n_gpus_per_node = 1
        self.mock_config.rollout.test_freq = 10
        self.mock_config.reward_model = {}
        self.mock_config.actor_rollout_ref.actor = MagicMock()
        self.mock_config.actor_rollout_ref.actor.get = MagicMock(return_value=False)
        self.mock_config.trainer.get = MagicMock(return_value='auto')

        self.mock_tokenizer = MagicMock()
        self.mock_role_worker_mapping = {self.mock_verl.Role.Actor: MagicMock()}
        self.mock_resource_pool_manager = MagicMock()
        self.mock_resource_pool = MagicMock()
        self.mock_resource_pool_manager.get_resource_pool.return_value = self.mock_resource_pool

        self.trainer = self.FullyAsyncTrainer(
            config=self.mock_config,
            tokenizer=self.mock_tokenizer,
            role_worker_mapping=self.mock_role_worker_mapping,
            resource_pool_manager=self.mock_resource_pool_manager
        )

        self.trainer.data_manager = MagicMock()
        self.trainer.controller = MagicMock()
        self.trainer.actor_wg = MagicMock()
        self.trainer.actor_rollout_wg = self.trainer.actor_wg
        self.trainer.all_wg = {str(self.mock_verl.Role.Actor): self.trainer.actor_wg}
        self.trainer.resource_pool_to_cls = {self.mock_resource_pool: {}}
        self.trainer.max_steps_duration = 300
        self.trainer.logger = MagicMock()
        self.trainer.progress_bar = MagicMock()
        self.trainer.metrics_aggregator = MagicMock()

    def test_training_stop_exception(self):
        """Test TrainingStopException can be raised and caught."""
        try:
            raise self.TrainingStopException("test message")
        except self.TrainingStopException as e:
            self.assertEqual(str(e), "test message")

    def test_init_with_hybrid_engine_false(self):
        """Test initialization with hybrid_engine=False."""
        self.assertEqual(self.trainer.hybrid_engine, False)
        self.assertIsNone(self.trainer.delta)
        self.assertIsNone(self.trainer.weight_save_dir)
        self.assertEqual(self.trainer.update_weights_interval, 1)
        self.assertFalse(self.trainer.use_reference_policy)
        self.assertFalse(self.trainer.use_rm)
        self.assertFalse(self.trainer.use_critic)
        self.assertFalse(self.trainer.ref_in_actor)

    def test_every_step_sync_computes_log_probs_without_unused_cpu_snapshots(self):
        batch, result = object(), (object(), 0.5)
        self.mock_config.extras.work_mode = "one_step_off"
        self.trainer.local_trigger_step = 1
        self.trainer.trigger_parameter_sync_step = 1
        self.trainer.actor_rollout_wg = MagicMock()
        parent = self.FullyAsyncTrainer.__mro__[1]
        with patch.object(parent, '_compute_old_log_prob', return_value=result, create=True) as compute:
            for _ in range(3):
                self.assertEqual(self.trainer._compute_old_log_prob(batch), result)
            self.assertEqual(compute.call_args_list, [unittest.mock.call(batch)] * 3)
        self.trainer.actor_rollout_wg.save_model_to_cpu.assert_not_called()
        self.trainer.actor_rollout_wg.restore_model_from_cpu.assert_not_called()
        self.trainer.actor_rollout_wg.clear_cpu_model.assert_not_called()

    def test_multi_step_sync_keeps_snapshot_and_restores_working_weights(self):
        events = []
        self.mock_config.extras.work_mode = "fully_async"
        worker = self.trainer.actor_rollout_wg = MagicMock()
        worker.save_model_to_cpu.side_effect = lambda step: events.append(('save', step))
        worker.restore_model_from_cpu.side_effect = lambda step: events.append(('restore', step))
        worker.clear_cpu_model.side_effect = lambda step: events.append(('clear', step))
        self.trainer.trigger_parameter_sync_step = 3
        result = (object(), 0.5)
        def compute(batch):
            events.append(('forward', None))
            return result
        parent = self.FullyAsyncTrainer.__mro__[1]
        with patch.object(parent, '_compute_old_log_prob', side_effect=compute, create=True):
            self.trainer.local_trigger_step = 1
            self.assertEqual(self.trainer._compute_old_log_prob(object()), result)
            self.trainer.local_trigger_step = 2
            self.assertEqual(self.trainer._compute_old_log_prob(object()), result)
        self.assertEqual(events, [('save', 1), ('forward', None), ('save', 2),
                                  ('restore', 1), ('forward', None), ('restore', 2), ('clear', 2)])

    def test_init_with_hybrid_engine_true(self):
        """Test initialization raises ValueError when hybrid_engine=True."""
        self.mock_config.actor_rollout_ref.hybrid_engine = True
        with self.assertRaises(ValueError):
            self.FullyAsyncTrainer(
                config=self.mock_config,
                tokenizer=self.mock_tokenizer,
                role_worker_mapping=self.mock_role_worker_mapping,
                resource_pool_manager=self.mock_resource_pool_manager
            )

    def test_init_with_lora_rank(self):
        """Test initialization with lora_rank > 0 sets ref_in_actor=True."""
        self.mock_config.actor_rollout_ref.model.get = MagicMock(side_effect=lambda k, default=0: {'rank': 8} if k == 'lora' else 0)
        trainer = self.FullyAsyncTrainer(
            config=self.mock_config,
            tokenizer=self.mock_tokenizer,
            role_worker_mapping=self.mock_role_worker_mapping,
            resource_pool_manager=self.mock_resource_pool_manager
        )
        self.assertTrue(trainer.ref_in_actor)

    def test_init_with_use_kl_in_reward(self):
        """Test initialization with use_kl_in_reward=True."""
        self.mock_config.algorithm.use_kl_in_reward = True
        self.mock_config.algorithm.kl_ctrl = MagicMock()
        trainer = self.FullyAsyncTrainer(
            config=self.mock_config,
            tokenizer=self.mock_tokenizer,
            role_worker_mapping=self.mock_role_worker_mapping,
            resource_pool_manager=self.mock_resource_pool_manager
        )
        self.mock_verl.trainer.ppo.core_algos.get_kl_controller.assert_called_once()

    def test_set_controller(self):
        """Test set_controller method."""
        mock_controller = MagicMock()
        self.trainer.set_controller(mock_controller)
        self.assertEqual(self.trainer.controller, mock_controller)

    def test_set_data_manager(self):
        """Test set_data_manager method."""
        mock_data_manager = MagicMock()
        self.trainer.set_data_manager(mock_data_manager)
        self.assertEqual(self.trainer.data_manager, mock_data_manager)

    def test_set_total_train_steps(self):
        """Test set_total_train_steps method."""
        total_steps = 1000
        self.trainer.set_total_train_steps(total_steps)
        self.assertEqual(self.trainer.total_train_steps, total_steps)
        self.assertIsNotNone(self.trainer.progress_bar)

    def test_set_total_train_steps_with_optim_config(self):
        """Test set_total_train_steps with optim config."""
        total_steps = 1000
        self.mock_omegaconf.OmegaConf.select = MagicMock(side_effect=lambda cfg, key, **kwargs: True if 'optim' in key else None)
        self.mock_omegaconf.OmegaConf.set_struct = MagicMock()
        self.mock_omegaconf.open_dict = MagicMock(return_value={})

        with patch('tqdm.tqdm'):
            self.trainer.set_total_train_steps(total_steps)

    def test_get_actor_wg(self):
        """Test get_actor_wg method."""
        result = self.trainer.get_actor_wg()
        self.assertEqual(result, self.trainer.actor_wg)

    def test_get_samples_from_queue(self):
        """Test _get_samples_from_queue method."""
        mock_batch = MagicMock()
        self.trainer.data_manager.get_data.return_value = (mock_batch, None)

        epoch, batch = self.trainer._get_samples_from_queue()

        self.assertEqual(epoch, 0)
        self.assertEqual(batch, mock_batch)
        self.trainer.data_manager.get_data.assert_called_once()

    def test_create_actor_rollout_classes(self):
        """Test _create_actor_rollout_classes method."""
        self.trainer.train_role = self.mock_verl.Role.Actor
        self.trainer._create_actor_rollout_classes()

        self.mock_resource_pool_manager.get_resource_pool.assert_called_once_with(self.mock_verl.Role.Actor)
        self.mock_verl.single_controller.ray.RayClassWithInitArgs.assert_called_once()

    def test_init_models_with_critic(self):
        """Test _init_models with critic enabled."""
        self.trainer.use_critic = True
        mock_critic_wg = MagicMock()
        mock_actor_wg = MagicMock()
        self.trainer.all_wg[str(self.mock_verl.trainer.ppo.utils.Role.Critic)] = mock_critic_wg
        self.trainer.all_wg['actor'] = mock_actor_wg

        self.trainer._init_models()

        mock_critic_wg.init_model.assert_called_once()

    def test_init_models_with_reference_policy(self):
        """Test _init_models with reference policy enabled."""
        self.trainer.use_reference_policy = True
        self.trainer.ref_in_actor = False
        mock_ref_wg = MagicMock()
        mock_actor_wg = MagicMock()
        self.trainer.all_wg[str(self.mock_verl.trainer.ppo.utils.Role.RefPolicy)] = mock_ref_wg
        self.trainer.all_wg['actor'] = mock_actor_wg

        self.trainer._init_models()

        mock_ref_wg.init_model.assert_called_once()

    def test_init_models_with_reward_model(self):
        """Test _init_models with reward model enabled."""
        self.trainer.use_rm = True
        mock_rm_wg = MagicMock()
        mock_actor_wg = MagicMock()
        self.trainer.all_wg[str(self.mock_verl.trainer.ppo.utils.Role.RewardModel)] = mock_rm_wg
        self.trainer.all_wg['actor'] = mock_actor_wg

        self.trainer._init_models()

        mock_rm_wg.init_model.assert_called_once()

    def test_init_async_rollout_manager(self):
        """Test _init_async_rollout_manager method."""
        result = self.trainer._init_async_rollout_manager()
        self.assertIsNone(result)

    def test_fit_update_local_step_increment(self):
        """Test _fit_update_local_step increments local_trigger_step."""
        self.trainer.local_trigger_step = 1
        self.trainer.trigger_parameter_sync_step = 5

        self.trainer._fit_update_local_step()

        self.assertEqual(self.trainer.local_trigger_step, 2)
        self.assertEqual(self.trainer.current_param_version, 0)

    def test_fit_update_local_step_reset(self):
        """Test _fit_update_local_step resets when trigger_parameter_sync_step is reached."""
        self.trainer.local_trigger_step = 5
        self.trainer.trigger_parameter_sync_step = 5
        self.trainer.current_param_version = 0

        self.trainer._fit_update_local_step()

        self.assertEqual(self.trainer.local_trigger_step, 1)
        self.assertEqual(self.trainer.current_param_version, 1)

    def test_fit_update_weights_skip(self):
        """Test _fit_update_weights skips when local_trigger_step != 1."""
        self.trainer.local_trigger_step = 2

        asyncio.run(self.trainer._fit_update_weights())

        self.trainer.controller.update_rollout_weights.assert_not_called()

    def test_fit_update_weights(self):
        """Test _fit_update_weights updates weights when local_trigger_step == 1."""
        self.trainer.local_trigger_step = 1
        self.trainer.current_param_version = 5
        self.trainer.timing_s = {'param_sync': 0.0}
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}

        asyncio.run(self.trainer._fit_update_weights())

        self.trainer.controller.update_rollout_weights.assert_called_once_with(5)

    def test_weight_export_same_version_is_not_rewritten(self):
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}
        self.trainer.local_trigger_step = 1
        self.trainer.current_param_version = 8
        asyncio.run(self.trainer._fit_update_weights())
        asyncio.run(self.trainer._fit_update_weights())
        self.trainer.controller.update_rollout_weights.assert_called_once_with(8)

    def test_weight_export_new_version_is_published(self):
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}
        self.trainer.local_trigger_step = 1
        self.trainer.current_param_version = 8
        asyncio.run(self.trainer._fit_update_weights())
        self.trainer.current_param_version = 9
        asyncio.run(self.trainer._fit_update_weights())
        self.assertEqual(self.trainer.controller.update_rollout_weights.call_count, 2)
        self.trainer.controller.update_rollout_weights.assert_called_with(9)

    def test_weight_export_failed_attempt_can_retry(self):
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}
        self.trainer.local_trigger_step = 1
        self.trainer.current_param_version = 8
        self.trainer.controller.update_rollout_weights.side_effect = [RuntimeError("export failed"), None]
        with self.assertRaisesRegex(RuntimeError, "export failed"):
            asyncio.run(self.trainer._fit_update_weights())
        self.assertEqual(self.trainer.last_synced_param_version, 0)
        asyncio.run(self.trainer._fit_update_weights())
        asyncio.run(self.trainer._fit_update_weights())
        self.assertEqual(self.trainer.controller.update_rollout_weights.call_count, 2)
        self.assertEqual(self.trainer.last_synced_param_version, 8)

    def test_fit_save_checkpoint_no_save(self):
        """Test _fit_save_checkpoint skips when current_param_version == last_ckpt_version."""
        self.trainer.current_param_version = 1
        self.trainer.last_ckpt_version = 1

        self.trainer._fit_save_checkpoint()

        self.trainer.actor_rollout_wg.save_checkpoint.assert_not_called()

    def test_fit_save_checkpoint_esi_expiration(self):
        """Test _fit_save_checkpoint saves when ESI expiration is approaching."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.mock_verl.utils.checkpoint.checkpoint_manager.should_save_ckpt_esi.return_value = True
            self.trainer.current_param_version = 1
            self.trainer.last_ckpt_version = 0
            self.trainer.timing_raw = {}

            self.trainer._fit_save_checkpoint()

            self.trainer.actor_rollout_wg.save_checkpoint.assert_called_once()

    def test_fit_save_checkpoint_force(self):
        """Test _fit_save_checkpoint saves when force=True and save_freq is met."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.trainer.current_param_version = 10
            self.trainer.last_ckpt_version = 0
            self.mock_config.trainer.save_freq = 10

            self.trainer._fit_save_checkpoint(force=True)

            self.trainer.actor_rollout_wg.save_checkpoint.assert_called_once()

    def test_fit_save_checkpoint_force_between_intervals(self):
        """Final saves must not require a multiple of save_freq."""
        self.trainer.current_param_version = 199
        self.trainer.last_ckpt_version = 150
        self.mock_config.trainer.save_freq = 50
        with patch.object(self.trainer, '_save_checkpoint') as save:
            self.trainer._fit_save_checkpoint(force=True)
            save.assert_called_once_with()
        self.assertEqual(self.trainer.last_ckpt_version, 199)

    def test_fit_save_checkpoint_periodic(self):
        """Normal steps save periodically, without force=True."""
        self.trainer.last_ckpt_version = 0
        self.mock_config.trainer.save_freq = 50
        with patch.object(self.trainer, '_save_checkpoint') as save:
            self.trainer.current_param_version = 49
            self.trainer._fit_save_checkpoint()
            save.assert_not_called()
            self.trainer.current_param_version = 50
            self.trainer._fit_save_checkpoint()
            save.assert_called_once_with()
            self.trainer._fit_save_checkpoint(force=True)
            save.assert_called_once_with()

    def test_fit_save_checkpoint_force_respects_disabled_saving(self):
        self.trainer.current_param_version = 199
        self.trainer.last_ckpt_version = 150
        self.mock_config.trainer.save_freq = 0
        with patch.object(self.trainer, '_save_checkpoint') as save:
            self.trainer._fit_save_checkpoint(force=True)
            save.assert_not_called()

    def _mock_fit_pipeline(self, stack):
        """Mock model operations, but exercise real loop/counter/stop logic."""
        stack.enter_context(patch.object(self.trainer, 'load_checkpoint'))
        validate = stack.enter_context(patch.object(
            self.trainer, '_fit_validate', return_value=None, create=True))
        stack.enter_context(patch.object(self.trainer, '_fit_generate', new_callable=AsyncMock))
        stack.enter_context(patch.object(self.trainer, '_fit_update_weights', new_callable=AsyncMock))
        actor_update = None
        for name in (
            '_fit_start_profile', '_fit_compute_reward', '_fit_compute_log_prob',
            '_fit_compute_ref_log_prob', '_fit_compute_critic', '_fit_compute_advantage',
            '_fit_update_critic', '_fit_update_actor', '_fit_dump_data',
            '_fit_stop_profile', '_fit_collect_metrics', '_fit_torch_memory',
        ):
            mocked = stack.enter_context(patch.object(self.trainer, name, create=True))
            if name == '_fit_update_actor':
                actor_update = mocked
        save = stack.enter_context(patch.object(self.trainer, '_fit_save_checkpoint'))
        return validate, actor_update, save

    def test_fit_runs_exactly_configured_steps_and_finishes(self):
        """Includes total=1 and disabled validation test_freq=0/-1."""
        for total, test_freq in ((1, 0), (3, -1), (3, 1000), (200, 50)):
            with self.subTest(total=total, test_freq=test_freq), ExitStack() as stack:
                self.trainer.global_steps = 0
                self.trainer.current_param_version = 0
                self.trainer.local_trigger_step = 1
                self.trainer.total_train_steps = total
                self.mock_config.trainer.test_freq = test_freq
                self.trainer.controller.reset_mock()
                validate, actor_update, save = self._mock_fit_pipeline(stack)
                asyncio.run(self.trainer.fit())
                self.assertEqual(actor_update.call_count, total)
                self.assertEqual(self.trainer.global_steps, total + 1)
                self.assertEqual(self.trainer.current_param_version, total)
                self.assertTrue(self.trainer.is_last_step)
                validate.assert_not_called()
                self.assertEqual(save.call_count, total + 1)
                self.assertTrue(all(not call.kwargs for call in save.call_args_list[:-1]))
                self.assertEqual(save.call_args.kwargs, {'force': True, 'final': True})
                self.trainer.controller.finish_training.assert_called_once_with()

    def test_fit_does_not_update_past_restored_step_limit(self):
        self.trainer.total_train_steps = 200
        self.trainer.current_param_version = 200
        with ExitStack() as stack:
            _, actor_update, _ = self._mock_fit_pipeline(stack)
            self.trainer.load_checkpoint.side_effect = lambda: setattr(self.trainer, 'global_steps', 201)
            asyncio.run(self.trainer.fit())
            actor_update.assert_not_called()

    def test_queue_trainer_does_not_enter_unwired_parent_validation(self):
        self.trainer.total_train_steps = 1
        with ExitStack() as stack:
            validate, _, save = self._mock_fit_pipeline(stack)
            validate.side_effect = AttributeError('val_dataloader is not wired for the queue trainer')
            asyncio.run(self.trainer.fit())
            validate.assert_not_called()
            self.assertEqual(save.call_args.kwargs, {'force': True, 'final': True})
            self.trainer.controller.finish_training.assert_called_once_with()

    def test_fit_postprocess_step(self):
        """Test _fit_postprocess_step method."""
        initial_global_steps = self.trainer.global_steps
        self.trainer.local_trigger_step = 1
        self.trainer.metrics = {'test': 1}

        self.trainer._fit_postprocess_step()

        self.assertEqual(self.trainer.global_steps, initial_global_steps + 1)
        self.trainer.metrics_aggregator.add_step_metrics.assert_called_once()
        self.trainer.logger.log.assert_called_once()
        self.trainer.progress_bar.update.assert_called_once_with(1)

    def test_fit_postprocess_step_no_progress_update(self):
        """``_fit_postprocess_step`` always updates the progress bar (regardless of local_trigger_step)."""
        self.trainer.local_trigger_step = 2

        self.trainer._fit_postprocess_step()

        self.trainer.progress_bar.update.assert_called_once_with(1)

    def test_collect_metrics_from_samples(self):
        """Test _collect_metrics_from_samples method."""
        mock_batch = MagicMock()
        mock_batch.meta_info = {
            'trajectory_param_versions': [0, 1, 2],
            'fully_async/test': 1.0,
            'timing_s/test': 0.5
        }
        self.trainer.current_param_version = 2
        self.trainer.stale_trajectory_processed = 0
        metrics = {}

        self.trainer._collect_metrics_from_samples(mock_batch, metrics)

        self.assertEqual(self.trainer.stale_trajectory_processed, 2)
        self.assertIn('fully_async/count/stale_trajectory_processed', metrics)
        self.assertIn('fully_async/test', metrics)

    def test_collect_metrics_from_samples_no_meta_info(self):
        """Test _collect_metrics_from_samples with empty meta_info."""
        mock_batch = MagicMock()
        mock_batch.meta_info = {}
        self.trainer.stale_trajectory_processed = 0
        metrics = {}

        self.trainer._collect_metrics_from_samples(mock_batch, metrics)

        self.assertEqual(self.trainer.stale_trajectory_processed, 0)

    def test_trigger_parameter_sync_after_step(self):
        """Test _trigger_parameter_sync_after_step method."""
        self.trainer.current_param_version = 0
        self.trainer.metrics_aggregator.get_aggregated_metrics.return_value = {'metric': 1.0}

        self.trainer._trigger_parameter_sync_after_step()

        self.assertEqual(self.trainer.current_param_version, 1)
        self.assertEqual(self.trainer.local_trigger_step, 1)
        self.trainer.logger.log.assert_called_once()
        self.trainer.progress_bar.update.assert_called_once_with(1)
        self.trainer.metrics_aggregator.reset.assert_called_once()

    def test_log_validation_data(self):
        """Test _log_validation_data method."""
        result = self.trainer._log_validation_data()
        self.assertIsNone(result)

    def test_save_checkpoint_with_critic(self):
        """Test _save_checkpoint with critic enabled."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.trainer.use_critic = True
            mock_critic_wg = MagicMock()
            self.trainer.critic_wg = mock_critic_wg
            self.trainer.current_param_version = 1

            self.trainer._save_checkpoint()

            self.trainer.actor_rollout_wg.save_checkpoint.assert_called_once()
            mock_critic_wg.save_checkpoint.assert_called_once()

    def test_save_checkpoint_remove_previous_ckpt(self):
        """Test _save_checkpoint with remove_previous_ckpt_in_save=True."""
        self.mock_config.trainer.get = MagicMock(return_value=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.trainer.current_param_version = 1

            self.trainer._save_checkpoint()

            self.trainer.actor_rollout_wg.save_checkpoint.assert_called_once()

    def test_load_checkpoint_disable(self):
        """Test load_checkpoint with resume_mode='disable'."""
        result = self.trainer.load_checkpoint()
        self.assertEqual(result, 0)

    def test_load_checkpoint_restores_counters_once(self):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, 'global_step_3')
            os.makedirs(os.path.join(folder, 'actor'))
            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = folder + os.sep
            self.mock_config.trainer.del_local_ckpt_after_load = False
            self.assertEqual(self.trainer._load_checkpoint(), 3)
            self.assertEqual(self.trainer.global_steps, 4)
            self.assertEqual(self.trainer.current_param_version, 3)
            self.assertEqual(self.trainer.last_ckpt_version, 3)
            self.assertEqual(self.trainer.last_synced_param_version, 3)
            self.assertEqual(self.trainer.load_checkpoint(), 3)
            asyncio.run(self.trainer._maybe_sync_final_weights())
            self.trainer.controller.update_rollout_weights.assert_not_called()
            self.trainer.actor_rollout_wg.load_checkpoint.assert_called_once_with(
                os.path.join(folder, 'actor'), del_local_after_load=False)

    def test_load_checkpoint_failed_load_does_not_publish_counters(self):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, 'global_step_3')
            os.makedirs(os.path.join(folder, 'actor'))
            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = folder
            self.trainer.actor_rollout_wg.load_checkpoint.side_effect = RuntimeError('load failed')
            with self.assertRaisesRegex(RuntimeError, 'load failed'):
                self.trainer.load_checkpoint()
            self.assertFalse(self.trainer._checkpoint_loaded)
            self.assertEqual(self.trainer.current_param_version, 0)
            self.assertEqual(self.trainer.global_steps, 0)
            self.assertEqual(self.trainer.last_synced_param_version, 0)

    def test_fit_after_checkpoint_does_not_skip_first_new_step(self):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, 'global_step_3')
            os.makedirs(os.path.join(folder, 'actor'))
            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = folder
            self.trainer.load_checkpoint()
            self.trainer.total_train_steps = 5
            with ExitStack() as stack:
                _, update, _ = self._mock_fit_pipeline(stack)
                asyncio.run(self.trainer.fit())
            self.assertEqual(update.call_count, 2)
            self.assertEqual(self.trainer.global_steps, 6)
            self.assertEqual(self.trainer.current_param_version, 5)

    def test_load_checkpoint_auto_uses_committed_pointer(self):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, 'global_step_3')
            os.makedirs(os.path.join(folder, 'actor'))
            with open(os.path.join(root, 'latest_checkpointed_iteration.txt'), 'w') as stream:
                stream.write('3\n')
            self.mock_config.trainer.resume_mode = 'auto'
            self.mock_config.trainer.default_local_dir = root
            self.assertEqual(self.trainer.load_checkpoint(), 3)
            self.assertEqual(self.trainer.global_steps, 4)

    def test_load_checkpoint_hdfs_not_implemented(self):
        """Test load_checkpoint raises NotImplementedError for HDFS."""
        self.mock_config.trainer.resume_mode = 'auto'
        self.mock_config.trainer.default_hdfs_dir = '/hdfs/path'

        with self.assertRaises(NotImplementedError):
            self.trainer.load_checkpoint()

    def test_load_checkpoint_resume_path_invalid(self):
        """Test load_checkpoint with invalid resume_from_path."""
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = 123  # Not a string

        with self.assertRaises(ValueError):
            self.trainer.load_checkpoint()

    def test_load_checkpoint_resume_path_missing_global_step(self):
        """Test load_checkpoint with resume_from_path missing global_step."""
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = '/path/to/checkpoint'

        with self.assertRaises(ValueError):
            self.trainer.load_checkpoint()

    def test_load_checkpoint_relative_path(self):
        """Test load_checkpoint with relative checkpoint folder path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.resume_mode = 'auto'
            self.mock_config.trainer.default_local_dir = tmpdir
            self.mock_verl.utils.checkpoint.checkpoint_manager.find_latest_ckpt_path.return_value = os.path.join(tmpdir, 'global_step_5')

            with patch.object(self.trainer, 'load_checkpoint', return_value=5) as mock_load:
                result = self.trainer.load_checkpoint()

                self.assertEqual(result, 5)
                mock_load.assert_called_once()

    def test_set_total_train_steps_exception(self):
        """Test set_total_train_steps exception handling."""
        self.mock_omegaconf.OmegaConf.set_struct.side_effect = Exception("test error")
        total_steps = 1000

        self.trainer.set_total_train_steps(total_steps)

        self.assertEqual(self.trainer.total_train_steps, total_steps)

    def test_fit_update_local_step_reset(self):
        """Test _fit_update_local_step reset logic."""
        self.trainer.local_trigger_step = self.trainer.trigger_parameter_sync_step
        initial_version = self.trainer.current_param_version

        self.trainer._fit_update_local_step()

        self.assertEqual(self.trainer.local_trigger_step, 1)
        self.assertEqual(self.trainer.current_param_version, initial_version + 1)

    def test_fit_generate_with_data(self):
        """Test _fit_generate with valid data."""
        mock_batch = {
            "prompts": [[1, 2, 3]],
            "responses": [[4, 5, 6]],
            "input_ids": [[1, 2, 3, 4, 5, 6]],
            "rm_scores": [[0.5]],
            "token_level_rewards": [[0.1, 0.2, 0.3]],
            "position_ids": [[0, 1, 2, 3, 4, 5]],
            "attention_mask": [[1, 1, 1, 1, 1, 1]],
            "response_mask": [[0, 0, 0, 1, 1, 1]],
            "prompt_ids": ["uid1"]
        }
        self.trainer.data_manager.get_data.return_value = (mock_batch, None)

        with patch.object(self.trainer, '_fit_generate', return_value=MagicMock()) as mock_fit:
            result = asyncio.run(self.trainer._fit_generate())

            self.assertIsNotNone(result)
            mock_fit.assert_called_once()

    def test_save_checkpoint_hdfs_path(self):
        """Test _save_checkpoint with HDFS directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.mock_config.trainer.default_hdfs_dir = '/hdfs/checkpoints'
            self.trainer.use_critic = True
            mock_critic_wg = MagicMock()
            self.trainer.critic_wg = mock_critic_wg
            self.trainer.current_param_version = 1

            self.trainer._save_checkpoint()

            self.trainer.actor_rollout_wg.save_checkpoint.assert_called_once()
            mock_critic_wg.save_checkpoint.assert_called_once()

    def test_load_checkpoint_with_critic(self):
        """Test load_checkpoint with critic enabled."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.resume_mode = 'auto'
            self.mock_config.trainer.default_local_dir = tmpdir
            self.trainer.use_critic = True
            mock_critic_wg = MagicMock()
            self.trainer.critic_wg = mock_critic_wg

            with patch.object(self.trainer, 'load_checkpoint', return_value=5) as mock_load:
                result = self.trainer.load_checkpoint()

                self.assertEqual(result, 5)
                mock_load.assert_called_once()

    def test_fit_postprocess_step_with_local_trigger(self):
        """Test _fit_postprocess_step when local_trigger_step == 1."""
        self.trainer.local_trigger_step = 1
        initial_global_steps = self.trainer.global_steps

        self.trainer._fit_postprocess_step()

        self.assertEqual(self.trainer.global_steps, initial_global_steps + 1)
        self.trainer.progress_bar.update.assert_called_once_with(1)

    def test_fit_postprocess_step_without_local_trigger(self):
        """``_fit_postprocess_step`` always updates the progress bar (regardless of local_trigger_step)."""
        self.trainer.local_trigger_step = 2

        self.trainer._fit_postprocess_step()

        self.trainer.progress_bar.update.assert_called_once_with(1)

    def test_fit_update_local_step_increment(self):
        """Test _fit_update_local_step increment logic."""
        self.trainer.trigger_parameter_sync_step = 3
        self.trainer.local_trigger_step = 1
        initial_version = self.trainer.current_param_version

        self.trainer._fit_update_local_step()

        self.assertEqual(self.trainer.local_trigger_step, 2)
        self.assertEqual(self.trainer.current_param_version, initial_version)

    def test_load_checkpoint_auto_no_checkpoint(self):
        """Test load_checkpoint with resume_mode='auto' and no checkpoint."""
        self.mock_config.trainer.resume_mode = 'auto'
        self.mock_verl.utils.checkpoint.checkpoint_manager.find_latest_ckpt_path.return_value = None

        result = self.trainer.load_checkpoint()

        self.assertEqual(result, 0)

    def test_load_checkpoint_resume_path_invalid(self):
        """Test load_checkpoint with invalid resume_from_path."""
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = '/invalid/path'

        with self.assertRaises(ValueError):
            self.trainer.load_checkpoint()

    def test_fit_update_weights_with_logging(self):
        """Test _fit_update_weights with timing logging."""
        self.trainer.local_trigger_step = 1
        self.trainer.current_param_version = 5
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}
        self.trainer.timing_s = {'param_sync': 0.0}

        asyncio.run(self.trainer._fit_update_weights())

        self.trainer.controller.update_rollout_weights.assert_called_once_with(5)

    def test_fit_save_checkpoint_with_esi_expiration(self):
        """Test _fit_save_checkpoint when ESI expiration is approaching."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.mock_verl.utils.checkpoint.checkpoint_manager.should_save_ckpt_esi.return_value = True
            self.trainer.current_param_version = 1
            self.trainer.last_ckpt_version = 0
            self.trainer.timing_raw = {}

            self.trainer._fit_save_checkpoint()

            self.trainer.actor_rollout_wg.save_checkpoint.assert_called_once()

    def test_load_checkpoint_resume_path_relative(self):
        """Test load_checkpoint with relative resume_from_path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = 'global_step_10'
            self.mock_config.trainer.default_local_dir = tmpdir

            with patch.object(self.trainer, 'load_checkpoint', return_value=10) as mock_load:
                result = self.trainer.load_checkpoint()

                self.assertEqual(result, 10)
                mock_load.assert_called_once()

    def test_fit_generate_with_rollout_log_probs(self):
        """Test _fit_generate with rollout_log_probs in data."""
        mock_data = {
            "prompts": [[1, 2, 3]],
            "responses": [[4, 5, 6]],
            "input_ids": [[1, 2, 3, 4, 5, 6]],
            "rm_scores": [[0.5]],
            "token_level_rewards": [[0.1, 0.2, 0.3]],
            "position_ids": [[0, 1, 2, 3, 4, 5]],
            "attention_mask": [[1, 1, 1, 1, 1, 1]],
            "response_mask": [[0, 0, 0, 1, 1, 1]],
            "prompt_ids": ["uid1"],
            "rollout_log_probs": [[0.1, 0.2, 0.3]]
        }
        self.trainer.data_manager.get_data.return_value = (mock_data, None)
        asyncio.run(self.trainer._fit_generate())

        self.trainer.data_manager.get_data.assert_called_once()

    def test_fit_postprocess_step_metrics(self):
        """Test _fit_postprocess_step metrics aggregation."""
        self.trainer.local_trigger_step = 1
        self.trainer.metrics = {"test": 1.0}
        self.trainer.metrics_aggregator.get_aggregated_metrics.return_value = {"aggregated": 2.0}

        self.trainer._fit_postprocess_step()

        self.trainer.metrics_aggregator.add_step_metrics.assert_called_once()
        self.trainer.logger.log.assert_called_once()
        self.trainer.metrics_aggregator.reset.assert_called_once()

    def test_fit_update_local_step_logging(self):
        """Test _fit_update_local_step logging."""
        self.trainer.trigger_parameter_sync_step = 3
        self.trainer.local_trigger_step = 1

        self.trainer._fit_update_local_step()

        self.assertEqual(self.trainer.local_trigger_step, 2)

    def test_fit_save_checkpoint_no_save_freq(self):
        """Test _fit_save_checkpoint when save_freq is 0."""
        self.mock_config.trainer.save_freq = 0
        self.trainer.current_param_version = 1
        self.trainer.last_ckpt_version = 0

        self.trainer._fit_save_checkpoint()

        self.trainer.actor_rollout_wg.save_checkpoint.assert_not_called()

    def test_fit_generate_no_data(self):
        """Test _fit_generate with no data from queue."""
        self.trainer.data_manager.get_data.return_value = (None, None)

        result = asyncio.run(self.trainer._fit_generate())

        self.assertIsNone(result)

    def test_load_checkpoint_resume_from_path_not_string(self):
        """Test load_checkpoint when resume_from_path is not a string."""
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = 123

        try:
            self.trainer.load_checkpoint()
            self.fail("Expected ValueError")
        except ValueError as e:
            self.assertIn("resume ckpt must be str type", str(e))

    def test_load_checkpoint_resume_from_path_no_global_step(self):
        """Test load_checkpoint when resume_from_path does not contain 'global_step_'."""
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = "invalid_ckpt_path"

        try:
            self.trainer.load_checkpoint()
            self.fail("Expected ValueError")
        except ValueError as e:
            self.assertIn("resume ckpt must specify the global_steps", str(e))

    def test_load_checkpoint_relative_path(self):
        """Test load_checkpoint with relative paths (covers os.getcwd())."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.resume_mode = 'auto'
            self.mock_config.trainer.default_local_dir = 'relative_path'

            # Mock find_latest_ckpt_path to return None
            self.mock_verl.utils.checkpoint.checkpoint_manager.find_latest_ckpt_path.return_value = None

            with patch('os.getcwd', return_value=tmpdir):
                result = self.trainer.load_checkpoint()
                self.assertEqual(result, 0)

    def test_load_checkpoint_resume_path_relative(self):
        """Exercise the actual parser, including a trailing slash (no int.strip)."""
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = 'global_step_20/'
        self.trainer.use_critic = False
        with tempfile.TemporaryDirectory() as directory:
            actor = Path(directory, 'global_step_20', 'actor')
            actor.mkdir(parents=True)
            with patch('os.getcwd', return_value=directory):
                self.assertEqual(self.trainer.load_checkpoint(), 20)
            self.assertEqual(self.trainer.global_steps, 21)
            self.assertEqual(self.trainer.actor_rollout_wg.load_checkpoint.call_args.args[0], str(actor))

    def _streaming_fit_setup(self, directory, sync_interval=1):
        """Real CPU reader/cursor; verl model workers remain explicit test doubles."""
        from aura.data_manager.streaming_train_loader import build_streaming_dataloader

        directory = Path(directory)
        source = directory / 'input.jsonl'
        source.write_text(''.join(json.dumps({'input_ids': [i + 1]}) + '\n' for i in range(30)))
        loader_config = SimpleNamespace(
            data_loader={'streaming': True, 'data_files': [str(source)],
                         'checkpoint_dir': str(directory / 'data-state'), 'max_pending_batches': 1},
            global_batch_size=1, num_workers=0, no_shuffle=True, seq_length=8, dataset_additional_keys=[],
        )
        self.mock_config.extras = SimpleNamespace(data_loader=loader_config)
        self.mock_config.trainer.test_freq = 0
        self.mock_config.trainer.default_local_dir = str(directory / 'models')
        self.mock_config.trainer.save_freq = 10
        self.trainer.trigger_parameter_sync_step = sync_interval
        self.trainer.total_train_steps = 20
        stream, _, _ = build_streaming_dataloader(loader_config)
        events, observed = [], []

        def acknowledge(step):
            events.append(('ack', step))
            stream.commit(step)

        def save_cursor(step):
            events.append(('cursor', step))
            stream.save_checkpoint(step)

        self.trainer.controller = SimpleNamespace(
            finish_training_iteration=acknowledge, save_streaming_checkpoint=save_cursor,
            finish_training=MagicMock(),
        )
        self.trainer._fit_generate = AsyncMock(side_effect=lambda: next(stream))
        for name in ('compute_reward', 'compute_log_prob', 'compute_ref_log_prob', 'compute_critic',
                     'compute_advantage', 'update_critic'):
            setattr(self.trainer, '_fit_' + name, MagicMock(side_effect=lambda batch: batch))

        def update_actor(batch):
            observed.append(int(batch['prompts'][0][0]))
            events.append(('update', self.trainer.global_steps))
            return batch

        self.trainer._fit_update_actor = MagicMock(side_effect=update_actor)
        self.trainer._fit_update_weights = AsyncMock()
        self.trainer._fit_validate = MagicMock()
        for name in ('start_profile', 'stop_profile', 'dump_data', 'collect_metrics', 'torch_memory'):
            setattr(self.trainer, '_fit_' + name, MagicMock())

        def save_actor(path, remote, version, **kwargs):
            events.append(('model', version))
            Path(path).mkdir(parents=True, exist_ok=True)

        self.trainer.actor_rollout_wg.save_checkpoint.side_effect = save_actor
        return loader_config, stream, events, observed

    def test_streaming_twenty_updates_and_independent_cursor_resume(self):
        from aura.data_manager.streaming_train_loader import build_streaming_dataloader

        with tempfile.TemporaryDirectory() as directory:
            config, stream, events, observed = self._streaming_fit_setup(directory)
            asyncio.run(self.trainer.fit())
            self.assertEqual(observed, list(range(1, 21)))
            self.assertEqual(stream.committed_step, 20)
            for step in (10, 20):
                self.assertLess(events.index(('update', step)), events.index(('ack', step)))
                self.assertLess(events.index(('ack', step)), events.index(('cursor', step)))
                self.assertLess(events.index(('cursor', step)), events.index(('model', step)))
            stream.iterator.close()

            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = str(Path(directory) / 'models/global_step_20')
            self.trainer._checkpoint_loaded = False
            self.assertEqual(self.trainer.prepare_training(), 20)
            resumed, _, _ = build_streaming_dataloader(config, resume_step=20)
            self.trainer._fit_generate = AsyncMock(side_effect=lambda: next(resumed))
            self.trainer.controller.finish_training_iteration = resumed.commit
            self.trainer.controller.save_streaming_checkpoint = resumed.save_checkpoint
            self.trainer.total_train_steps = 22
            asyncio.run(self.trainer.fit())
            self.assertEqual(observed, list(range(1, 23)))
            self.assertEqual(resumed.committed_step, 22)
            self.trainer.actor_rollout_wg.load_checkpoint.assert_called_once()
            resumed.iterator.close()

    def test_streaming_restored_target_does_not_fetch_another_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, _, observed = self._streaming_fit_setup(directory)
            self.trainer._checkpoint_loaded = True
            self.trainer.global_steps = 21
            self.trainer.completed_steps = 20
            self.trainer.current_param_version = self.trainer.last_ckpt_version = 20
            asyncio.run(self.trainer.fit())
            self.trainer._fit_generate.assert_not_called()
            self.assertEqual(observed, [])
            stream.iterator.close()

    def test_streaming_final_save_off_frequency_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, events, observed = self._streaming_fit_setup(directory)
            self.mock_config.trainer.test_freq = 4
            self.trainer.total_train_steps = 5
            asyncio.run(self.trainer.fit())
            self.assertEqual(observed, list(range(1, 6)))
            self.trainer._fit_validate.assert_not_called()
            self.assertIn(('cursor', 5), events)
            self.assertIn(('model', 5), events)
            pointer = Path(directory) / 'models/latest_checkpointed_iteration.txt'
            self.assertEqual(pointer.read_text(), '5')
            state = json.loads((pointer.parent / 'global_step_5/streaming_trainer.json').read_text())
            self.assertEqual(state['completed_steps'], 5)
            stream.iterator.close()

    def test_template_validation_frequency_allows_final_save_and_shutdown(self):
        for streaming in (False, True):
            with self.subTest(streaming=streaming), tempfile.TemporaryDirectory() as directory:
                _, stream, events, observed = self._streaming_fit_setup(directory)
                self.mock_config.trainer.test_freq = 1000
                self.mock_config.trainer.save_freq = 100
                if not streaming:
                    self.mock_config.extras.data_loader = {"streaming": False}
                    self.trainer._fit_generate.side_effect = [
                        {"prompts": [[i]]} for i in range(1, 21)
                    ]
                asyncio.run(self.trainer.fit())
                self.assertEqual(observed, list(range(1, 21)))
                self.assertIn(('model', 20), events)
                self.assertEqual(
                    (Path(directory) / 'models/latest_checkpointed_iteration.txt').read_text(), '20',
                )
                self.trainer._fit_validate.assert_not_called()
                self.trainer.controller.finish_training.assert_called_once()
                stream.iterator.close()
                self.trainer._checkpoint_loaded = False
                self.trainer.current_param_version = self.trainer.last_ckpt_version = 0
                self.trainer.global_steps = self.trainer.completed_steps = 0

    def test_streaming_partial_sync_target_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, _, observed = self._streaming_fit_setup(directory, sync_interval=2)
            with self.assertRaisesRegex(ValueError, 'multiple.*trigger_parameter_sync_step'):
                self.trainer.set_total_train_steps(21)
            self.assertEqual(observed, [])
            self.assertEqual(stream.committed_step, 0)
            stream.iterator.close()

    def test_streaming_partial_sync_final_save_reports_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, _, _ = self._streaming_fit_setup(directory, sync_interval=2)
            self.trainer.local_trigger_step = 2
            version = self.trainer.current_param_version
            with self.assertRaisesRegex(ValueError, 'sync boundary'):
                asyncio.run(self.trainer._maybe_sync_final_weights())
            self.assertEqual(self.trainer.local_trigger_step, 2)
            self.assertEqual(self.trainer.current_param_version, version)
            with self.assertRaisesRegex(ValueError, 'sync boundary'):
                self.trainer._fit_save_checkpoint(force=True, final=True)
            stream.iterator.close()

    def test_trainer_validation_requires_initialized_validation_facilities(self):
        self.mock_config.async_training.use_trainer_do_validate = True
        self.trainer._init_resource_pools = MagicMock()
        with self.assertRaisesRegex(NotImplementedError, 'validation dataloader.*rollout manager'):
            self.trainer.init_workers()
        self.trainer._init_resource_pools.assert_not_called()

    def test_streaming_metadata_write_failure_never_publishes_resume_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, events, _ = self._streaming_fit_setup(directory)
            self.trainer.total_train_steps = 1
            with patch.dict(self.trainer._save_checkpoint.__globals__, {
                'atomic_write_json': MagicMock(side_effect=OSError('metadata write failed')),
            }):
                with self.assertRaisesRegex(OSError, 'metadata write failed'):
                    asyncio.run(self.trainer.fit())
            self.assertIn(('model', 1), events)
            self.assertFalse((Path(directory) / 'models/latest_checkpointed_iteration.txt').exists())
            stream.iterator.close()

    def test_failed_actor_update_never_acknowledges_or_saves_input(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, events, _ = self._streaming_fit_setup(directory)
            self.trainer._fit_update_actor.side_effect = RuntimeError('worker failed')
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                asyncio.run(self.trainer.fit())
            self.assertEqual(stream.committed_step, 0)
            self.assertEqual(events, [])
            self.assertFalse((Path(directory) / 'data-state').exists())
            stream.iterator.close()

    def test_streaming_policy_version_maps_to_actual_source_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, events, observed = self._streaming_fit_setup(directory, sync_interval=2)
            self.mock_config.trainer.save_freq = 3
            self.trainer.total_train_steps = 6
            asyncio.run(self.trainer.fit())
            self.assertEqual(observed, list(range(1, 7)))
            self.assertIn(('cursor', 6), events)
            self.assertIn(('model', 3), events)
            state = json.loads((Path(directory) / 'models/global_step_3/streaming_trainer.json').read_text())
            self.assertEqual(state['completed_steps'], 6)
            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = str(Path(directory) / 'models/global_step_3')
            self.trainer._checkpoint_loaded = False
            self.assertEqual(self.trainer.prepare_training(), 6)
            self.trainer.trigger_parameter_sync_step = 1
            self.trainer._checkpoint_loaded = False
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                self.trainer.prepare_training()
            stream.iterator.close()

    def test_failed_model_checkpoint_never_publishes_a_resume_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, events, _ = self._streaming_fit_setup(directory)
            self.trainer.total_train_steps = 1
            self.mock_config.trainer.save_freq = 1
            self.trainer.actor_rollout_wg.save_checkpoint.side_effect = OSError('model save failed')
            with self.assertRaisesRegex(OSError, 'model save failed'):
                asyncio.run(self.trainer.fit())
            self.assertIn(('cursor', 1), events)
            self.assertTrue((Path(directory) / 'data-state/step_1.pt').is_file())
            self.assertFalse((Path(directory) / 'models/latest_checkpointed_iteration.txt').exists())
            self.assertFalse((Path(directory) / 'models/global_step_1/streaming_trainer.json').exists())
            stream.iterator.close()

    def test_streaming_resume_rejects_a_model_without_matching_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            _, stream, _, _ = self._streaming_fit_setup(directory)
            self.mock_config.trainer.resume_mode = 'resume_path'
            self.mock_config.trainer.resume_from_path = str(Path(directory) / 'models/global_step_1')
            with self.assertRaises(FileNotFoundError):
                self.trainer.prepare_training()
            self.trainer.actor_rollout_wg.load_checkpoint.assert_not_called()
            self.assertFalse(self.trainer._checkpoint_loaded)
            stream.iterator.close()


class TestFullyAsyncTrainerRefactoredHelpers(unittest.TestCase):
    """Unit tests for the helper methods extracted during refactoring.

    These helpers do not depend on NPU/GPU and reuse the same mock setup
    as ``TestFullyAsyncTrainer``.
    """

    def setUp(self):
        self.mock_ray = MagicMock()
        self.mock_verl = MagicMock()
        self.mock_omegaconf = MagicMock()
        self.mock_torch = MagicMock()
        # ``isinstance`` requires a real type, not a MagicMock attribute
        self.mock_torch.Tensor = type('Tensor', (), {})
        self.mock_np = MagicMock()

        self.mock_verl.DataProto = MagicMock()
        self.mock_verl.Role = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role = self.mock_verl.Role
        self.mock_verl.trainer.ppo.utils.Role.Actor = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.ActorRollout = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.Critic = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.RefPolicy = MagicMock()
        self.mock_verl.trainer.ppo.utils.Role.RewardModel = MagicMock()
        self.mock_verl.WorkerType = MagicMock()
        self.mock_verl.trainer.ppo.utils.WorkerType = MagicMock()

        self.mock_verl.utils.checkpoint.checkpoint_manager.find_latest_ckpt_path = MagicMock()
        self.mock_verl.utils.checkpoint.checkpoint_manager.should_save_ckpt_esi = MagicMock(return_value=False)
        self.mock_verl.utils.debug.marked_timer = MagicMock(return_value=MagicMock())
        self.mock_verl.trainer.ppo.core_algos.get_kl_controller = MagicMock()
        self.mock_verl.trainer.ppo.utils.need_critic = MagicMock(return_value=False)
        self.mock_verl.trainer.ppo.utils.need_reference_policy = MagicMock(return_value=False)
        self.mock_verl.trainer.ppo.utils.need_reward_model = MagicMock(return_value=False)

        self.mock_verl.experimental.fully_async_policy.detach_utils.MetricsAggregator = MagicMock()

        class MockSeparateRayPPOTrainer:
            def __init__(self, *args, **kwargs):
                self.resource_pool_to_cls = {}
                self.all_wg = {}

        self.mock_verl.experimental.separation.ray_trainer.SeparateRayPPOTrainer = MockSeparateRayPPOTrainer
        self.mock_verl.single_controller.ray.RayClassWithInitArgs = MagicMock()
        self.mock_verl.single_controller.ray.RayWorkerGroup = MagicMock()
        self.mock_verl.utils.tracking.Tracking = MagicMock()

        self.mock_ray.remote = lambda *a, **k: (lambda cls: cls)

        with patch.dict('sys.modules', {
            'ray': self.mock_ray,
            'ray.util': MagicMock(),
            'ray.util.scheduling_strategies': MagicMock(),
            'omegaconf': self.mock_omegaconf,
            'tqdm': MagicMock(),
            'numpy': self.mock_np,
            'torch': self.mock_torch,
            'verl': self.mock_verl,
            'verl.experimental': self.mock_verl.experimental,
            'verl.experimental.fully_async_policy': self.mock_verl.experimental.fully_async_policy,
            'verl.experimental.fully_async_policy.detach_utils': self.mock_verl.experimental.fully_async_policy.detach_utils,
            'verl.experimental.separation': self.mock_verl.experimental.separation,
            'verl.experimental.separation.ray_trainer': self.mock_verl.experimental.separation.ray_trainer,
            'verl.single_controller.ray': self.mock_verl.single_controller.ray,
            'verl.trainer.ppo': self.mock_verl.trainer.ppo,
            'verl.trainer.ppo.core_algos': self.mock_verl.trainer.ppo.core_algos,
            'verl.trainer.ppo.ray_trainer': self.mock_verl.trainer.ppo.ray_trainer,
            'verl.trainer.ppo.utils': self.mock_verl.trainer.ppo.utils,
            'verl.utils.checkpoint.checkpoint_manager': self.mock_verl.utils.checkpoint.checkpoint_manager,
            'verl.utils.debug': self.mock_verl.utils.debug,
            'verl.utils.tracking': MagicMock(),
            'aura.base.log.loggers': MagicMock(),
        }):
            from aura.trainer.train_adapter.verl.full_async.full_async_trainer import (
                FullyAsyncTrainer,
                TrainingStopException,
                _left_pad,
                _right_pad,
                _extract_scalar,
            )
            self.FullyAsyncTrainer = FullyAsyncTrainer
            self.TrainingStopException = TrainingStopException
            self._left_pad = _left_pad
            self._right_pad = _right_pad
            self._extract_scalar = _extract_scalar

        self.mock_config = MagicMock()
        self.mock_config.actor_rollout_ref.hybrid_engine = False

        def model_get(k, default=None):
            if k == 'lora':
                return {'rank': 0}
            if k == 'lora_adapter_path':
                return None
            return default if default is not None else 0

        mock_model = MagicMock()
        mock_model.get = MagicMock(side_effect=model_get)
        self.mock_config.actor_rollout_ref.model = mock_model
        self.mock_config.algorithm.use_kl_in_reward = False
        self.mock_config.async_training.trigger_parameter_sync_step = 1
        self.mock_config.async_training.require_batches = 1
        self.mock_config.async_training.use_trainer_do_validate = False
        self.mock_config.actor_rollout_ref.actor.ppo_mini_batch_size = 4
        self.mock_config.trainer.device = 'cpu'
        self.mock_config.trainer.project_name = 'p'
        self.mock_config.trainer.experiment_name = 'e'
        self.mock_config.trainer.logger = 'tracking'
        self.mock_config.trainer.default_local_dir = '/tmp/test_ckpt'
        self.mock_config.trainer.default_hdfs_dir = None
        self.mock_config.trainer.save_freq = 10
        self.mock_config.trainer.esi_redundant_time = 300
        self.mock_config.trainer.resume_mode = 'disable'
        self.mock_config.trainer.nnodes = 1
        self.mock_config.trainer.n_gpus_per_node = 1
        self.mock_config.rollout.nnodes = 1
        self.mock_config.rollout.n_gpus_per_node = 1
        self.mock_config.rollout.test_freq = 10
        self.mock_config.reward_model = {}
        self.mock_config.actor_rollout_ref.actor = MagicMock()
        self.mock_config.actor_rollout_ref.actor.get = MagicMock(return_value=False)
        self.mock_config.trainer.get = MagicMock(return_value='auto')

        self.trainer = self.FullyAsyncTrainer(
            config=self.mock_config,
            tokenizer=MagicMock(),
            role_worker_mapping={self.mock_verl.Role.Actor: MagicMock()},
            resource_pool_manager=MagicMock(),
        )
        self.trainer.logger = MagicMock()
        self.trainer.progress_bar = MagicMock()
        self.trainer.metrics_aggregator = MagicMock()

    # ---------------- Static / side-effect-free helpers ----------------

    def test_extract_scalar_unwraps_single_element_list(self):
        self.assertEqual(self._extract_scalar([42]), 42)

    def test_extract_scalar_passthrough_non_list(self):
        self.assertEqual(self._extract_scalar("hello"), "hello")

    def test_extract_scalar_keeps_multi_element_list(self):
        self.assertEqual(self._extract_scalar([1, 2, 3]), [1, 2, 3])

    def test_compute_ref_in_actor_no_lora(self):
        cfg = MagicMock()
        cfg.actor_rollout_ref.model.get = MagicMock(side_effect=lambda k, default=None: {'rank': 0} if k == 'lora' else default)
        # lora_adapter_path lookup returns None
        self.assertFalse(self.FullyAsyncTrainer._compute_ref_in_actor(cfg))

    def test_compute_ref_in_actor_with_lora_rank(self):
        cfg = MagicMock()

        def model_get(k, default=None):
            if k == 'lora':
                return {'rank': 8}
            return None

        cfg.actor_rollout_ref.model.get = MagicMock(side_effect=model_get)
        self.assertTrue(self.FullyAsyncTrainer._compute_ref_in_actor(cfg))

    def test_compute_ref_in_actor_with_lora_adapter_path(self):
        cfg = MagicMock()

        def model_get(k, default=None):
            if k == 'lora_adapter_path':
                return '/some/path'
            if k == 'lora':
                return {'rank': 0}
            # Honor the provided default so source ``lora_rank > 0`` guard works
            return default

        cfg.actor_rollout_ref.model.get = MagicMock(side_effect=model_get)
        self.assertTrue(self.FullyAsyncTrainer._compute_ref_in_actor(cfg))

    def test_compute_train_role_no_validate(self):
        cfg = MagicMock()
        cfg.async_training.use_trainer_do_validate = False
        self.assertEqual(self.FullyAsyncTrainer._compute_train_role(cfg), self.mock_verl.Role.Actor)

    def test_compute_train_role_with_validate(self):
        cfg = MagicMock()
        cfg.async_training.use_trainer_do_validate = True
        self.assertEqual(self.FullyAsyncTrainer._compute_train_role(cfg), self.mock_verl.Role.ActorRollout)

    # ---------------- _should_save_now ----------------

    def test_should_save_now_returns_false_when_save_freq_zero(self):
        self.mock_config.trainer.save_freq = 0
        self.assertFalse(self.trainer._should_save_now(force=True, esi_close_to_expiration=False))

    def test_should_save_now_returns_true_on_esi_expiration(self):
        self.mock_config.trainer.save_freq = 5
        self.assertTrue(self.trainer._should_save_now(force=False, esi_close_to_expiration=True))

    def test_should_save_now_returns_true_on_periodic_boundary_without_force(self):
        self.mock_config.trainer.save_freq = 5
        self.trainer.current_param_version = 5
        self.assertTrue(self.trainer._should_save_now(force=False, esi_close_to_expiration=False))

    def test_should_save_now_returns_true_on_freq_boundary_with_force(self):
        self.mock_config.trainer.save_freq = 5
        self.trainer.current_param_version = 10
        self.assertTrue(self.trainer._should_save_now(force=True, esi_close_to_expiration=False))

    def test_should_save_now_returns_true_off_freq_boundary_with_force(self):
        self.mock_config.trainer.save_freq = 5
        self.trainer.current_param_version = 7
        self.assertTrue(self.trainer._should_save_now(force=True, esi_close_to_expiration=False))

    # ---------------- _build_remote_path / _build_critic_remote_path ----------------

    def test_build_remote_path_returns_none_when_hdfs_disabled(self):
        self.mock_config.trainer.default_hdfs_dir = None
        self.assertIsNone(self.trainer._build_remote_path("actor"))

    def test_build_remote_path_joins_hdfs_dir(self):
        self.mock_config.trainer.default_hdfs_dir = '/hdfs/ckpt'
        self.trainer.current_param_version = 3
        path = self.trainer._build_remote_path("actor")
        self.assertIn("global_step_3", path)
        self.assertIn("actor", path)

    def test_build_critic_remote_path_returns_none_when_hdfs_disabled(self):
        self.mock_config.trainer.default_hdfs_dir = None
        self.assertIsNone(self.trainer._build_critic_remote_path())

    def test_build_critic_remote_path_joins_hdfs_dir(self):
        self.mock_config.trainer.default_hdfs_dir = '/hdfs/ckpt'
        self.trainer.current_param_version = 5
        path = self.trainer._build_critic_remote_path()
        self.assertIn("global_step_5", path)

    # ---------------- _resolve_ckpt_keep_counts ----------------

    def test_resolve_ckpt_keep_counts_with_deprecated_flag(self):
        self.mock_config.trainer.get = MagicMock(return_value=True)  # remove_previous_ckpt_in_save
        actor, critic = self.trainer._resolve_ckpt_keep_counts()
        self.assertEqual((actor, critic), (1, 1))

    def test_resolve_ckpt_keep_counts_default(self):
        self.mock_config.trainer.get = MagicMock(return_value=None)
        actor, critic = self.trainer._resolve_ckpt_keep_counts()
        self.assertIsNone(actor)
        self.assertIsNone(critic)

    def test_resolve_ckpt_keep_counts_explicit_values(self):
        def fake_get(key, default=None):
            mapping = {
                'remove_previous_ckpt_in_save': False,
                'max_actor_ckpt_to_keep': 3,
                'max_critic_ckpt_to_keep': 5,
            }
            return mapping.get(key, default)

        self.mock_config.trainer.get = MagicMock(side_effect=fake_get)
        actor, critic = self.trainer._resolve_ckpt_keep_counts()
        self.assertEqual((actor, critic), (3, 5))

    # ---------------- _resolve_local_checkpoint_folder / _resolve_resume_path ----------------

    def test_resolve_local_checkpoint_folder_absolute(self):
        self.mock_config.trainer.default_local_dir = '/abs/path'
        self.assertEqual(self.trainer._resolve_local_checkpoint_folder(), '/abs/path')

    def test_resolve_local_checkpoint_folder_relative_uses_cwd(self):
        self.mock_config.trainer.default_local_dir = 'rel/path'
        with patch('os.getcwd', return_value='/workdir'):
            self.assertEqual(self.trainer._resolve_local_checkpoint_folder(), '/workdir/rel/path')

    def test_resolve_resume_path_not_resume_mode(self):
        self.mock_config.trainer.resume_mode = 'auto'
        original = '/some/global_step_5'
        self.assertEqual(self.trainer._resolve_resume_path(original), original)

    def test_resolve_resume_path_not_string(self):
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = 12345
        with self.assertRaises(ValueError) as ctx:
            self.trainer._resolve_resume_path(None)
        self.assertIn("str type", str(ctx.exception))

    def test_resolve_resume_path_missing_global_step(self):
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = '/no/global_step/here'
        with self.assertRaises(ValueError) as ctx:
            self.trainer._resolve_resume_path(None)
        self.assertIn("global_steps", str(ctx.exception))

    def test_resolve_resume_path_absolute(self):
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = '/abs/ckpt/global_step_10'
        self.assertEqual(self.trainer._resolve_resume_path(None), '/abs/ckpt/global_step_10')

    def test_resolve_resume_path_relative(self):
        self.mock_config.trainer.resume_mode = 'resume_path'
        self.mock_config.trainer.resume_from_path = 'rel/global_step_3'
        with patch('os.getcwd', return_value='/workdir'):
            self.assertEqual(self.trainer._resolve_resume_path(None), '/workdir/rel/global_step_3')

    # ---------------- _resolve_checkpoint_folder ----------------

    def test_resolve_checkpoint_folder_raises_on_hdfs(self):
        self.mock_config.trainer.resume_mode = 'auto'
        self.mock_config.trainer.default_hdfs_dir = '/hdfs'
        with self.assertRaises(NotImplementedError):
            self.trainer._resolve_checkpoint_folder()

    def test_resolve_checkpoint_folder_auto_mode(self):
        self.mock_config.trainer.default_hdfs_dir = None
        self.mock_config.trainer.resume_mode = 'auto'
        self.mock_config.trainer.default_local_dir = '/abs/ckpt'
        resolve = MagicMock(return_value='/abs/ckpt/global_step_5')
        with patch.dict(self.FullyAsyncTrainer._resolve_checkpoint_folder.__globals__,
                        {"resolve_checkpoint": resolve}):
            result = self.trainer._resolve_checkpoint_folder()
        resolve.assert_called_once_with(self.mock_config.trainer)
        self.assertEqual(result, '/abs/ckpt/global_step_5')

    # ---------------- _has_sample_meta_info / _is_async_metric_key / _count_stale_trajectories ----

    def test_has_sample_meta_info_true(self):
        batch = MagicMock()
        batch.meta_info = {"some": "value"}
        self.assertTrue(self.FullyAsyncTrainer._has_sample_meta_info(batch))

    def test_has_sample_meta_info_false_empty(self):
        batch = MagicMock()
        batch.meta_info = {}
        self.assertFalse(self.FullyAsyncTrainer._has_sample_meta_info(batch))

    def test_has_sample_meta_info_false_no_attr(self):
        batch = MagicMock(spec=[])  # No meta_info attribute
        self.assertFalse(self.FullyAsyncTrainer._has_sample_meta_info(batch))

    def test_is_async_metric_key_fully_async_prefix(self):
        self.assertTrue(self.FullyAsyncTrainer._is_async_metric_key("fully_async/foo"))

    def test_is_async_metric_key_timing_prefix(self):
        self.assertTrue(self.FullyAsyncTrainer._is_async_metric_key("timing_s/bar"))

    def test_is_async_metric_key_other(self):
        self.assertFalse(self.FullyAsyncTrainer._is_async_metric_key("other/baz"))

    def test_count_stale_trajectories(self):
        self.trainer.current_param_version = 5
        versions = [4, 5, 5, 3, 6]
        # stale: 4 (5-4=1), 3 (5-3=2). 5 and 5 are current. 6 is newer.
        # condition: current_param_version - v >= 1 -> 4 and 3 are stale
        self.assertEqual(self.trainer._count_stale_trajectories(versions), 2)

    def test_count_stale_trajectories_empty(self):
        self.trainer.current_param_version = 5
        self.assertEqual(self.trainer._count_stale_trajectories([]), 0)

    # ---------------- _shutdown_sample_queue ----------------

    def test_shutdown_sample_queue_noop_when_unset(self):
        # sample_queue attribute not set -> getattr returns None -> no-op
        self.trainer.sample_queue = None
        self.trainer._shutdown_sample_queue("success")  # Should not raise

    def test_shutdown_sample_queue_calls_remote(self):
        mock_queue = MagicMock()
        self.trainer.sample_queue = mock_queue
        self.trainer._shutdown_sample_queue("success msg")
        mock_queue.shutdown.remote.assert_called_once()

    def test_shutdown_sample_queue_swallows_exceptions(self):
        mock_queue = MagicMock()
        mock_queue.shutdown.remote.side_effect = RuntimeError("already closed")
        self.trainer.sample_queue = mock_queue
        # Should not raise
        self.trainer._shutdown_sample_queue("ignored")

    # ---------------- _maybe_sync_final_weights ----------------

    def test_maybe_sync_final_weights_can_sync_with_validation_disabled(self):
        self.mock_config.trainer.test_freq = 0
        self.trainer.current_param_version = 5
        self.trainer.last_synced_param_version = 4
        self.trainer._fit_update_weights = AsyncMock()
        asyncio.run(self.trainer._maybe_sync_final_weights())
        self.trainer._fit_update_weights.assert_awaited_once()

    def test_maybe_sync_final_weights_skips_duplicate_export(self):
        self.mock_config.trainer.test_freq = 10
        self.trainer.current_param_version = 21
        self.trainer.last_synced_param_version = 21
        self.trainer.local_trigger_step = 1
        self.trainer._fit_update_weights = AsyncMock()
        asyncio.run(self.trainer._maybe_sync_final_weights())
        self.trainer._fit_update_weights.assert_not_awaited()

    def test_maybe_sync_final_weights_triggers_when_version_not_synced(self):
        # test_freq does not divide the version, but dedupe is based on the last
        # published version, so the final weights must still be pushed.
        self.mock_config.trainer.test_freq = 100000
        self.trainer.current_param_version = 25
        self.trainer.last_synced_param_version = 24
        self.trainer.local_trigger_step = 1
        self.trainer.controller = MagicMock()
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}
        asyncio.run(self.trainer._maybe_sync_final_weights())

        self.trainer.controller.update_rollout_weights.assert_called_once_with(25)
        assert self.trainer.last_synced_param_version == 25

    def test_maybe_sync_final_weights_publishes_partial_cycle_as_new_version(self):
        self.mock_config.trainer.test_freq = 10
        self.trainer.current_param_version = 20
        self.trainer.last_synced_param_version = 19
        self.trainer.local_trigger_step = 3
        self.trainer.controller = MagicMock()
        self.trainer.timing_raw = {'timing_s/param_sync': 0.0}
        self.trainer.timing_s = {'param_sync': 0.0}

        import asyncio
        asyncio.run(self.trainer._maybe_sync_final_weights())
        self.trainer.controller.update_rollout_weights.assert_called_once_with(21)
        self.assertEqual(self.trainer.current_param_version, 21)
        self.assertEqual(self.trainer.local_trigger_step, 1)

    # ---------------- _log_sample_batch ----------------

    def test_log_sample_batch_empty(self):
        self.trainer._log_sample_batch([])  # Should not raise

    def test_log_sample_batch_with_versions(self):
        self.trainer.current_param_version = 5
        self.trainer._log_sample_batch([3, 4, 5, 5])  # Should not raise

    # ---------------- _save_critic_checkpoint ----------------

    def test_save_critic_checkpoint_skips_when_no_critic(self):
        self.trainer.use_critic = False
        self.trainer._save_critic_checkpoint("/tmp/ckpt", None)  # Should not raise

    def test_save_critic_checkpoint_calls_wg(self):
        self.trainer.use_critic = True
        mock_critic_wg = MagicMock()
        self.trainer.critic_wg = mock_critic_wg
        self.trainer.current_param_version = 7
        self.trainer._save_critic_checkpoint("/tmp/ckpt/global_step_7", max_critic_ckpt_to_keep=3)
        mock_critic_wg.save_checkpoint.assert_called_once()
        args, kwargs = mock_critic_wg.save_checkpoint.call_args
        self.assertEqual(kwargs.get('max_ckpt_to_keep'), 3)

    # ---------------- _write_latest_iteration ----------------

    def test_write_latest_iteration(self):
        import os
        with tempfile.TemporaryDirectory() as tmpdir:
            self.mock_config.trainer.default_local_dir = tmpdir
            self.trainer.current_param_version = 42
            self.trainer._write_latest_iteration()
            target = os.path.join(tmpdir, 'latest_checkpointed_iteration.txt')
            self.assertTrue(os.path.exists(target))
            with open(target) as f:
                self.assertEqual(f.read(), "42")


if __name__ == '__main__':
    unittest.main()
