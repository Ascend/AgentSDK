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
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from threading import Lock
from multiprocessing import Process, Queue

import ray
from aura.base.log.loggers import Loggers
from aura.base.utils.globals import ROLLOUT_WEIGHTS_PREFIX
from aura.base.utils.checkpoint_io import release_directory_cache
from aura.base.utils.weight_publication import validate_weight_directory

MAX_RETAIN_WEIGHTS_VERSION = 2
PATH_ITER_PATTERN = r"iter_(\d+)"
AGGREGATE_TIMEOUT = 1800
TERMINATE_TIMEOUT = 5


def is_empty(path):
    return len(os.listdir(path)) == 0


def aggregate_worker(sharded_path, output_file, q):
    try:
        from aura.base.utils.streaming_weights import dcp_to_safetensors

        dcp_to_safetensors(sharded_path, output_file)
        q.put(None)
    except Exception as e:
        q.put(str(e))


def cpu_aggregate_worker(sharded_path, output_file, q):
    # Only this subprocess allocates the CPU reconstruction tensors. Preserve
    # the parent's backend policy and the NPU model/inference workers' runtime.
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    aggregate_worker(sharded_path, output_file, q)


@ray.remote
class RolloutWeightManager:
    def __init__(
        self,
        weight_save_dir,
        tokenizer_name_or_path,
        trust_remote_code,
        infer_tensor_parallel_size,
        train_tensor_parallel_size,
        infer_expert_parallel_size,
        enable_version_control,
        use_on_policy,
        model_name,
    ):
        self.logger = Loggers(__name__).get_logger()

        self.inference_save_path = weight_save_dir + ROLLOUT_WEIGHTS_PREFIX

        os.makedirs(self.inference_save_path, exist_ok=True)

        self.weights_version = 0

        self.update_lock = Lock()

        self.model_name = model_name
        self.model_path = tokenizer_name_or_path
        self.hf_config = None
        self.trust_remote_code = trust_remote_code
        ep_mode_env = os.getenv("ONE_STEP_OFF_EP_MODE", 'false')
        self.one_step_off_ep_mode = ep_mode_env == 'true'
        if self.one_step_off_ep_mode:
            self.infer_tp = infer_tensor_parallel_size
            self.head_dim_scale = 1
        else:
            self.infer_tp = int(infer_tensor_parallel_size * (train_tensor_parallel_size / infer_tensor_parallel_size))
            self.head_dim_scale = infer_tensor_parallel_size // train_tensor_parallel_size
        self.infer_dp = infer_expert_parallel_size
        self.enable_version_control = enable_version_control
        self.max_possible_version = 0
        self.use_on_policy = use_on_policy
        self.resume_iteration = int(os.getenv("RESUME_ITERATION", '-1'))  # 断点续训的iteration_id

        self.logger.info(f"model name: {model_name}, model_path: {self.model_path}")
        self.logger.info(
            f"split_tp: {self.infer_tp}, infer_dp: {self.infer_dp}, "
            f"head_dim_scale: {self.head_dim_scale}, "
            f"one step off: {self.one_step_off_ep_mode}"
        )

    def get_weights_version(self):
        return self.weights_version

    def clean_old_weights(self):
        if self.weights_version <= MAX_RETAIN_WEIGHTS_VERSION:
            return
        weights_path = self.inference_save_path
        pattern = re.compile(r"^weights_(\d+)$")
        for entry in os.listdir(weights_path):
            match = pattern.match(entry)
            if match:
                x = int(match.group(1))
                if x < self.weights_version - MAX_RETAIN_WEIGHTS_VERSION:
                    dir_path = os.path.join(weights_path, entry)
                    if os.path.isdir(dir_path):
                        self.logger.info(f"deleting expired rollout weights: {dir_path}")
                        shutil.rmtree(dir_path, ignore_errors=True)

    def update_max_version(self, add_version_num):
        # Update the current version with the maximum predicted weight
        self.max_possible_version += add_version_num

    def _should_weights_update(self, weight_iter):
        input_weight_version = weight_iter
        if input_weight_version <= self.weights_version:
            self.logger.warning(
                f"|perf-stat|rollout| update_weights current weight version: {self.weights_version}, "
                f"input version: {input_weight_version}, input weight out-of-date"
            )
            return False
        if self.weights_version == 0 and self.max_possible_version == 0:
            # A restored policy is published before the first batch is dispatched.
            return True
        if self.resume_iteration > 0 and self.resume_iteration == input_weight_version:
            # msrl 非0断点续训时，首次更新需重置max_possible_version初始值
            self.max_possible_version = input_weight_version
            self.logger.info("|rollout|resume| msrl resume training skip weight version check")
            self.logger.info(
                f"|perf-stat|rollout| update_weights current weight version: {self.weights_version}, "
                f"input version: {input_weight_version}, msrl resume training do update weights first"
            )
            return True
        if self.use_on_policy:
            # on_policy
            self.logger.info(
                f"|perf-stat|rollout| update_weights current weight version: {self.weights_version}, "
                f"input version: {input_weight_version}, on_policy always do convert weights"
            )
            return True
        # Enable off_policy version control
        if self.enable_version_control:
            # Only perform weight conversion for the versions of weights that need to be updated,
            # and generate the rollout weight file.
            # one_step_off
            required_weight_version = self.max_possible_version - 1
            self.logger.info(
                f"|perf-stat|rollout|  update_weights current weight version: {self.weights_version}, "
                f"input version: {input_weight_version}, one_step_off required version: {required_weight_version}"
            )
            if not input_weight_version == required_weight_version:
                self.logger.info(
                    f"|perf-stat|rollout| update_weights current weight version: {self.weights_version}, "
                    f"input version: {input_weight_version}, required version: {required_weight_version}, "
                    f"skip update weights"
                )
                return False
        self.logger.info(
            f"|perf-stat|rollout| update_weights current weight version: {self.weights_version}, "
            f"input version: {input_weight_version}, do update weights"
        )
        return True

    @contextmanager
    def _staged_weights(self, weight_iter, *, expected_files=None, expected_ranks=None):
        final = os.path.join(self.inference_save_path, f"weights_{weight_iter}")
        temporary = tempfile.mkdtemp(prefix=f".weights_{weight_iter}.", dir=self.inference_save_path)
        staged = os.path.join(temporary, f"weights_{weight_iter}")
        try:
            # Rollout startup removes old files and may leave an empty version directory.
            if os.path.lexists(final) and (os.path.islink(final) or not os.path.isdir(final) or os.listdir(final)):
                raise FileExistsError(f"Weight version already exists: {final}")
            yield temporary, staged
            validate_weight_directory(staged, expected_files=expected_files, expected_ranks=expected_ranks)
            # Both directories are on the same filesystem. Readers discover the
            # final directory and version only after every writer has completed.
            os.rename(staged, final)
            self.weights_version = weight_iter
        except Exception as error:
            raise RuntimeError(
                f"Failed to publish weight version {weight_iter} to {final}: {type(error).__name__}: {error}"
            ) from error
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def _do_weights_update_with_assemble(self, path, weight_iter):
        import torch
        from transformers import AutoConfig
        from aura.controllers.rollout_controller.rollout_weight_loader import run_distributed_qwen3_assemble

        if self.hf_config is None:
            self.hf_config = AutoConfig.from_pretrained(
                self.model_path, trust_remote_code=self.trust_remote_code
            )
        with self._staged_weights(weight_iter, expected_ranks=self.infer_tp * self.infer_dp) as (root, _):
            run_distributed_qwen3_assemble(
                train_save_path=path,
                hf_config=self.hf_config,
                infer_tp=self.infer_tp,
                infer_dp=self.infer_dp,
                pattern="pp*_tp*_ep*.safetensors",
                target_dtype=torch.bfloat16,
                inference_save_path=root,
                weights_version=weight_iter,
                head_dim_scale=self.head_dim_scale,
                use_simple_ep_mode=self.one_step_off_ep_mode,
            )

    def aggregate_hf_weights(self, sharded_path, output_file):
        q = Queue()
        p = Process(target=cpu_aggregate_worker, args=(sharded_path, output_file, q))
        self.logger.info(f"aggregate weights, sharded_path: {sharded_path}, output_file: {output_file}")
        p.start()
        p.join(timeout=AGGREGATE_TIMEOUT)

        error_msg = None

        if p.is_alive():
            p.terminate()
            p.join(timeout=TERMINATE_TIMEOUT)
            if p.is_alive():
                p.kill()
                p.join()
            error_msg = (
                f"aggregate_worker subprocess timed out after {AGGREGATE_TIMEOUT}s"
            )
        elif p.exitcode != 0:
            error_msg = (
                f"aggregate_worker subprocess exited with code {p.exitcode}"
            )
        else:
            try:
                err = q.get(timeout=5)
            except Exception:
                error_msg = "aggregate_worker subprocess failed (no result returned)"
            else:
                if err is not None:
                    error_msg = err

        if error_msg is not None:
            if os.path.exists(output_file):
                os.remove(output_file)
            raise RuntimeError(error_msg)

        self.logger.info(f"aggregate weights succeed, output file: {output_file}")
        self.logger.info("aggregate subprocess finished")
        # DCP shards remain available on disk for recovery/diagnosis. Their
        # reconstruction process has exited, so these read buffers are cold.
        release_directory_cache(sharded_path, ".distcp")

    def _move_weights(self, src_dir, weight_iter):
        # Preserve producer files until publication succeeds so failed exports
        # can be retried. Bounded copies avoid retaining a model-sized buffer.
        from aura.base.utils.checkpoint_io import BoundedWriter, release_file_cache

        files = sorted(name for name in os.listdir(src_dir) if name.endswith(".safetensors"))
        with self._staged_weights(weight_iter, expected_files=files) as (_, staged):
            os.mkdir(staged)
            window = 64 * 1024**2
            buffer = memoryview(bytearray(8 * 1024**2))
            for name in files:
                source = os.path.join(src_dir, name)
                target = os.path.join(staged, name)
                if os.path.islink(source) or not os.path.isfile(source):
                    raise ValueError(f"Weight shard is not a regular file: {name}")
                with open(source, "rb") as reader, open(target, "wb") as output:
                    writer = BoundedWriter(output, window)
                    copied = released = 0
                    while size := reader.readinto(buffer):
                        writer.write(buffer[:size])
                        copied += size
                        if copied - released >= window:
                            end = copied // window * window
                            release_file_cache(source, released, end - released)
                            released = end
                    writer.flush()
                # NFS root_squash clients must be able to read published weights.
                os.chmod(target, 0o644)
                release_file_cache(source, released)
            for name in os.listdir(src_dir):
                if name.endswith(".safetensors.index.json"):
                    target = os.path.join(staged, name)
                    shutil.copyfile(os.path.join(src_dir, name), target)
                    os.chmod(target, 0o644)

    def _do_weights_update_with_megatron(self, path, weight_iter):
        self.logger.info("|perf-stat|rollout| start do converted weights with megatron...")
        src_dir = path
        if not os.path.exists(src_dir) or is_empty(src_dir):
            raise RuntimeError(f"Weight source directory {src_dir} does not exist or is empty")
        self._move_weights(src_dir, weight_iter)

    def _do_weights_update_with_fsdp(self, path, weight_iter):
        self.logger.info("|perf-stat|rollout| start do converted weights with fsdp...")
        src_dir = path
        if not os.path.exists(src_dir) or is_empty(src_dir):
            raise RuntimeError(f"Weight source directory {src_dir} does not exist or is empty")
        output_file = os.path.join(src_dir, "model.safetensors")
        # The one-rank producer atomically publishes the final safetensors
        # directly. A DCP directory still needs the normal shard assembly.
        if os.path.exists(os.path.join(src_dir, ".metadata")) or not os.path.isfile(output_file):
            self.aggregate_hf_weights(src_dir, output_file)
        self._move_weights(src_dir, weight_iter)

    def _do_weights_update(self, path, weight_iter):
        if os.getenv("WEIGHT_SAVE_STRATEGY") == "megatron":
            self._do_weights_update_with_megatron(path, weight_iter)
        elif os.getenv("WEIGHT_SAVE_STRATEGY") == "fsdp":
            self._do_weights_update_with_fsdp(path, weight_iter)
        else:
            self._do_weights_update_with_assemble(path, weight_iter)

    def sync_weights_update(self, path):
        search_res = re.search(PATH_ITER_PATTERN, path)
        if search_res is None:
            raise ValueError(f"Weight path has no iteration: {path}")
        weight_iter = int(search_res.group(1))

        self.logger.info(f"|perf-stat|rollout| start update weights iter: {weight_iter}")
        with self.update_lock:
            restoring = self.weights_version == 0 and self.max_possible_version == 0 and weight_iter > 0
            if not self._should_weights_update(weight_iter):
                return
            try:
                self._do_weights_update(path, weight_iter)
            except Exception as e:
                # The caller is fire-and-forget, so make the failure visible here.
                self.logger.error(
                    f"failed to update rollout weights iter {weight_iter} from {path}: {e}, "
                    f"current version: {self.weights_version}"
                )
                raise
            if restoring:
                self.max_possible_version = weight_iter
            self.clean_old_weights()

    def init_done(self):
        pass
