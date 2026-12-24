#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# This file is part of the AgentSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -------------------------------------------------------------------------

from dataclasses import dataclass
from importlib import import_module

import ray
from aura.controllers.utils.utils import create_actor, MAX_CONCURRENCY, DEFAULT_CPUS


@dataclass(frozen=True)
class TrainMethodFactory:
    """Resolve the selected backend in its caller, keeping the registry on CPU."""
    module: str
    name: str

    def resolve(self):
        return getattr(import_module(self.module), self.name)


class TrainBackendRegistry:
    def __init__(self):
        self._registry = dict()

    def register(self, train_engine, work_mode, train_method):
        self._registry[(train_engine, work_mode)] = train_method

    def get_method(self, train_engine, work_mode):
        return self._registry.get((train_engine, work_mode))


@ray.remote
class TrainRegister:
    def __init__(self):
        self.registry = TrainBackendRegistry()

    def registry_msrl_train(self):
        package = "aura.trainer.train_adapter.mindspeed_rl"
        for mode, policy, name in (
            ("hybrid", "hybrid_policy", "train"),
            ("one_step_off", "one_step_off_policy", "train"),
            ("dummy_train", "one_step_off_policy", "dummy_train"),
        ):
            method = TrainMethodFactory(f"{package}.{policy}.train_service", name)
            self.registry.register("mindspeed_rl", mode, method)

    def registry_verl_train(self):
        package = "aura.trainer.train_adapter.verl"
        for mode, adapter, name in (
            ("hybrid", "hybrid", "start_train"),
            ("one_step_off", "full_async", "start_train"),
            ("dummy_train", "full_async", "start_dummy_train"),
            ("fully_async", "fully_async", "start_train"),
        ):
            method = TrainMethodFactory(f"{package}.{adapter}.train_main", name)
            self.registry.register("verl", mode, method)

    def get_method(self, train_engine, work_mode):
        return self.registry.get_method(train_engine, work_mode)


TRAIN_REGISTER_ACTOR_NAME = "trainer_register_actor"
TRAIN_REGISTER_NAMESPACE = "register_raygroup"


def get_train_method(train_engine, work_mode):
    actor = ray.get_actor(TRAIN_REGISTER_ACTOR_NAME, namespace=TRAIN_REGISTER_NAMESPACE)
    method = ray.get(actor.get_method.remote(train_engine, work_mode))
    # Keep compatibility with custom registries that already return a remote
    # function, and with an unknown key returning None.
    return method.resolve() if isinstance(method, TrainMethodFactory) else method


def get_train_actor():
    return create_actor(
        name=TRAIN_REGISTER_ACTOR_NAME,
        cls=TrainRegister,
        namespace=TRAIN_REGISTER_NAMESPACE,
        options={"num_cpus": DEFAULT_CPUS, "max_concurrency": MAX_CONCURRENCY},
    )
