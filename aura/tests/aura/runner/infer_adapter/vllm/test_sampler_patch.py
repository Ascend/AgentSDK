# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
"""CPU checks for sampling semantics and the cross-stream lifetime contract."""

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aura.runner.infer_adapter.vllm import sampler_patch


@pytest.mark.parametrize("seeded_rows", [[], [1], [0, 1]])
def test_sampling_preserves_generators_and_records_consumer(monkeypatch, seeded_rows):
    events = []
    recorded = []
    producer = object()
    consumer = SimpleNamespace(wait_stream=lambda stream: events.append(("wait", stream)))

    @contextmanager
    def switch(stream):
        assert stream is producer
        events.append(("enter", stream))
        yield
        events.append(("exit", stream))

    def record(tensor, stream):
        recorded.append(tensor.clone())
        events.append(("record", stream))

    utils = ModuleType("vllm_ascend.utils")
    utils.global_stream = lambda: producer
    utils.npu_stream_switch = switch
    monkeypatch.setitem(sys.modules, "vllm_ascend.utils", utils)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: consumer), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", record)
    probs = torch.tensor([[0.1, 0.2, 0.7], [0.4, 0.5, 0.1]])

    def generators():
        return {row: torch.Generator().manual_seed(row + 10) for row in seeded_rows}

    torch.manual_seed(42)
    expected_noise = torch.empty_like(probs)
    if len(seeded_rows) != len(probs):
        expected_noise.exponential_()
    for row, generator in generators().items():
        expected_noise[row].exponential_(generator=generator)
    expected = (probs / expected_noise).argmax(dim=-1)

    torch.manual_seed(42)
    result = sampler_patch.random_sample(probs.clone(), generators())
    assert torch.equal(result, expected)
    assert torch.equal(recorded[0], expected_noise)
    assert events == [("enter", producer), ("exit", producer), ("wait", producer), ("record", consumer)]


@pytest.mark.parametrize(
    "version,device,enabled",
    [
        ("0.16.0", "npu", True),
        ("0.16.1rc1", "npu", True),
        ("0.11.0", "npu", False),
        ("0.23.0", "npu", False),
        ("0.16.0", "cuda", False),
    ],
)
def test_register_is_version_scoped_and_idempotent(monkeypatch, version, device, enabled):
    vllm = ModuleType("vllm")
    vllm.__version__ = version
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type=device)
    sample = ModuleType("vllm_ascend.sample")
    original = object()
    sample.sampler = SimpleNamespace(random_sample=original)
    for name, module in (("vllm", vllm), ("vllm.platforms", platforms), ("vllm_ascend.sample", sample)):
        monkeypatch.setitem(sys.modules, name, module)
    sampler_patch.register()
    sampler_patch.register()
    assert sample.sampler.random_sample is (sampler_patch.random_sample if enabled else original)
