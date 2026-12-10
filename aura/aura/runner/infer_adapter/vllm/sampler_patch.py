# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Adapted from vllm-ascend/sample/sampler.py at fe4cad24e.
"""Keep Ascend sampling buffers alive on the consuming NPU stream."""

import logging


def random_sample(probs, generators):
    """Preserve vLLM-Ascend sampling and record the cross-stream buffer use."""
    import torch
    from vllm_ascend.utils import global_stream, npu_stream_switch

    with npu_stream_switch(global_stream()):
        q = torch.empty_like(probs)
        if len(generators) != probs.shape[0]:
            q.exponential_()
        for index, generator in generators.items():
            q[index].exponential_(generator=generator)

    current_stream = torch.npu.current_stream()
    current_stream.wait_stream(global_stream())
    q.record_stream(current_stream)
    return probs.div_(q).argmax(dim=-1).view(-1)


def register():
    """Install in each vLLM 0.16 NPU process via its general-plugin hook."""
    from packaging.version import Version
    from vllm import __version__
    from vllm.platforms import current_platform

    if Version(__version__).release[:2] != (0, 16) or current_platform.device_type != "npu":
        return

    from vllm_ascend.sample import sampler

    if sampler.random_sample is not random_sample:
        sampler.random_sample = random_sample
        logging.getLogger(__name__).info("Installed Aura Ascend sampler stream-lifetime patch")
