# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Keep low-precision NPU Qwen3 eager attention intermediates in FP32."""

from functools import wraps
from importlib import import_module

import torch


def _fp32_eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    # Disabling autocast is necessary: casting inputs alone would still run
    # matmul in BF16 under the actor's mixed-precision context.
    with torch.autocast(device_type=query.device.type, enabled=False):
        groups = module.num_key_value_groups
        keys = key.float().repeat_interleave(groups, dim=1)
        values = value.float().repeat_interleave(groups, dim=1)
        scores = torch.matmul(query.float(), keys.transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask.float()
        probabilities = scores.softmax(dim=-1)
        probabilities = torch.nn.functional.dropout(probabilities, p=dropout, training=module.training)
        output = torch.matmul(probabilities, values).to(query.dtype).transpose(1, 2).contiguous()
    return output, probabilities.to(query.dtype)


def stabilize_qwen3_eager_attention():
    """Install once; preserve native CPU, FP32 and other attention backends.

    Qwen3's eager implementation rounds both attention scores and softmax
    probabilities to the input dtype. Retaining FP32 intermediates on NPU
    avoids accumulated BF16 error while preserving output and gradient dtypes.
    """
    qwen3 = import_module("transformers.models.qwen3.modeling_qwen3")
    original = qwen3.eager_attention_forward
    if getattr(original, "_aura_fp32_npu_eager", False):
        return

    @wraps(original)
    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if query.device.type != "npu" or query.dtype not in (torch.bfloat16, torch.float16):
            return original(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        return _fp32_eager_attention(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs,
        )

    attention._aura_fp32_npu_eager = True
    qwen3.eager_attention_forward = attention
