# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Compare eager precision/gradients to SDPA without legacy global mocks."""

import pytest


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_eager_fp32_matches_sdpa_under_autocast(run_python, dtype):
    run_python("""
import sys
from types import SimpleNamespace
import torch
from aura.trainer.train_adapter.verl.patch.qwen3_eager_attention import _fp32_eager_attention
torch.manual_seed(19)
dtype = getattr(torch, sys.argv[1])
query = torch.randn(2, 4, 4, 16, dtype=dtype, requires_grad=True)
key = torch.randn(2, 2, 6, 16, dtype=dtype, requires_grad=True)
value = torch.randn(2, 2, 6, 16, dtype=dtype, requires_grad=True)
reference_inputs = [x.detach().clone().requires_grad_() for x in (query, key, value)]
mask = torch.zeros(2, 1, 4, 6)
allowed = torch.arange(6)[None, :] <= torch.arange(4)[:, None] + 2
mask.masked_fill_(~allowed, float('-inf'))
mask[0, :, :, 0] = float('-inf')
module = SimpleNamespace(num_key_value_groups=2, training=False)
with torch.autocast('cpu', dtype=torch.bfloat16):
    actual, probabilities = _fp32_eager_attention(module, query, key, value, mask, 0.25, dropout=0.5)
with torch.autocast('cpu', enabled=False):
    q, k, v = [x.float() for x in reference_inputs]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1),
        attn_mask=mask, dropout_p=0.0, scale=0.25,
    ).to(dtype).transpose(1, 2).contiguous()
assert actual.dtype == probabilities.dtype == dtype and actual.is_contiguous()
# Independent FP32 matmul implementations can straddle one output rounding boundary.
torch.testing.assert_close(actual, expected, rtol=torch.finfo(dtype).eps, atol=1e-6)
assert torch.count_nonzero(probabilities[0, :, :, 0]) == 0
actual.float().square().sum().backward()
expected.float().square().sum().backward()
for actual_input, expected_input in zip((query, key, value), reference_inputs):
    assert torch.isfinite(actual_input.grad).all()
    torch.testing.assert_close(actual_input.grad, expected_input.grad, rtol=0.01, atol=0.002)
""", dtype)


def test_install_routes_only_low_precision_npu_eager_and_is_idempotent(run_python):
    run_python("""
from types import SimpleNamespace
import torch
import aura.trainer.train_adapter.verl.patch.qwen3_eager_attention as target
calls = []
def original(*args, **kwargs):
    calls.append(('original', kwargs))
    return 'native'
def precise(*args, **kwargs):
    calls.append(('precise', kwargs))
    return 'fp32'
module = SimpleNamespace(eager_attention_forward=original)
target.import_module = lambda name: module
target._fp32_eager_attention = precise
target.stabilize_qwen3_eager_attention()
installed = module.eager_attention_forward
target.stabilize_qwen3_eager_attention()
assert module.eager_attention_forward is installed
for device, dtype, expected in [('cpu', torch.bfloat16, 'native'), ('npu', torch.float32, 'native'),
                                ('npu', torch.bfloat16, 'fp32'), ('npu', torch.float16, 'fp32')]:
    query = SimpleNamespace(device=SimpleNamespace(type=device), dtype=dtype)
    assert installed(None, query, None, None, None, 0.25, dropout=0.1, example=True) == expected
assert all(kwargs == {'dropout': 0.1, 'example': True} for _, kwargs in calls)
assert module.eager_attention_forward.__wrapped__ is original
""")
