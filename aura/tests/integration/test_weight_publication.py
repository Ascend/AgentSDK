# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Publication failures must leave both the visible version and producer intact."""

import pytest


@pytest.mark.parametrize("case", ["valid", "empty", "nonweights", "missing_shard", "corrupt",
                                  "copy_failure", "rename_failure", "existing", "assemble_failure", "missing_rank"])
def test_transactional_weight_publication(case, tmp_path, run_python):
    run_python('''
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from safetensors.numpy import save_file, load_file
sys.modules['ray'] = SimpleNamespace(remote=lambda cls: cls)
from aura.controllers.rollout_controller.rollout_weight_manager import RolloutWeightManager
from aura.base.utils.weight_publication import validate_weight_directory
root, case = Path(sys.argv[1]), sys.argv[2]
source = root / 'iter_0000007'
source.mkdir()
manager = RolloutWeightManager(str(root / 'published'), 'unused', False, 1, 1, 1, False, False, 'test')
destination = Path(manager.inference_save_path) / 'weights_7'
expected = np.arange(8, dtype=np.float32)
if case == 'empty':
    pass
elif case == 'nonweights':
    (source / 'notes.txt').write_text('no weights')
elif case == 'missing_shard':
    save_file({'weight': expected}, source / 'model-00001-of-00002.safetensors')
elif case == 'corrupt':
    (source / 'model.safetensors').write_bytes(b'partial header')
else:
    save_file({'weight': expected}, source / 'model.safetensors')
    save_file({'other': expected}, source / 'second.safetensors')
if case == 'existing':
    destination.mkdir()
    (destination / 'previous').write_text('retain me')

def assemble(**kwargs):
    staged = Path(kwargs['inference_save_path']) / 'weights_7'
    staged.mkdir()
    assert not destination.exists() and manager.get_weights_version() == 0
    save_file({'weight': expected}, staged / 'rank_0.safetensors')
    if case == 'assemble_failure':
        raise RuntimeError('worker failed')

copies = []
from aura.base.utils.checkpoint_io import BoundedWriter
original_write = BoundedWriter.write
def fail_second_copy(writer, data):
    copies.append(writer.handle.name)
    assert not destination.exists() and manager.get_weights_version() == 0
    if len(copies) == 2:
        raise OSError('disk full on second shard')
    return original_write(writer, data)

try:
    if case in ('assemble_failure', 'missing_rank'):
        manager.infer_tp = 2
        loader = SimpleNamespace(run_distributed_qwen3_assemble=assemble)
        transformers = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: None))
        with patch.dict(sys.modules, {'aura.controllers.rollout_controller.rollout_weight_loader': loader,
                                     'transformers': transformers}):
            manager._do_weights_update_with_assemble(str(source), 7)
    elif case == 'rename_failure':
        with patch('os.rename', side_effect=PermissionError('rename denied')):
            manager._move_weights(str(source), 7)
    elif case == 'copy_failure':
        with patch.object(BoundedWriter, 'write', fail_second_copy):
            manager._move_weights(str(source), 7)
    else:
        manager._do_weights_update_with_megatron(str(source), 7)
except RuntimeError as error:
    assert case != 'valid', error
    if case != 'empty':  # Empty source directories are rejected before staging.
        cause = error.__cause__
        assert cause is not None
        assert str(destination) in str(error)
        assert type(cause).__name__ in str(error) and str(cause) in str(error)
    if case == 'rename_failure':
        assert isinstance(error.__cause__, PermissionError) and 'rename denied' in str(error)
    assert manager.get_weights_version() == 0
    if case == 'existing':
        assert (destination / 'previous').read_text() == 'retain me'
    else:
        assert not destination.exists()
    assert not list(Path(manager.inference_save_path).glob('.weights_*'))
    if case == 'copy_failure':
        assert (source / 'model.safetensors').exists() and (source / 'second.safetensors').exists()
else:
    assert case == 'valid', f'{case} incorrectly published'
    assert manager.get_weights_version() == 7
    validate_weight_directory(destination)
    assert np.array_equal(load_file(destination / 'model.safetensors')['weight'], expected)
''', tmp_path, case, env_overrides={'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'})


def test_copy_releases_completed_source_windows(tmp_path, run_python):
    run_python('''
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from safetensors.numpy import save_file

sys.modules['ray'] = SimpleNamespace(remote=lambda cls: cls)
from aura.controllers.rollout_controller.rollout_weight_manager import RolloutWeightManager

root = Path(sys.argv[1])
source = root / 'iter_0000007'
source.mkdir()
path = source / 'model.safetensors'
window = 64 * 1024**2
save_file({'weight': np.zeros(window + 257, dtype=np.uint8)}, path)
manager = RolloutWeightManager(str(root / 'published'), 'unused', False, 1, 1, 1, False, False, 'test')
destination = Path(manager.inference_save_path) / 'weights_7' / path.name
with patch('aura.base.utils.checkpoint_io.release_file_cache') as release:
    manager._move_weights(str(source), 7)
assert [c.args[1:] for c in release.call_args_list if Path(c.args[0]) == path] == [(0, window), (window,)]
assert destination.stat().st_size == path.stat().st_size
with path.open('rb') as left, destination.open('rb') as right:
    while block := left.read(8 * 1024**2):
        assert block == right.read(len(block))
''', tmp_path, env_overrides={'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'})


@pytest.mark.parametrize("mixed_dtype", [False, True])
def test_reload_bf16_buffer_preserves_tensor_bytes(tmp_path, run_python, mixed_dtype):
    run_python('''
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import sys

import torch
from safetensors.torch import save_file

for name in ('acl', 'acl.rt', 'vllm', 'vllm.distributed',
             'aura.runner.infer_adapter.vllm.patch.comm.vllm_execute_stat'):
    sys.modules[name] = ModuleType(name)
sys.modules['acl.rt'].memcpy = None
sys.modules['vllm.distributed'].get_world_group = None
sys.modules['aura.runner.infer_adapter.vllm.patch.comm.vllm_execute_stat'].vllm_output_statics = None

from aura.base.utils.streaming_weights import save_unsharded_safetensors
from aura.runner.infer_adapter.vllm.extension import custom_worker_extensions as reload

path = Path(sys.argv[1]) / 'weights.safetensors'
mixed = sys.argv[2] == 'True'
state = {
    'a': torch.tensor([[1, -2], [3, 4]], dtype=torch.bfloat16),
    'b': torch.arange(40, dtype=torch.bfloat16).view(4, 10),
    'c': torch.tensor(9, dtype=torch.bfloat16),
    'd': torch.tensor([7, 8], dtype=torch.bfloat16),
    'e': torch.empty((0, 3), dtype=torch.bfloat16),
}
if mixed:
    state['z'] = torch.tensor([3], dtype=torch.int16)
assert save_unsharded_safetensors(state, path)

with (patch.object(reload.os, 'posix_fadvise', create=True),
      patch.object(reload, 'HF_RELOAD_CACHE_WINDOW', 8),
      patch.object(reload, 'HF_RELOAD_BUFFER_BYTES', 16),
      patch.object(reload, '_read_bf16_weights', wraps=reload._read_bf16_weights) as read_buffer):
    actual = {key: tensor.clone() for key, tensor in
              reload._iter_hf_reload_tensors(path, dense=True, reuse_buffer=True)}
assert read_buffer.call_count == int(not mixed)
assert list(actual) == list(state)
for key, expected in state.items():
    assert actual[key].dtype == expected.dtype
    assert torch.equal(actual[key], expected), key
''', tmp_path, mixed_dtype, env_overrides={'TORCH_DEVICE_BACKEND_AUTOLOAD': '0'})


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_http_notification_and_shutdown_wait_for_publication(fail):
    import asyncio
    from types import SimpleNamespace
    from aura.controllers.rollout_controller.rollout_server import RolloutServer

    started, release = asyncio.Event(), asyncio.Event()
    stopped = []

    async def publish(path):
        started.set()
        await release.wait()
        if fail:
            raise RuntimeError("publication failed")

    async def stop():
        stopped.append(True)

    async def body():
        return b"iter_7"

    server = RolloutServer(
        SimpleNamespace(shutdown=SimpleNamespace(remote=stop)),
        SimpleNamespace(sync_weights_update=SimpleNamespace(remote=publish)),
    )
    notification = asyncio.create_task(server.handle_weights_update(SimpleNamespace(body=body)))
    await asyncio.wait_for(started.wait(), timeout=2)
    shutdown = asyncio.create_task(server.shutdown())
    await asyncio.sleep(0)
    assert not notification.done() and not shutdown.done() and not stopped
    release.set()
    results = await asyncio.gather(notification, shutdown, return_exceptions=True)
    if fail:
        assert all(isinstance(result, RuntimeError) for result in results)
        assert not server.is_shutdown and not stopped
    else:
        assert not any(isinstance(result, Exception) for result in results)
        assert server.is_shutdown and stopped == [True]


@pytest.mark.parametrize("cast", [False, True])
def test_dense_and_sharded_exports_preserve_tensors(cast, tmp_path, run_python):
    run_python('''
from pathlib import Path
import sys
import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from aura.base.utils.streaming_weights import save_unsharded_safetensors, dcp_to_safetensors
root = Path(sys.argv[1])
dtype = torch.bfloat16 if sys.argv[2] == "True" else None
state = {"weight": torch.linspace(-1.1, 1.3, 17), "step": torch.tensor([7])}
original = {key: value.clone() for key, value in state.items()}
assert save_unsharded_safetensors(state, root / "direct.safetensors", chunk_bytes=11, floating_dtype=dtype)
dcp.save(state, checkpoint_id=root / "shards")
dcp_to_safetensors(root / "shards", root / "assembled.safetensors")
for path in (root / "direct.safetensors", root / "assembled.safetensors"):
    loaded = load_file(path)
    assert loaded.keys() == original.keys()
    for key, value in original.items():
        expected = value.to(dtype) if dtype and value.is_floating_point() and path.name == "direct.safetensors" else value
        assert loaded[key].dtype == expected.dtype and torch.equal(loaded[key], expected)
        assert state[key].dtype == value.dtype and torch.equal(state[key], value)
''', tmp_path, cast, env_overrides={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})


def test_dcp_can_export_again_after_releasing_shard_cache(tmp_path, run_python):
    run_python('''
from pathlib import Path
from unittest.mock import patch
import hashlib
import os
import sys

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file
from aura.base.utils.streaming_weights import _ShardReadCache, dcp_to_safetensors

root = Path(sys.argv[1])
shards = root / "dcp"
state = {"nested": {"weight": torch.arange(131077, dtype=torch.float32)}, "end": torch.tensor([17])}
dcp.save(state, checkpoint_id=shards)
fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards.iterdir()}
with (patch.object(_ShardReadCache, "WINDOW_BYTES", 4096),
      patch.object(os, "posix_fadvise", create=True) as advise):
    dcp_to_safetensors(shards, root / "first.safetensors")
    dcp_to_safetensors(shards, root / "second.safetensors")
if sys.platform == "linux":
    assert any(len(call.args) == 4 and call.args[2] > 0 for call in advise.call_args_list)
assert fingerprints == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in shards.iterdir()}
assert (root / "first.safetensors").read_bytes() == (root / "second.safetensors").read_bytes()
actual = load_file(root / "first.safetensors")
assert torch.equal(actual["nested.weight"], state["nested"]["weight"])
assert torch.equal(actual["end"], state["end"])
''', tmp_path, env_overrides={"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"})
