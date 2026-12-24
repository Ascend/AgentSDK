# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Exercise CPU-only dispatch, the HTTP boundary and native checkpoint compatibility."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import UploadFile

from aura.controllers.utils.array_batch import MAGIC, decode_array_batch, encode_array_batch


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.float16, torch.float32,
                                  torch.float64, torch.bool, torch.complex64])
def test_array_codec_preserves_dtype_values_and_metadata(dtype):
    value = torch.arange(12).reshape(3, 4).to(dtype).T
    batch = {"prompts": [value, torch.empty(0, dtype=dtype), torch.tensor(1, dtype=dtype)],
             "_streaming_delivery": {"stream": "input-v1", "sequence": 2},
             "meta": (None, True, "text", 2**63 - 1, -0.5, np.int64(7))}
    result = decode_array_batch(encode_array_batch(batch))
    for before, after in zip(batch["prompts"], result["prompts"]):
        assert before.dtype == after.dtype and torch.equal(before, after)
    assert result["_streaming_delivery"] == batch["_streaming_delivery"]
    assert result["meta"] == batch["meta"]
    assert isinstance(result["meta"][-1], np.int64)


def test_array_codec_preserves_lazy_conjugate_and_negative_views():
    original = torch.tensor([1 + 2j, -3 + 4j])
    views = [original.conj(), torch._neg_view(original)]
    result = decode_array_batch(encode_array_batch({"views": views}))
    for before, after in zip(views, result["views"]):
        assert before.dtype == after.dtype and torch.equal(before, after)
    assert torch.equal(original, torch.tensor([1 + 2j, -3 + 4j]))


@pytest.mark.parametrize("value", [np.array([object()]), np.array([1], dtype=np.longdouble),
                                   torch.ones(2, dtype=torch.bfloat16), {1: "key"}])
def test_unsupported_arrays_retain_legacy_torch_serialization(value):
    from aura.controllers.utils.async_http import _array_dumps

    assert _array_dumps({"value": value}) is None


@pytest.mark.parametrize("node", [
    ["array", "O", [1], "AA=="],
    ["array", "<i8", [-1], "AA=="],
    ["array", "<i8", [2], "invalid-base64"],
    ["dict", [["key", ["value", 1]], ["key", ["value", 2]]]],
])
def test_invalid_array_descriptors_are_rejected(node):
    with pytest.raises((ValueError, TypeError)):
        decode_array_batch(MAGIC + json.dumps(node).encode())


@pytest.mark.asyncio
async def test_real_sender_and_receiver_preserve_delivery_and_do_not_start_serializer_processes(monkeypatch):
    from aura.controllers.rollout_controller.rollout_server import RolloutServer
    from aura.controllers.utils import async_http

    accepted = []

    async def enqueue(batch, delivery_id):
        assert torch.equal(batch["prompts"][0], torch.tensor([1, 7, 9]))
        accepted.append(delivery_id)

    server = RolloutServer(SimpleNamespace(add_queue=SimpleNamespace(remote=enqueue)), None)

    async def post(session, url, body):
        assert body.startswith(MAGIC)
        upload = UploadFile(file=io.BytesIO(body), filename="batch.pt")
        await server.receive_batch(upload)
        assert upload.file.closed
        return {"status": 200}

    monkeypatch.setattr(async_http, "client_post", post)
    monkeypatch.setattr(async_http._executor, "submit", lambda *a, **kw: pytest.fail("Array batch started a process"))
    response = await async_http.async_send_batch(
        {"prompts": [np.array([1, 7, 9])], "_streaming_delivery": {"stream": "s", "sequence": 1}},
        "http://localhost/rollout/send_batch", session=object(),
    )
    assert response == {"status": 200} and accepted == [{"stream": "s", "sequence": 1}]


@pytest.mark.asyncio
async def test_new_sender_falls_back_for_an_older_torch_only_service(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from aura.controllers.utils import async_http

    requests = []

    async def old_post(session, url, body):
        requests.append(body)
        if body.startswith(MAGIC):
            return {"status": 400}
        batch = torch.load(io.BytesIO(body), weights_only=False)
        assert torch.equal(batch["prompts"][0], torch.tensor([3, 9]))
        return {"status": 200}

    monkeypatch.setattr(async_http, "client_post", old_post)
    with ThreadPoolExecutor(1) as executor:
        monkeypatch.setattr(async_http, "_executor", executor)
        result = await async_http.async_send_batch(
            {"prompts": [np.array([3, 9])]}, "http://localhost", session=object(),
        )
    assert result == {"status": 200} and len(requests) == 2


def test_fast_tokenizer_snapshot_preserves_templates():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from aura.data_manager.cpu_tokenizer import CpuTokenizer

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "user": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", clean_up_tokenization_spaces=False,
        chat_template="{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}",
    )
    snapshot = CpuTokenizer.from_tokenizer(tokenizer)
    chat = [{"role": "user", "content": "hello"}]
    expected = tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False)
    assert snapshot.apply_chat_template(chat) == expected
    assert snapshot.encode("hello", add_special_tokens=False) == [1]
    tokenizer.clean_up_tokenization_spaces = True
    assert CpuTokenizer.from_tokenizer(tokenizer) is None
