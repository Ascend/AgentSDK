# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""CPU array batch transport without loading a training backend in the sender."""

import base64
import json
import sys

import numpy as np

MAGIC = b"AURA-ARRAY-BATCH\x00\x01"


def encode_array_batch(batch):
    """Encode numeric arrays and ordinary metadata; unsupported batches use torch transport."""
    def encode(value):
        torch = sys.modules.get("torch")
        tensor_type = getattr(torch, "Tensor", None)
        if isinstance(tensor_type, type) and isinstance(value, tensor_type):
            if value.device.type != "cpu":
                raise TypeError("Array transport requires CPU tensors")
            value = value.detach().resolve_conj().resolve_neg().numpy()
        if isinstance(value, np.ndarray):
            if value.dtype.char not in "?bBhHiIlLqQefdFD" or value.dtype.fields is not None:
                raise TypeError("Array transport requires numeric arrays")
            return ["array", value.dtype.str, list(value.shape),
                    base64.b64encode(value.tobytes(order="C")).decode("ascii")]
        if isinstance(value, np.generic):
            array = encode(np.asarray(value))
            array[0] = "scalar"
            return array
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("Array batch keys must be strings")
            return ["dict", [[key, encode(item)] for key, item in value.items()]]
        if isinstance(value, (list, tuple)):
            return ["tuple" if isinstance(value, tuple) else "list", [encode(item) for item in value]]
        if value is None or type(value) in (str, int, float, bool):
            return ["value", value]
        raise TypeError(f"Unsupported batch value: {type(value).__name__}")

    return MAGIC + json.dumps(encode(batch), separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_array_batch(body):
    """Reconstruct CPU tensors in the rollout process, which already owns PyTorch."""
    import torch

    if not body.startswith(MAGIC):
        raise ValueError("Unsupported array batch version")

    def decode(node):
        kind = node[0]
        if kind in ("array", "scalar") and len(node) == 4:
            dtype = np.dtype(node[1])
            if dtype.char not in "?bBhHiIlLqQefdFD" or dtype.fields is not None:
                raise ValueError("Array batch requires numeric dtypes")
            shape = node[2]
            if any(type(size) is not int or size < 0 for size in shape):
                raise ValueError("Invalid array batch shape")
            array = np.frombuffer(base64.b64decode(node[3], validate=True), dtype=dtype).reshape(shape)
            if kind == "scalar":
                if shape:
                    raise ValueError("Invalid NumPy scalar shape")
                return array[()]
            return torch.from_numpy(array.astype(dtype.newbyteorder("="), copy=True))
        if kind == "dict" and len(node) == 2:
            result = {}
            for key, item in node[1]:
                if not isinstance(key, str) or key in result:
                    raise ValueError("Invalid or duplicate array batch key")
                result[key] = decode(item)
            return result
        if kind in ("list", "tuple") and len(node) == 2:
            values = [decode(item) for item in node[1]]
            return tuple(values) if kind == "tuple" else values
        if kind == "value" and len(node) == 2 and (node[1] is None or type(node[1]) in (str, int, float, bool)):
            return node[1]
        raise ValueError("Invalid array batch node")

    result = decode(json.loads(body[len(MAGIC):]))
    if not isinstance(result, dict):
        raise ValueError("Array batch must be a dictionary")
    return result
