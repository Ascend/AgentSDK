# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Atomic publication of model/data checkpoint metadata."""

import json
import os
import tempfile
from pathlib import Path


def atomic_write(path, write):
    """Publish a binary writer's output, syncing both the file and its directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def atomic_write_text(path, content):
    """Replace *path* atomically with UTF-8 text."""
    atomic_write(path, lambda handle: handle.write(content.encode("utf-8")))


def atomic_write_json(path, value):
    """Serialize JSON deterministically and replace *path* atomically."""
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")
