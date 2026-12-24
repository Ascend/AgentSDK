# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""A failed publish must leave the last committed checkpoint pointer intact."""
import json
import stat

import pytest

from aura.base.utils import atomic_io


def test_failed_replace_preserves_old_pointer_and_cleans_temporary(tmp_path, monkeypatch):
    pointer = tmp_path / "latest.txt"
    pointer.write_text("20")

    def fail_replace(*args):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(atomic_io.os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failure"):
        atomic_io.atomic_write_text(pointer, "40")
    assert pointer.read_text() == "20"
    assert list(tmp_path.iterdir()) == [pointer]


def test_json_state_is_published_in_new_checkpoint_directory(tmp_path, monkeypatch):
    synced = []
    fsync = atomic_io.os.fsync

    def sync(fd):
        synced.append(stat.S_ISDIR(atomic_io.os.fstat(fd).st_mode))
        fsync(fd)

    monkeypatch.setattr(atomic_io.os, "fsync", sync)
    state = tmp_path / "step_20" / "state.json"
    atomic_io.atomic_write_json(state, {"completed_steps": 20})
    assert json.loads(state.read_text()) == {"completed_steps": 20}
    assert synced == [False, True]


def test_failed_binary_writer_keeps_the_committed_checkpoint(tmp_path):
    checkpoint = tmp_path / "step_20.pt"
    checkpoint.write_bytes(b"committed")

    def fail_write(handle):
        handle.write(b"incomplete")
        raise OSError("serialization failed")

    with pytest.raises(OSError, match="serialization failed"):
        atomic_io.atomic_write(checkpoint, fail_write)
    assert checkpoint.read_bytes() == b"committed"
    assert list(tmp_path.iterdir()) == [checkpoint]
