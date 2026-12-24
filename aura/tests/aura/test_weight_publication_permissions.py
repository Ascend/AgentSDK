"""Exercise the real publication method without importing Ray or NPU packages."""
import ast
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

from aura.base.utils.weight_publication import validate_weight_directory


SOURCE = Path(__file__).resolve().parents[2] / "aura/controllers/rollout_controller/rollout_weight_manager.py"


def publication_manager(destination):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RolloutWeightManager")
    cls.decorator_list = []
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name in {"_move_weights", "_staged_weights"}]
    namespace = dict(os=os, shutil=shutil, tempfile=tempfile, contextmanager=contextmanager,
                     validate_weight_directory=validate_weight_directory)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(SOURCE), "exec"), namespace)
    destination.mkdir()
    manager = namespace["RolloutWeightManager"]()
    manager.inference_save_path = str(destination)
    manager.weights_version = 0
    manager.logger = Mock()
    return manager


@pytest.mark.parametrize("case", ["success", "chmod_failure", "empty"])
def test_publication_permissions(tmp_path, monkeypatch, case):
    src = tmp_path / "source"
    src.mkdir()
    manager = publication_manager(tmp_path / "published")
    destination = tmp_path / "published" / "weights_1"
    weight = src / "model.safetensors"
    if case != "empty":
        save_file({"weight": np.arange(2)}, weight)
        weight.chmod(0o600)
    real_chmod = os.chmod
    calls = []

    def chmod(path, mode):
        assert manager.weights_version == 0
        assert not destination.exists()
        calls.append(mode)
        if case == "chmod_failure":
            raise PermissionError("chmod denied")
        return real_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", chmod)
    if case == "success":
        manager._move_weights(str(src), 1)
        assert calls == [0o644]
        assert manager.weights_version == 1
        published = destination / weight.name
        assert published.stat().st_mode & 0o777 == 0o644
        assert published.read_bytes() == weight.read_bytes()
    else:
        with pytest.raises(RuntimeError, match="Failed to publish") as error:
            manager._move_weights(str(src), 1)
        if case == "chmod_failure":
            assert isinstance(error.value.__cause__, PermissionError)
        assert manager.weights_version == 0
        assert not destination.exists()
        assert not list(destination.parent.glob(".weights_*"))
