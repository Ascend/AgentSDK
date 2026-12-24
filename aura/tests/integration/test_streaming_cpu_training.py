# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Real CPU optimizer/checkpoint exercise; not a substitute for Aura/NPU ST."""

import copy
import json
from types import SimpleNamespace

import torch

from aura.data_manager.streaming_train_loader import build_streaming_dataloader


def update(model, optimizer, batch):
    inputs = torch.stack(batch["prompts"]).float() / 100
    optimizer.zero_grad()
    loss = (model(inputs).squeeze(-1) - inputs.sum(dim=-1)).square().mean()
    loss.backward()
    optimizer.step()


def test_twenty_cpu_steps_match_after_model_and_data_checkpoint_resume(tmp_path):
    path = tmp_path / "data.jsonl"
    rows = [{"input_ids": [i, i + 1]} for i in range(80)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = SimpleNamespace(
        data_loader={
            "streaming": True,
            "data_files": [str(path)],
            "chunk_size": 7,
            "shuffle_buffer_size": 11,
            "checkpoint_dir": str(tmp_path / "state"),
        },
        seq_length=2,
        dataset_additional_keys=[],
        global_batch_size=4,
        num_workers=0,
        no_shuffle=False,
        seed=42,
    )
    torch.manual_seed(1)
    initial = torch.nn.Linear(2, 1).state_dict()

    def components():
        model = torch.nn.Linear(2, 1)
        model.load_state_dict(initial)
        # This is a CPU state/resume test. Avoid the optional accelerator
        # foreach probe, which some NPU packages patch to initialize a device.
        return model, torch.optim.Adam(model.parameters(), lr=0.01, foreach=False, fused=False)

    reference_model, reference_optimizer = components()
    reference_loader, _, _ = build_streaming_dataloader(config)
    reference_ids = []
    for step in range(1, 21):
        batch = next(reference_loader)
        reference_ids.extend(int(tokens[0]) for tokens in batch["prompts"])
        update(reference_model, reference_optimizer, batch)
        reference_loader.commit(step)

    model, optimizer = components()
    loader, _, _ = build_streaming_dataloader(config)
    observed_ids = []
    for step in range(1, 11):
        batch = next(loader)
        observed_ids.extend(int(tokens[0]) for tokens in batch["prompts"])
        update(model, optimizer, batch)
        loader.commit(step)
    next(loader)
    next(loader)  # These prefetched batches have not trained and must replay on resume.
    loader.save_checkpoint(10)
    checkpoint = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict())}
    loader.iterator.close()

    resumed_model, resumed_optimizer = components()
    resumed_model.load_state_dict(checkpoint["model"])
    resumed_optimizer.load_state_dict(checkpoint["optimizer"])
    resumed, _, _ = build_streaming_dataloader(config, resume_step=10)
    for step in range(11, 21):
        batch = next(resumed)
        observed_ids.extend(int(tokens[0]) for tokens in batch["prompts"])
        update(resumed_model, resumed_optimizer, batch)
        resumed.commit(step)
    assert observed_ids == reference_ids
    assert sorted(observed_ids) == list(range(80))
    for key, expected in reference_model.state_dict().items():
        torch.testing.assert_close(resumed_model.state_dict()[key], expected, rtol=0, atol=0)
    reference_loader.iterator.close()
    resumed.iterator.close()
