# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""PyTorch iterable adapter for the backend-independent streaming reader."""

from torch.utils.data import IterableDataset, get_worker_info

from aura.data_manager.streaming_reader import StreamingBatchLoader, StreamingReader


class StreamingDataset(StreamingReader, IterableDataset):
    def __iter__(self):
        if get_worker_info() is not None:
            raise ValueError("Streaming cursor has one owner; set num_workers=0")
        return super().__iter__()
