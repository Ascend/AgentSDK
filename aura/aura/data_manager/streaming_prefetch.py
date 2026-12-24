# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Bounded batch prefetch with consumer-position checkpoint snapshots."""

import copy
import queue
import threading

from aura.data_manager.streaming_config import MAX_PREFETCH_BATCHES


class PrefetchedBatches:
    """One thread owns the reader; each queued batch carries its own cursor.

    Checkpointing exposes only the last delivered batch's snapshot, never the
    producer's later cursor. Undelivered prefetch is discarded on close/resume.
    The queue holds capacity batches plus at most one batch under construction.
    Construction, length, and state inspection do not start the producer.
    """

    def __init__(self, loader, capacity):
        if type(capacity) is not int or not 1 <= capacity <= MAX_PREFETCH_BATCHES:
            raise ValueError(f'prefetch_batches must be an integer between 1 and {MAX_PREFETCH_BATCHES}')
        self.loader = loader
        self.capacity = capacity
        self.queue = queue.Queue(maxsize=capacity)
        self.stop = threading.Event()
        self.thread = None
        self.finished = False
        self.delivered_state = copy.deepcopy(loader.state_dict())

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        # Like DataLoader, iteration starts prefetch after checkpoint restore.
        # It can overlap controller setup before the first requested batch.
        if self.thread is None and not self.stop.is_set():
            self.thread = threading.Thread(target=self._produce, name='aura-stream-prefetch', daemon=True)
            self.thread.start()
        return self

    def _put(self, value):
        while not self.stop.is_set():
            try:
                self.queue.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def _produce(self):
        iterator = None
        try:
            iterator = iter(self.loader)
            while not self.stop.is_set():
                try:
                    batch = next(iterator)
                except StopIteration:
                    self._put(('end', None, None))
                    return
                self._put(('batch', batch, copy.deepcopy(self.loader.state_dict())))
        except BaseException as error:
            self._put(('error', error, None))
        finally:
            if iterator is not None and hasattr(iterator, 'close'):
                iterator.close()

    def __next__(self):
        if self.finished or self.stop.is_set():
            raise StopIteration
        if self.thread is None:
            iter(self)
        kind, value, state = self.queue.get()
        if kind == 'batch':
            self.delivered_state = state
            return value
        self.finished = True
        self.close()
        if kind == 'error':
            raise value
        raise StopIteration

    def state_dict(self):
        return copy.deepcopy(self.delivered_state)

    def load_state_dict(self, state):
        if self.thread is not None:
            raise RuntimeError('Restore prefetch state before starting its producer')
        self.loader.load_state_dict(state)
        self.delivered_state = copy.deepcopy(state)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError('Prefetch reader did not stop; configure finite storage I/O timeouts')
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
