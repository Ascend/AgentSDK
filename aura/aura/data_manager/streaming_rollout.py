# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Keep source batch boundaries while rollout tasks complete out of order."""

from collections import OrderedDict


class OrderedRolloutBatches:
    """Buffer only the in-flight source batches and release their completed prefix.

    A failed sample invalidates its prompt's sampling group, matching the
    existing full-group normalization rule. Dummy samples retain source indexes.
    """

    def __init__(self, metadata):
        self.batches = OrderedDict()
        self.owners = {}
        self.results = {}
        for index, meta in metadata.items():
            delivery = meta["_delivery"]
            key = (delivery["stream"], delivery["sequence"])
            batch = self.batches.setdefault(key, {"delivery": delivery, "metadata": OrderedDict()})
            batch["metadata"][index] = meta
            self.owners[str(index)] = index, key
        keys = list(self.batches)
        if any(current[0] != previous[0] or current[1] != previous[1] + 1
               for previous, current in zip(keys, keys[1:])):
            raise ValueError("Streaming rollout source batches must be contiguous and ordered")

    def add(self, task_id, trajectory):
        if str(task_id) not in self.owners:
            raise ValueError("Unknown or duplicate streaming rollout task")
        index, key = self.owners[str(task_id)]
        meta = self.batches[key]["metadata"][index]
        if trajectory is not None and (str(trajectory["idx"]) != str(index)
                                       or str(trajectory["prompt_id"]) != str(meta["prompt_id"])):
            raise ValueError("Streaming rollout result does not match its source task")
        self.owners.pop(str(task_id))
        self.results[index] = trajectory
        return self.ready()

    def ready(self):
        ready = []
        while self.batches:
            key = next(iter(self.batches))
            batch = self.batches[key]
            if any(index not in self.results for index in batch["metadata"]):
                break
            self.batches.pop(key)
            batch["results"] = {index: self.results.pop(index) for index in batch["metadata"]}
            ready.append(batch)
        return ready

    @staticmethod
    def trajectories(batch, make_dummy):
        failed_prompts = {meta["prompt_id"] for index, meta in batch["metadata"].items()
                          if batch["results"][index] is None}
        trajectories = []
        for index, meta in batch["metadata"].items():
            result = batch["results"][index]
            if meta["prompt_id"] in failed_prompts:
                result = make_dummy(meta["prompt_id"])
                result["idx"] = index
            trajectories.append(result)
        return trajectories

    def finish(self):
        if self.batches or self.owners or self.results:
            raise RuntimeError("Streaming rollout ended before every source task completed")
