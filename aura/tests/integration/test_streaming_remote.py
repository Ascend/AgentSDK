# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Real HTTP ranged IO; optional S3-compatible service integration (not OBS)."""

import itertools
import re
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aura.data_manager.streaming_dataset import StreamingDataset


@pytest.fixture
def parquet_file(tmp_path):
    path = tmp_path / "remote.parquet"
    schema = pa.schema([
        ("id", pa.int64()),
        ("input_ids", pa.list_(pa.int64())),
        ("labels", pa.list_(pa.int64())),
        ("batch_group", pa.int64()),
        ("prompt_id", pa.int64()),
        ("mini_batch_id", pa.int64()),
        ("payload", pa.binary()),
    ])
    with pq.ParquetWriter(path, schema, compression=None, use_dictionary=False) as writer:
        for first in range(0, 4096, 64):
            ids = list(range(first, first + 64))
            writer.write_table(pa.table({
                "id": ids,
                "input_ids": [[i, i + 1] for i in ids],
                "labels": [[i + 1] for i in ids],
                "batch_group": [i // 4 for i in ids],
                "prompt_id": [i // 2 for i in ids],
                "mini_batch_id": [i // 2 for i in ids],
                "payload": [b"x" * 8192] * 64,
            }, schema=schema))
    return path


def test_http_parquet_reads_ranges_and_resumes_without_local_copy(parquet_file, tmp_path, monkeypatch, request):
    traffic = []
    size = parquet_file.stat().st_size

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", '"immutable-test-v1"')
            self.end_headers()

        def do_GET(self):
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if match is None:
                self.send_error(400, "This test rejects whole-object GETs")
                return
            first = int(match[1])
            last = min(int(match[2]) if match[2] else size - 1, size - 1)
            count = last - first + 1
            traffic.append((first, last))
            self.send_response(206)
            self.send_header("Content-Length", str(count))
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            self.send_header("ETag", '"immutable-test-v1"')
            self.end_headers()
            with parquet_file.open("rb") as handle:
                handle.seek(first)
                self.wfile.write(handle.read(count))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client_dir = tmp_path / "client"
    client_dir.mkdir()
    monkeypatch.chdir(client_dir)
    uri = f"http://127.0.0.1:{server.server_port}/remote.parquet"
    try:
        reader = StreamingDataset(uri, chunk_size=8, storage_options={"block_size": 64 * 1024})
        iterator = iter(reader)
        assert [row["id"] for row in itertools.islice(iterator, 16)] == list(range(16))
        state = reader.state_dict()
        iterator.close()
        resumed = StreamingDataset(uri, chunk_size=8, storage_options={"block_size": 64 * 1024})
        resumed.load_state_dict(state)
        iterator = iter(resumed)
        assert [row["id"] for row in itertools.islice(iterator, 16)] == list(range(16, 32))
        iterator.close()
        assert traffic
        assert sum(last - first + 1 for first, last in traffic) < size // 4
        assert list(client_dir.iterdir()) == []
        request.node.user_properties.extend([
            ("remote_file_bytes", size), ("ranged_get_requests", len(traffic)),
            ("transferred_bytes", sum(last - first + 1 for first, last in traffic)),
        ])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_s3_compatible_parquet_streaming_cpu_training_and_resume(parquet_file, tmp_path, monkeypatch, request):
    pytest.importorskip("s3fs")
    pytest.importorskip("moto.server")
    import boto3
    import numpy as np
    import torch
    from moto.server import ThreadedMotoServer

    from aura.trainer.train_adapter.verl.full_async.controller_data import optimized_controller_dataloader

    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    endpoint = f"http://{host}:{port}"
    credentials = {"aws_access_key_id": "local-test", "aws_secret_access_key": "local-test"}
    client = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1", **credentials)
    traffic = []
    # Count real service GetObject ranges, independent of the filesystem reader.
    app = server._server.app

    def traced_app(environ, start_response):
        if environ.get("REQUEST_METHOD") == "GET":
            traffic.append(environ.get("HTTP_RANGE"))
        return app(environ, start_response)

    server._server.app = traced_app
    try:
        client.create_bucket(Bucket="streaming-test")
        size = parquet_file.stat().st_size
        with parquet_file.open("rb") as handle:
            client.put_object(Bucket="streaming-test", Key="data.parquet", Body=handle)
        parquet_file.unlink()
        client_dir = tmp_path / "s3-client"
        client_dir.mkdir()
        monkeypatch.chdir(client_dir)
        config = {
            "data_loader": {
                "streaming": True,
                "data_files": ["s3://streaming-test/data.parquet"],
                "chunk_size": 3,
                "checkpoint_dir": str(client_dir / "checkpoints"),
                "storage_options": {
                    "key": "local-test", "secret": "local-test",
                    "client_kwargs": {"endpoint_url": endpoint},
                    "default_block_size": 64 * 1024,
                },
            },
            "global_batch_size": 2,
            "n_samples_per_prompt": 2,
            "seq_length": 2,
            "num_workers": 0,
            "no_shuffle": True,
            "dataset_additional_keys": ["labels"],
        }
        model = torch.nn.Linear(2, 1, bias=False, device="cpu")
        torch.nn.init.zeros_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False, fused=False)

        def train(stream, steps):
            for step in steps:
                batch = next(stream)
                inputs = torch.from_numpy(np.stack(batch["input_ids"]))
                assert inputs[:, 0].tolist() == list(range(4 * (step - 1), 4 * step))
                assert batch["batch_group"] == [step - 1] * 4
                target = torch.from_numpy(np.concatenate(batch["labels"])).float() / 100
                optimizer.zero_grad()
                loss = (model(inputs.float() / 100).squeeze(-1) - target).square().mean()
                assert torch.isfinite(loss)
                loss.backward()
                before = model.weight.detach().clone()
                optimizer.step()
                assert torch.isfinite(model.weight).all()
                assert not torch.equal(before, model.weight)
                stream.commit(step)

        stream, _, _ = optimized_controller_dataloader(config, validate_num_samples=0, consumed_train_samples=0)
        with closing(stream.iterator):
            train(stream, range(1, 11))
            next(stream)  # Dispatched but untrained. It must be the first batch after resume.
            stream.save_checkpoint(10)
            state = stream.checkpoint_state(10)

        resumed, _, _ = optimized_controller_dataloader(
            config, validate_num_samples=0, consumed_train_samples=20, resume_step=10,
        )
        with closing(resumed.iterator):
            train(resumed, range(11, 21))

        ranges = [re.fullmatch(r"bytes=(\d+)-(\d+)", value or "") for value in traffic]
        assert ranges and all(ranges)
        transferred = sum(int(match[2]) - int(match[1]) + 1 for match in ranges)
        assert transferred < size // 4
        assert {p.relative_to(client_dir).as_posix() for p in client_dir.rglob("*")} == {
            "checkpoints", "checkpoints/step_10.pt",
        }
        assert "local-test" not in str(state)
        assert "ETag" in state["loader"]["dataset"]["source"]["file_identity"]["info"]
        request.node.user_properties.extend([
            ("optimizer_updates", resumed.committed_step), ("restored_data_step", 10),
            ("remote_file_bytes", size), ("ranged_get_requests", len(traffic)),
            ("transferred_bytes", transferred),
        ])
    finally:
        server.stop()
