"""Offline tests of the preconverted GGUF worker and its immutable reports."""
import hashlib
import json
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from edugraph_classify import multilabel_benchmark as benchmark
from edugraph_classify.dataset import file_sha256
from edugraph_classify.learning_data import write_json


@pytest.fixture
def case(tmp_path, monkeypatch):
    root = "gs://test-bucket/runpod"
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    image_lock = tmp_path / "image.lock"
    image_lock.write_bytes(b"image")
    (tmp_path / "uv.lock").write_bytes(b"current")
    rows = [{"id": name, "image_path": f"images/{name}.png", "image_sha256": name * 64, "prompt_tokens": 90}
            for name in ("a", "b")]
    write_json(tmp_path / "rows.json", rows)
    weights, gguf = {}, {}
    for name, key in [("model-BF16.gguf", "language_bf16"), ("model-Q4_K_M.gguf", "language_quantized"),
                      ("mmproj-BF16.gguf", "mmproj_bf16")]:
        digest = hashlib.sha256(name.encode()).hexdigest()
        gguf[key] = {"sha256": digest}
        weights[name] = {"uri": f"{root}/inference/gguf/sha256/{digest}/{name}",
                         "sha256": digest, "bytes": len(name)}
    export = {"gguf": gguf, "output_policy_sha256": "e" * 64, "native_release": "f" * 40}
    write_json(candidate / "export.json", export)
    image = {"uri": "example.org/benchmark@sha256:" + "a" * 64,
             "commit": "b" * 40, "lock_sha256": file_sha256(image_lock)}
    execution = {"gpu_type": "NVIDIA H100 PCIe", "gpu_count": 1, "minimum_vram_gib": 75,
                 "minimum_ram_gib": 48, "minimum_vcpus": 8, "max_compute_hour_usd": 2.89}
    job = {"image": image, "execution": execution, "root_uri": root, "run_id": "test-run",
           "code_commit": "c" * 40, "uv_lock_sha256": file_sha256(tmp_path / "uv.lock"),
           "rows_sha256": file_sha256(tmp_path / "rows.json"), "validation_count": len(rows),
           "weights": weights, "native_release": export["native_release"],
           "output_policy_sha256": export["output_policy_sha256"]}
    write_json(tmp_path / "job.json", job)
    env = {"EDUGRAPH_RUN_ID": job["run_id"], "EDUGRAPH_EXPECTED_COMMIT": job["code_commit"],
           "EDUGRAPH_CODE_COMMIT": image["commit"], "EDUGRAPH_LLAMA_CPP_COMMIT": benchmark.MULTILABEL_LLAMA_COMMIT,
           "EDUGRAPH_BUNDLE_SHA256": "d" * 64, "RUNPOD_POD_ID": "pod", "RUNPOD_API_KEY": "unused",
           "EDUGRAPH_DEADLINE": "200"}
    pod = {"id": "pod", "name": job["run_id"], "machine": {"secureCloud": True},
           "costPerHr": "2.89", "gpuCount": 1, "imageName": image["uri"], "desiredStatus": "RUNNING",
           "private_field": "request-only"}
    observed = {"gpus": [{"name": "H100 PCIe", "memory_gib": 79}], "gpu_count": 1,
                "cpu_count": 16, "host_ram_bytes": 100_000_000_000}
    client, timer_factory = Mock(), Mock()
    client.get.return_value = pod
    store, markers, published = Mock(), {}, {}
    store.read_json.side_effect = markers.get

    def complete(data, uri):
        assert uri not in markers
        markers[uri] = json.loads(json.dumps(data))

    def download(ref, path):
        assert ref == weights[path.name] and path.parent == candidate
        path.write_bytes(path.name.encode())
        assert file_sha256(path) == ref["sha256"]

    def publish(ref):
        assert ref.sha256 == file_sha256(ref.path)
        published[ref.uri] = ref.path.read_bytes()

    store.complete.side_effect = complete
    store.download.side_effect = download
    store.writer.put_file.side_effect = publish
    register = Mock()
    monkeypatch.setattr(benchmark.signal, "signal", register)
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(time=lambda: 120, monotonic=benchmark.time.monotonic))
    worker = dict(bundle=tmp_path, env=env, image_lock=image_lock, client_factory=Mock(return_value=client),
                  store_factory=Mock(return_value=store), capacity=Mock(return_value=observed),
                  timer_factory=timer_factory, execute=Mock(return_value={"status": "completed"}))
    sampler = MagicMock()
    sampler.return_value.__enter__.return_value.summary.return_value = {"peak_memory_mib": 54001}

    def replay(directory, images, inputs, output, *, precision, binary, progress, stop_requested):
        assert directory == candidate and images == tmp_path and inputs == rows
        assert binary == Path("/opt/llama.cpp/build/bin/llama-server")
        assert not stop_requested()
        output.parent.mkdir(exist_ok=True)
        with output.open("xb") as stream:
            for done, row in enumerate(inputs, 1):
                stream.write((json.dumps({"id": row["id"], "precision": precision}) + "\n").encode())
                progress(done, len(inputs))
        return {"total": len(inputs), "sha256": file_sha256(output), "precision": precision}

    replay_args = dict(bundle=tmp_path, job=job, rows=rows, store=store, runtime={"device": "mock"},
                       replay=Mock(side_effect=replay), sampler=sampler, stop_requested=lambda: False)
    return SimpleNamespace(bundle=tmp_path, job=job, env=env, image_lock=image_lock, rows=rows,
                           worker=worker, replay_args=replay_args, replay=replay, client=client, pod=pod,
                           sampler=sampler, register=register, store=store, markers=markers, published=published,
                           root=f"{root}/benchmarks/test-run", failure=f"{root}/attempts/test-run/pod/failure.json")


@pytest.mark.parametrize("env_key", [
    "EDUGRAPH_RUN_ID", "EDUGRAPH_EXPECTED_COMMIT", "EDUGRAPH_CODE_COMMIT", "EDUGRAPH_LLAMA_CPP_COMMIT",
])
def test_read_job_checks_launch_identity(case, env_key):
    assert benchmark.read_job(case.bundle, case.image_lock, case.env) == (case.job, case.rows)
    case.env[env_key] = "changed"
    with pytest.raises(ValueError, match="identity"):
        benchmark.read_job(case.bundle, case.image_lock, case.env)


@pytest.mark.parametrize("key,value,message", [
    ("run_id", "invalid run", "identity"), ("code_commit", "main", "identity"),
    ("uv_lock_sha256", "0" * 64, "identity"), ("rows_sha256", "0" * 64, "validation"),
    ("validation_count", 1, "validation"), ("output_policy_sha256", "0" * 64, "policy"),
    ("native_release", "0" * 40, "native release"),
])
def test_read_job_rejects_changed_pins(case, key, value, message):
    write_json(case.bundle / "job.json", {**case.job, key: value})
    with pytest.raises(ValueError, match=message):
        benchmark.read_job(case.bundle, case.image_lock, case.env)


@pytest.mark.parametrize("rows", [[], {"a": 1}])
def test_read_job_requires_nonempty_row_array(case, rows):
    write_json(case.bundle / "rows.json", rows)
    case.job.update(rows_sha256=file_sha256(case.bundle / "rows.json"), validation_count=len(rows))
    write_json(case.bundle / "job.json", case.job)
    with pytest.raises(ValueError, match="validation"):
        benchmark.read_job(case.bundle, case.image_lock, case.env)


@pytest.mark.parametrize("name,key,value", [
    ("model-Q4_K_M.gguf", "sha256", "invalid"), ("model-BF16.gguf", "sha256", "c" * 64),
    ("mmproj-BF16.gguf", "uri", "gs://unexpected-bucket/projector"),
])
def test_read_job_rejects_weight_substitution(case, name, key, value):
    case.job["weights"][name][key] = value
    write_json(case.bundle / "job.json", case.job)
    with pytest.raises(ValueError, match="weight reference"):
        benchmark.read_job(case.bundle, case.image_lock, case.env)


def test_replay_publishes_both_precisions_progress_and_verified_completion(case):
    result = benchmark.run_preconverted(**case.replay_args)
    assert result == case.markers[case.root + "/completed.json"]
    assert result["status"] == "completed" and result["job_sha256"] == file_sha256(case.bundle / "job.json")
    assert result["runtime"] == case.replay_args["runtime"]
    assert [c.args[1].name for c in case.store.download.call_args_list] == [
        "mmproj-BF16.gguf", "model-Q4_K_M.gguf", "model-BF16.gguf"]
    assert list(result["results"]) == ["Q4_K_M", "BF16"]
    assert len(case.published) == 2
    assert case.sampler.return_value.__exit__.call_count == 2
    for precision, stats in result["results"].items():
        prefix = case.root + "/progress/" + precision
        for done in (1, 2):
            marker = case.markers[prefix + f"-{done:06d}.json"]
            assert marker["done"] == done and marker["total"] == 2
            assert marker["precision"] == precision and marker["gpu"] == {"peak_memory_mib": 54001}
        ref = stats["predictions"]
        assert ref == case.markers[prefix + "-saved.json"]["predictions"]
        assert ref["uri"] == f'{case.root}/predictions/{ref["sha256"]}.jsonl'
        assert ref["size"] == len(case.published[ref["uri"]])
        assert [json.loads(row) for row in case.published[ref["uri"]].splitlines()] == [
            {"id": row["id"], "precision": precision} for row in case.rows]
    with pytest.raises(ValueError, match="already exists"):
        benchmark.run_preconverted(**case.replay_args)
    assert case.store.download.call_count == 3


def test_replay_refuses_corrupt_projector_before_inference(case):
    case.job["weights"]["mmproj-BF16.gguf"]["bytes"] += 1
    with pytest.raises(ValueError, match="length"):
        benchmark.run_preconverted(**case.replay_args)
    case.replay_args["replay"].assert_not_called()
    assert not case.published


@pytest.mark.parametrize("drift", [{"total": 1}, {"sha256": "0" * 64}])
def test_replay_rechecks_report_before_upload(case, drift):
    case.replay_args["replay"].side_effect = lambda *a, **kw: {**case.replay(*a, **kw), **drift}
    with pytest.raises(ValueError, match="count or digest"):
        benchmark.run_preconverted(**case.replay_args)
    assert not case.published and case.root + "/completed.json" not in case.markers


def test_replay_requires_completion_readback(case):
    case.store.read_json.side_effect = [None, {"status": "unknown"}]
    with pytest.raises(ValueError, match="completion"):
        benchmark.run_preconverted(**case.replay_args)
    assert len(case.published) == 2


def test_stop_between_precisions_preserves_first_report(case):
    case.replay_args["stop_requested"] = lambda: bool(case.published)
    with pytest.raises(InterruptedError, match="next precision"):
        benchmark.run_preconverted(**case.replay_args)
    assert len(case.published) == 1
    assert case.markers[case.root + "/progress/Q4_K_M-saved.json"]["predictions"]["uri"] in case.published
    assert case.root + "/completed.json" not in case.markers
    assert case.store.download.call_count == 2


def test_worker_terminates_after_success_and_installs_deadline_and_signal_guards(case):
    assert benchmark.run_worker(**case.worker) == {"status": "completed"}
    case.worker["timer_factory"].assert_called_once()
    delay, watchdog = case.worker["timer_factory"].call_args.args
    timer = case.worker["timer_factory"].return_value
    assert delay == 80 and timer.daemon
    timer.start.assert_called_once()
    timer.cancel.assert_called_once()
    case.client.terminate.assert_called_once_with("pod")
    case.client.stop.assert_not_called()
    (bundle, job, rows, store, runtime), kwargs = case.worker["execute"].call_args
    assert (bundle, job, rows, store) == (case.bundle, case.job, case.rows, case.store)
    assert runtime["resources"] == case.worker["capacity"].return_value
    assert runtime["compute_hour_usd"] == 2.89 and runtime["bundle_sha256"] == case.env["EDUGRAPH_BUNDLE_SHA256"]
    assert "private_field" not in runtime["pod"]
    assert not kwargs["stop_requested"]()
    signum, handler = case.register.call_args.args
    assert signum == signal.SIGTERM
    handler(signum, None)
    assert kwargs["stop_requested"]()
    watchdog()
    case.client.stop.assert_called_once_with("pod")


@pytest.mark.parametrize("change,message", [
    ({"id": "another"}, "identity"), ({"name": "other-run"}, "identity"),
    ({"gpuCount": 2}, "identity"), ({"imageName": "mutable"}, "identity"),
    ({"machine": {"secureCloud": False}}, "Secure"), ({"costPerHr": 2.90}, "rate"),
])
def test_worker_rejects_unapproved_pod_and_stops(case, change, message):
    case.pod.update(change)
    with pytest.raises(ValueError, match=message):
        benchmark.run_worker(**case.worker)
    case.worker["execute"].assert_not_called()
    assert case.markers[case.failure]["status"] == "failed"
    case.client.stop.assert_called_once_with("pod")
    case.client.terminate.assert_not_called()
    case.worker["timer_factory"].return_value.cancel.assert_called_once()


def test_worker_capacity_guard_stops_before_execution(case):
    case.worker["capacity"].return_value["gpus"][0]["memory_gib"] = 20
    with pytest.raises(ValueError, match="GPU memory"):
        benchmark.run_worker(**case.worker)
    case.worker["execute"].assert_not_called()
    case.client.stop.assert_called_once_with("pod")


def test_worker_bad_image_lock_stops_without_storage_or_execution(case):
    case.image_lock.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="identity"):
        benchmark.run_worker(**case.worker)
    case.worker["store_factory"].assert_not_called()
    case.worker["execute"].assert_not_called()
    case.client.stop.assert_called_once_with("pod")


def test_second_pass_failure_preserves_first_and_sanitizes_failure(case, capsys):
    def two_passes(*args, **kwargs):
        def replay(*a, **kw):
            if kw["precision"] == "BF16":
                raise RuntimeError("sensitive exception details")
            return case.replay(*a, **kw)

        return benchmark.run_preconverted(*args, **kwargs, replay=replay, sampler=case.sampler)

    case.worker["execute"] = two_passes
    with pytest.raises(RuntimeError, match="sensitive"):
        benchmark.run_worker(**case.worker)
    failure = case.markers[case.failure]
    assert failure["errors"][0]["error_type"] == "RuntimeError"
    output = capsys.readouterr().out
    assert json.loads(output) == failure and "sensitive" not in output
    assert case.markers[case.root + "/progress/Q4_K_M-saved.json"]["predictions"]["uri"] in case.published
    assert len(case.published) == 1 and case.root + "/completed.json" not in case.markers
    case.client.stop.assert_called_once_with("pod")
    case.client.terminate.assert_not_called()
