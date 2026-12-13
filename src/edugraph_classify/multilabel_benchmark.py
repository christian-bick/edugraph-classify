"""Evaluate already converted GGUFs on one Secure Pod, without re-exporting.

The bootstrap authenticates the input archive before importing this module.
Rows contain image identity and rendering controls only. Scoring happens on
the original prepared split after the predictions have been retrieved.
"""
from __future__ import annotations

import json
import os
import signal
import threading
import time
from pathlib import Path

from .checkpoint_storage import GcsBundles
from .dataset import file_sha256
from .gcs_artifacts import LocalArtifact, split_gcs_uri
from .gguf_export import MULTILABEL_LLAMA_COMMIT
from .inference_benchmark import GpuSampler
from .inference_benchmark_config import COMMIT, RUN_ID, SHA256
from .inference_benchmark_resources import local_resources, require_capacity
from .inference_benchmark_worker import sanitized_errors
from .multilabel_replay import replay_split
from .providers.runpod import RunpodPodClient, checked_hourly_rate, public_status, require_secure

BINARY = Path("/opt/llama.cpp/build/bin/llama-server")
LANGUAGE = {"Q4_K_M": "language_quantized", "BF16": "language_bf16"}


def read_job(bundle: Path, image_lock: Path, env) -> tuple[dict, list[dict]]:
    job = json.loads((bundle / "job.json").read_bytes())
    image = job["image"]
    if (not RUN_ID.fullmatch(job["run_id"]) or job["run_id"] != env["EDUGRAPH_RUN_ID"]
            or not COMMIT.fullmatch(job["code_commit"]) or job["code_commit"] != env["EDUGRAPH_EXPECTED_COMMIT"]
            or image["commit"] != env["EDUGRAPH_CODE_COMMIT"]
            or env["EDUGRAPH_LLAMA_CPP_COMMIT"] != MULTILABEL_LLAMA_COMMIT
            or file_sha256(image_lock) != image["lock_sha256"]
            or file_sha256(bundle / "uv.lock") != job["uv_lock_sha256"]):
        raise ValueError("benchmark code, lock or image identity differs from preparation")
    rows_path = bundle / "rows.json"
    rows = json.loads(rows_path.read_bytes())
    if (file_sha256(rows_path) != job["rows_sha256"] or not isinstance(rows, list) or not rows
            or len(rows) != job["validation_count"]):
        raise ValueError("expected the complete pinned validation split")
    export = json.loads((bundle / "candidate/export.json").read_bytes())
    if (export["output_policy_sha256"] != job["output_policy_sha256"]
            or export["native_release"] != job["native_release"]):
        raise ValueError("native release or output policy mismatch")
    expected = {"mmproj-BF16.gguf": "mmproj_bf16",
                **{f"model-{precision}.gguf": key for precision, key in LANGUAGE.items()}}
    for name, key in expected.items():
        ref = job["weights"][name]
        sha = ref["sha256"]
        if (not SHA256.fullmatch(sha) or sha != export["gguf"][key]["sha256"]
                or ref["uri"] != f'{job["root_uri"]}/inference/gguf/sha256/{sha}/{name}'):
            raise ValueError("weight reference differs from verified export")
    split_gcs_uri(job["root_uri"])
    return job, rows


def run_preconverted(bundle: Path, job: dict, rows: list[dict], store, runtime: dict, *,
                      stop_requested, binary=BINARY, replay=replay_split, sampler=GpuSampler):
    """Preserve each completed precision even if the second pass fails."""
    root = f'{job["root_uri"]}/benchmarks/{job["run_id"]}'
    completed = root + "/completed.json"
    if store.read_json(completed) is not None:
        raise ValueError("a completed benchmark already exists")
    start = time.monotonic()
    candidate = bundle / "candidate"
    results = {}
    identity = {"run_id": job["run_id"], "job_sha256": file_sha256(bundle / "job.json"),
                "code_commit": job["code_commit"], "runtime": runtime}

    def mark(name, **details):
        store.complete({"elapsed_seconds": time.monotonic() - start, **details},
                       root + "/progress/" + name + ".json")

    def fetch(name):
        ref = job["weights"][name]
        path = candidate / name
        store.download(ref, path)  # verifies SHA-256 after transfer
        if path.stat().st_size != ref["bytes"]:
            raise ValueError("weight file length mismatch")

    mark("started", **identity)
    fetch("mmproj-BF16.gguf")
    for precision in LANGUAGE:
        if stop_requested():
            raise InterruptedError("stopped before the next precision")
        mark(precision + "-loading")
        fetch(f"model-{precision}.gguf")
        mark(precision + "-downloaded")
        output = bundle / "reports" / f"{precision}.jsonl"
        with sampler() as gpu:
            def progress(done, total):
                mark(f"{precision}-{done:06d}", precision=precision, done=done,
                     total=total, gpu=gpu.summary())

            stats = replay(candidate, bundle, rows, output, precision=precision, binary=binary,
                           progress=progress, stop_requested=stop_requested)
        if stats["total"] != len(rows) or stats["sha256"] != file_sha256(output):
            raise ValueError("prediction count or digest changed before publication")
        ref = LocalArtifact(output.name, output, f'{root}/predictions/{stats["sha256"]}.jsonl',
                            stats["sha256"], output.stat().st_size)
        store.writer.put_file(ref)
        results[precision] = {**stats, "predictions": ref.to_mapping(), "gpu": gpu.summary()}
        mark(precision + "-saved", **results[precision])
    result = {**identity, "status": "completed", "results": results, "elapsed_seconds": time.monotonic() - start}
    store.complete(result, completed)
    if store.read_json(completed) != result:
        raise ValueError("benchmark completion could not be verified")
    return result


def run_worker(bundle: Path, *, env=os.environ, image_lock=Path("/app/uv.lock"),
               client_factory=RunpodPodClient, store_factory=GcsBundles.from_environment,
               capacity=local_resources, execute=run_preconverted, timer_factory=threading.Timer):
    """Enforce the launch deadline on the Pod as well as in the local monitor."""
    pod_id = env["RUNPOD_POD_ID"]
    client = client_factory(env["RUNPOD_API_KEY"])
    stop = threading.Event()
    timer = timer_factory(max(0, float(env["EDUGRAPH_DEADLINE"]) - time.time()), lambda: client.stop(pod_id))
    timer.daemon = True
    timer.start()
    completed = False
    store = job = None
    try:
        job, rows = read_job(bundle, image_lock, env)
        store = store_factory()
        pod = client.get(pod_id)
        require_secure(pod)
        config = job["execution"]
        price = checked_hourly_rate(pod, config["max_compute_hour_usd"])
        if (pod["id"] != pod_id or pod["name"] != job["run_id"] or pod["gpuCount"] != 1
                or pod["imageName"] != job["image"]["uri"]):
            raise ValueError("unexpected Pod identity")
        runtime = {"pod": public_status(pod), "compute_hour_usd": price,
                   "resources": require_capacity(capacity(), config),
                   "bundle_sha256": env["EDUGRAPH_BUNDLE_SHA256"]}
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        result = execute(bundle, job, rows, store, runtime, stop_requested=stop.is_set)
        completed = result["status"] == "completed"
        return result
    except Exception as error:
        failure = {"status": "failed", "errors": sanitized_errors(error)}
        print(json.dumps(failure), flush=True)
        if store is not None:
            store.complete(failure, f'{job["root_uri"]}/attempts/{job["run_id"]}/{pod_id}/failure.json')
        raise
    finally:
        timer.cancel()
        if completed:
            client.terminate(pod_id)
        else:
            client.stop(pod_id)


if __name__ == "__main__":  # pragma: no cover - launched by the verified Pod bootstrap
    try:
        run_worker(Path.cwd())
    except Exception:
        raise SystemExit(1) from None
