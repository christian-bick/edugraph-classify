"""Runpod container entrypoint. No account-wide Runpod key is injected into Pods."""
from __future__ import annotations

import json
import multiprocessing
import os
import signal
import tempfile
import threading
import time
import traceback
from datetime import timedelta
from pathlib import Path

from .checkpoint_storage import GcsBundles, unpack_verified
from .dataset import file_sha256
from .learning_data import verify_prepared, write_json
from .providers.runpod import (RunpodPodClient, RunpodError, public_status, require_secure,
                              require_gpu_count, checked_hourly_rate)
from .runpod_config import validate_runpod_recipe
from .self_hosted_run import execute_self_hosted
from .training_tracking import WandbTracker
from .multilabel import uses_multilabel
from .training_group import TrainingGroup


def _train_rank(rank, *args):
    try:
        _execute_rank(rank, *args)
    except Exception as error:
        # torch.spawn sends formatted exceptions to the parent. Keep secret values out.
        _report_failure(error, rank=rank)
        raise RuntimeError("training rank failed") from None


def _probe_collectives(rank, count, device):
    """Test adapter-sized transfers before model loading, without changing training timeouts or RNG."""
    import torch
    import torch.distributed as dist

    start = time.monotonic()

    def wait(work):
        remaining = 90 - (time.monotonic() - start)
        if remaining < 0.001 or not work.wait(timeout=timedelta(seconds=remaining)):
            raise TimeoutError("training collective preflight timed out")

    # Exercise both sizes involved in the first A40 broadcast stall.
    for size in (40_960, 49_152):
        expected = torch.arange(size, device=device, dtype=torch.float32)
        values = expected + rank
        wait(dist.broadcast(values, src=0, async_op=True))
        if not torch.equal(values, expected):
            raise RuntimeError("training collective broadcast mismatch")
    values.fill_(rank + 1)
    wait(dist.all_reduce(values, async_op=True))
    if not torch.all(values == count * (count + 1) // 2):
        raise RuntimeError("training collective sum mismatch")
    if rank == 0:
        print(json.dumps({"event": "collective_preflight_complete", "ranks": count,
                          "seconds": round(time.monotonic() - start, 3)}), flush=True)


def _execute_rank(rank, count, rendezvous, run, commit, work, resume, stop, runtime):
    """The parent supervises the Pod. Only the first training process contacts GCS or W&B."""
    import torch
    import torch.distributed as dist
    from .multilabel_training import load_multilabel

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=(rendezvous / "init").as_uri(),
                            world_size=count, rank=rank)
    try:
        _probe_collectives(rank, count, torch.device("cuda", rank))
        # Keep CPU coordination local to this Pod and off the gradient communication path.
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        group = TrainingGroup(dist.new_group(backend="gloo"))
        store = GcsBundles.from_environment() if group.primary else None
        result = execute_self_hosted(run / "manifest.json", commit, work, load_multilabel, WandbTracker,
                                     store, resume=resume, stop_requested=stop.is_set,
                                     runtime_details=runtime, group=group)
        if group.primary:
            write_json(rendezvous / "result.json", result)
    finally:
        dist.destroy_process_group()


def _train_distributed(count, run, commit, work, resume, stop, runtime):
    import torch

    if torch.cuda.device_count() != count:
        raise ValueError("visible CUDA device count differs from the training recipe")
    # FileStore needs a fresh, initially absent file on the host's local filesystem.
    with tempfile.TemporaryDirectory(prefix="edugraph-ddp-") as directory:
        rendezvous = Path(directory).resolve()
        torch.multiprocessing.spawn(_train_rank, nprocs=count,
            args=(count, rendezvous, run, commit, work, resume, stop, runtime))
        return json.loads((rendezvous / "result.json").read_text(encoding="utf-8"))


def run_worker(root=Path("/workspace"), *, store_factory=GcsBundles.from_environment,
               client_factory=RunpodPodClient, execute=execute_self_hosted, timer_factory=threading.Timer):
    pod_id = os.environ["RUNPOD_POD_ID"]
    client = client_factory(os.environ["RUNPOD_API_KEY"])  # Runpod supplies a Pod-scoped key.
    stop = multiprocessing.get_context("spawn").Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    timer = timer_factory(float(os.environ["EDUGRAPH_MAX_HOURS"]) * 3600, lambda: client.stop(pod_id))
    timer.daemon = True
    timer.start()
    completed, action = False, "stop"
    try:
        if not os.environ.get("WANDB_API_KEY"):
            raise ValueError("WANDB_API_KEY secret is required")
        commit = os.environ["EDUGRAPH_EXPECTED_COMMIT"]
        if os.environ.get("EDUGRAPH_CODE_COMMIT") != commit:
            raise ValueError("container code commit differs from the prepared bundle")
        pod = client.get(pod_id)
        require_secure(pod)
        store = store_factory()
        archive = root / "prepared.tar"
        reference = {"uri": os.environ["EDUGRAPH_BUNDLE_URI"], "sha256": os.environ["EDUGRAPH_BUNDLE_SHA256"]}
        store.download(reference, archive)
        run = root / "prepared"
        unpack_verified(archive, reference["sha256"], run)
        archive.unlink()
        manifest, _ = verify_prepared(run / "manifest.json", commit)
        config = validate_runpod_recipe(manifest["recipe"])
        count = config["execution"]["gpu_count"]
        require_gpu_count(pod, count)
        if config["run_id"] != os.environ["EDUGRAPH_RUN_ID"] or file_sha256(Path("/app/uv.lock")) != manifest["uv_lock_sha256"]:
            raise ValueError("container lockfile or run identity differs from preparation")
        price = checked_hourly_rate(pod, config["execution"]["max_compute_hour_usd"])
        runtime = {"pod": public_status(pod), "compute_hour_usd": price}
        # Check write permissions before model download or expensive validation.
        store.complete(runtime, config["artifacts"]["root_uri"] + "/attempts/" + config["run_id"] + "/" + pod_id + "/started.json")
        resume = None
        if os.environ.get("EDUGRAPH_RESUME_URI"):
            archive = root / "resume.tar"
            reference = {"uri": os.environ["EDUGRAPH_RESUME_URI"], "sha256": os.environ["EDUGRAPH_RESUME_SHA256"]}
            runtime["resume_reference"] = reference
            store.download(reference, archive)
            resume = root / "resume"
            unpack_verified(archive, reference["sha256"], resume)
            archive.unlink()
        if count > 1:
            result = _train_distributed(count, run, commit, root / "training", resume, stop, runtime)
        else:
            if uses_multilabel(config):
                from .multilabel_training import load_multilabel as engine_factory
            else:
                from .self_hosted_training import load_qlora as engine_factory
            result = execute(run / "manifest.json", commit, root / "training", engine_factory, WandbTracker,
                             store, resume=resume, stop_requested=stop.is_set, runtime_details=runtime)
        completed = result["status"] == "completed"
        action = config["execution"]["completion_action"]
        print(json.dumps(result), flush=True)
        return result
    finally:
        timer.cancel()
        # Only discard the host's volume after verified external publication.
        if completed and action == "terminate":
            client.terminate(pod_id)
        else:
            client.stop(pod_id)


def _report_failure(error, **details):
    # Frame locations aid remote diagnosis without exposing exception values or locals.
    errors = []
    current = error
    while current is not None:
        errors.append({"error_type": type(current).__name__,
            "http_status": current.status_code if isinstance(current, RunpodError) else None,
            "frames": [{"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                       for frame in traceback.extract_tb(current.__traceback__)]})
        current = current.__cause__ or current.__context__
    print(json.dumps({"status": "failed", "errors": errors, **details}), flush=True)


def main():
    try:
        run_worker()
        return 0
    except Exception as error:
        _report_failure(error)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
