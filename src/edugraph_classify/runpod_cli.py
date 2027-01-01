"""Local preparation and explicit upload/paid-launch boundaries for Secure Pods."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import httpx

from .checkpoint_storage import GcsBundles, pack_files, unpack_verified
from .configuration import load_local_environment
from .dataset_release import pin_dataset
from .label_lenses import supervision_pins
from .learning_data import prepare_learning, validate_recipe, verify_prepared, write_json
from .providers.runpod import RunpodClient, public_status, require_secure, require_gpu_count, checked_hourly_rate
from .runpod_config import (RUNPOD_FIELDS, RUNTIME_PACKAGES, load_runpod_recipe, pod_request,
                            manifest_identity, validate_runpod_recipe)
from .self_hosted_run import verify_resume

DEFAULT_RECIPE = "experiments/edugraph-20261211-qwen38-27b-ccss-k12-epoch2-v1.json"


def add_runpod_parser(commands):
    parser = commands.add_parser("runpod", help="Secure QLoRA training with GCS and W&B")
    actions = parser.add_subparsers(dest="action", required=True)
    check = actions.add_parser("check-config", help="validate the local recipe; no provider calls")
    check.add_argument("--config", default=DEFAULT_RECIPE)
    pin = actions.add_parser("pin-dataset", help="verify a public release and write a new local recipe")
    pin.add_argument("--template", required=True)
    pin.add_argument("--output", required=True)
    report = actions.add_parser("report", help="render a local HTML report from saved training metrics")
    report.add_argument("--prepared-directory", required=True, type=Path)
    report.add_argument("--reports-directory", required=True, type=Path)
    report.add_argument("--lens-audit", type=Path, help="local rule evidence exported from the dataset project")
    report.add_argument("--output", required=True, type=Path, help="new HTML file outside the preparation")
    prepare = actions.add_parser("prepare", help="public downloads and local conversion only")
    prepare.add_argument("--config", required=True, help="committed recipe with a new run ID")
    prepare.add_argument("--runs-root", default="runs")
    for action in ("stage", "render", "launch"):
        sub = actions.add_parser(action)
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--env-file", default=".env")
        if action != "stage":
            sub.add_argument("--image", required=True, help="public GHCR image@sha256:digest")
            sub.add_argument("--resume-reference", help="local checkpoint reference JSON from an earlier run")
            sub.add_argument("--attempt", help="fresh short attempt name when recovering the same run")
        if action != "render":
            sub.add_argument("--confirm-run-id", required=True)
    for action in ("status", "stop"):
        sub = actions.add_parser(action)
        sub.add_argument("--launch-record", required=True)
        sub.add_argument("--env-file", default=".env")
        if action == "stop":
            sub.add_argument("--confirm-run-id", required=True)


def pin_runpod_dataset(template: Path, output: Path):
    if output.exists():
        raise ValueError("choose a new recipe output path")
    config = json.loads(template.read_bytes())
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        dataset, summary = pin_dataset(config, lambda url: client.get(url).raise_for_status().content)
    config["dataset"] = dataset
    validate_runpod_recipe(validate_recipe(config, extra_fields=RUNPOD_FIELDS))
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(config, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return {"status": "pinned", "recipe": str(output), "run_id": config["run_id"], "dataset": dataset, **summary}


def prepare_runpod(config, run, commit):
    from huggingface_hub import snapshot_download

    if "lens_catalog" in config["dataset"]:
        supervision_pins(config["dataset"])
    model = config["model"]
    processor = Path("temp") / f"processor-{model['hf_revision']}"
    snapshot_download(model["hf_repository"], revision=model["hf_revision"], token=False,
        local_dir=processor, allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
            "vocab.json", "merges.txt", "*processor_config.json", "chat_template*"])
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        def fetch(url):
            response = client.get(url)
            response.raise_for_status()
            return response.content
        return prepare_learning(config, Path.cwd(), run, processor, commit, fetch,
            {"surface": "self_hosted_transformers", "gpu_fit_verified": False}, runtime_packages=RUNTIME_PACKAGES)


def _update_launch_journal(path, record):
    # A Windows reader can briefly block replacement of the newly created file.
    # Retry only local journal writes, never the paid create request.
    for delay in (0.05, 0.15, 0.30):
        try:
            write_json(path, record)
            return
        except PermissionError:
            time.sleep(delay)
    write_json(path, record)


def launch_pod(manifest, request, run, client, *, attempt=None):
    if any(pod.get("name") == request["name"] or
           ((pod.get("name") == manifest["run_id"] or pod.get("name", "").startswith(manifest["run_id"] + "--"))
            and pod.get("desiredStatus") != "EXITED") for pod in client.list()):
        raise ValueError("a Pod with this run ID already exists; inspect it before creating another")
    execution = manifest["recipe"]["execution"]
    require_gpu_count(request, execution["gpu_count"])
    record = {"run_id": manifest["run_id"], "status": "create_pending", "request": request}
    path = run / ("pod-launch" + ("-" + attempt if attempt else "") + ".json")
    # An ambiguous HTTP failure must never cause an automatic duplicate paid Pod.
    with path.open("x", encoding="utf-8") as output:
        json.dump(record, output)
    pod = client.create(request)
    record.update(status="created", pod=public_status(pod))
    guard = "journal"
    try:
        _update_launch_journal(path, record)
        guard = "allocation"
        pod = client.get(pod["id"])
        record["pod"] = public_status(pod)
        require_secure(pod)
        require_gpu_count(pod, execution["gpu_count"])
        guard = "price"
        checked_hourly_rate(pod, execution["max_compute_hour_usd"])
        guard = "journal"
        _update_launch_journal(path, record)
    except (ValueError, RuntimeError, OSError):
        client.stop(record["pod"]["id"])
        record["status"] = "stopped_" + guard + "_guard"
        if guard != "journal":
            _update_launch_journal(path, record)
        raise
    return record


def check_resume_reference(manifest, reference, run, store):
    """Read-only restore verification before creating a paid replacement Pod."""
    with tempfile.TemporaryDirectory(prefix="resume-check-", dir=run) as scratch:
        root = Path(scratch)
        store.download(reference, root / "snapshot.tar")
        unpack_verified(root / "snapshot.tar", reference["sha256"], root / "checkpoint")
        state = verify_resume(manifest, root / "checkpoint")
        if (state["run_id"] == manifest["run_id"] and state["phase"] == "final" and
                store.read_json(manifest["recipe"]["artifacts"]["root_uri"] + "/runs/" + manifest["run_id"] + "/completed.json")):
            raise ValueError("this run already has a completed model; no replacement Pod is needed")
        return state


def run_runpod_command(args, code_commit):
    if args.action == "report":
        from .run_report_io import regenerate_run_report
        return 0, regenerate_run_report(args.prepared_directory, args.reports_directory, args.output, args.lens_audit)
    if args.action == "pin-dataset":
        return 0, pin_runpod_dataset(Path(args.template), Path(args.output))
    if args.action in ("check-config", "prepare"):
        config = load_runpod_recipe(Path(args.config))
        if args.action == "check-config":
            return 0, {"status": "valid", "run_id": config["run_id"], "execution": config["execution"],
                       "lens_supervision_pinned": "lens_supervision" in config["dataset"],
                       "tracking": config["tracking"], "gpu_fit_verified": False}
        if not code_commit:
            raise ValueError("preparation requires a clean code commit")
        run = Path(args.runs_root) / config["run_id"]
        manifest = prepare_runpod(config, run, code_commit)
        return 0, {"status": "prepared", "manifest": str(run / "manifest.json"),
                   "estimated_run_cost_usd": manifest["estimated_run_cost_usd"]}
    load_local_environment(args.env_file)
    if args.action in ("status", "stop"):
        record = json.loads(Path(args.launch_record).read_text(encoding="utf-8"))
        client = RunpodClient(os.environ["RUNPOD_API_KEY"])
        pod_id = record["pod"]["id"]
        if args.action == "stop":
            if args.confirm_run_id != record["run_id"]:
                raise ValueError("confirmation differs from the recorded run ID")
            client.stop(pod_id)
        return 0, public_status(client.get(pod_id))
    if not code_commit:
        raise ValueError("staging and launch rendering require a clean code commit")
    path = Path(args.manifest)
    manifest, _ = verify_prepared(path, code_commit)
    run = path.parent
    if args.action != "render" and args.confirm_run_id != manifest["run_id"]:
        raise ValueError("confirmation differs from the prepared run ID")
    if args.action == "stage":
        archive = run / "prepared.tar"
        pack_files(run, ["manifest.json", *manifest["files_sha256"]], archive)
        reference = GcsBundles.from_environment().publish(archive,
            manifest["recipe"]["artifacts"]["root_uri"] + "/inputs/" + manifest["run_id"], manifest["run_id"])
        reference["manifest_identity"] = manifest_identity(manifest)
        write_json(run / "staged.json", reference)
        archive.unlink()
        return 0, reference
    staged = json.loads((run / "staged.json").read_text(encoding="utf-8"))
    resume = json.loads(Path(args.resume_reference).read_text(encoding="utf-8")) if args.resume_reference else None
    request = pod_request(manifest, args.image, staged, resume=resume, attempt=args.attempt)
    if args.action == "render":
        write_json(run / "pod-request.json", request)
        return 0, {"request_path": str(run / "pod-request.json"), "request": request}
    store = GcsBundles.from_environment()
    if store.read_json(manifest["recipe"]["artifacts"]["root_uri"] + "/runs/" + manifest["run_id"] + "/completed.json"):
        raise ValueError("this run already has a completed model; use a new run ID for continuation")
    if resume:
        check_resume_reference(manifest, resume, run, store)
    return 0, launch_pod(manifest, request, run, RunpodClient(os.environ["RUNPOD_API_KEY"]), attempt=args.attempt)
