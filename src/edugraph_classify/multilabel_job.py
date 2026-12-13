"""Prepare a prediction-only bundle for an existing, digest-pinned llama.cpp image."""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

from .dataset import file_sha256
from .gguf_export import MULTILABEL_LLAMA_COMMIT, tree_sha256
from .inference_benchmark_config import COMMIT, RUN_ID, SECRET_NAME, SHA256
from .learning_data import safe_relative, verify_prepared, write_json
from .multilabel_inference import verify_multilabel_export
from .runpod_config import secret_reference


def prepare_job(recipe: dict, prepared: Path, candidate: Path, receipt: dict, release: dict,
                destination: Path, *, checkout: Path, code_commit: str, wheel: Path) -> dict:
    """The caller checks the clean code revision and stages the large GGUFs separately."""
    manifest_path = prepared / "manifest.json"
    if (not COMMIT.fullmatch(code_commit) or not RUN_ID.fullmatch(recipe["run_id"])
            or file_sha256(manifest_path) != recipe["source_manifest_sha256"]
            or file_sha256(candidate / "export.json") != receipt["local_export_sha256"]
            or file_sha256(wheel) != recipe["ontology_wheel_sha256"]
            or file_sha256(checkout / "uv.lock") != recipe["uv_lock_sha256"]):
        raise ValueError("unverified preparation, release, ontology or code inputs")
    manifest, examples = verify_prepared(manifest_path, release["code_commit"])
    config = manifest["recipe"]
    source = candidate / "source"
    exported, policy, _ = verify_multilabel_export(source)
    controls = tree_sha256(source)
    export = json.loads((candidate / "export.json").read_bytes())
    if (manifest["run_id"] != recipe["source_run_id"] or exported["run_id"] != manifest["run_id"]
            or config["dataset"]["revision"] != recipe["dataset_revision"]
            or config["ontology_version"] != recipe["ontology_version"]
            or manifest["multilabel_policy"] != policy.to_mapping()
            or policy.sha256 != recipe["output_policy_sha256"]
            or receipt["native_revision"] != recipe["native_release"]
            or release["revision"] != recipe["native_release"]
            or export["native_release"] != recipe["native_release"]
            or export["source_files_sha256"] != controls
            or any(release["files"][name]["sha256"] != value for name, value in controls.items())):
        raise ValueError("native release, training and GGUF inputs differ")
    rows = [{key: row[key] for key in ("id", "image_path", "image_sha256", "prompt_tokens")}
            for row in examples if row["split"] == "validation"]
    if (config["selection"] != {"train": "all", "validation": "all", "train_diagnostic": 0, "final_validation": 0}
            or not rows or len(rows) != recipe["validation_count"]
            or any(manifest["files_sha256"].get(row["image_path"]) != row["image_sha256"] for row in rows)):
        raise ValueError("this job requires both official splits intact and every validation digest")
    destination.mkdir(parents=True, exist_ok=False)
    for row in rows:
        name = safe_relative(row["image_path"])
        if not name.startswith("images/"):
            raise ValueError("expected a prepared image under images/")
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prepared / name, destination / name)
    write_json(destination / "rows.json", rows)
    # Only the verified controls and head accompany the validation split. Omit
    # local paths, the merged checkpoint and all training/evaluation outputs.
    shutil.copytree(source, destination / "candidate/source")
    weights = {}
    for key in ("language_bf16", "language_quantized", "mmproj_bf16"):
        name = Path(export["gguf"][key]["path"].replace("\\", "/")).name
        expected = receipt["files"][name]
        sha = export["gguf"][key]["sha256"]
        if not SHA256.fullmatch(sha) or expected["sha256"] != sha:
            raise ValueError("candidate weight hash differs from the smoke receipt")
        weights[name] = {"uri": f'{recipe["root_uri"]}/inference/gguf/sha256/{sha}/{name}',
                         "sha256": sha, "bytes": expected["size"]}
        export["gguf"][key]["path"] = name
    export.pop("merged_hf", None)
    write_json(destination / "candidate/export.json", export)
    shutil.copyfile(checkout / "uv.lock", destination / "uv.lock")
    package = checkout / "src/edugraph_classify"
    for path in package.rglob("*.py"):
        target = destination / "src/edugraph_classify" / path.relative_to(package)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            safe_relative(name)
        archive.extractall(destination / "vendor")
    job = {**recipe, "code_commit": code_commit, "weights": weights,
           "rows_sha256": file_sha256(destination / "rows.json"),
           "source_sha256": tree_sha256(destination / "src")}
    write_json(destination / "job.json", job)
    return job


# The installed image supplies Python, the CUDA server and the original GCS
# downloader. Replace the interpreter after authentication so no old ontology
# or classifier imports survive. Credentials always come from Runpod secrets.
BOOTSTRAP = """\
import os, sys
from pathlib import Path
from edugraph_classify.checkpoint_storage import GcsBundles, unpack_verified
from edugraph_classify.providers.runpod import RunpodPodClient
try:
    bundle = Path('/workspace/replay')
    archive = Path('/workspace/input.tar')
    ref = dict(uri=os.environ['EDUGRAPH_BUNDLE_URI'], sha256=os.environ['EDUGRAPH_BUNDLE_SHA256'])
    GcsBundles.from_environment().download(ref, archive)
    unpack_verified(archive, ref['sha256'], bundle)
    archive.unlink()
    os.environ['PYTHONPATH'] = str(bundle/'src') + ':' + str(bundle/'vendor')
    os.chdir(bundle)
    os.execv(sys.executable, [sys.executable, '-m', 'edugraph_classify.multilabel_benchmark'])
except Exception as error:
    print('Bundle startup failed', type(error).__name__, flush=True)
    RunpodPodClient(os.environ['RUNPOD_API_KEY']).stop(os.environ['RUNPOD_POD_ID'])
    sys.exit(1)
"""


def render_request(job: dict, staged: dict, *, deadline: int) -> dict:
    """Render a single non-interruptible Secure GPU and no public endpoints."""
    image, spec = job["image"], job["execution"]
    run_id, digest = job["run_id"], staged["sha256"]
    if (not RUN_ID.fullmatch(run_id) or not SHA256.fullmatch(digest) or staged["run_id"] != run_id
            or staged["uri"] != f'{job["root_uri"]}/inputs/{run_id}/{digest}.tar'
            or not re.fullmatch(r"[a-z0-9./_-]+@sha256:[0-9a-f]{64}", image["uri"])
            or image["llama_cpp_commit"] != MULTILABEL_LLAMA_COMMIT
            or not SECRET_NAME.fullmatch(job["credentials_secret"]) or spec["gpu_count"] != 1
            or type(deadline) is not int or deadline <= 0):
        raise ValueError("invalid pinned benchmark launch")
    return {"name": run_id, "imageName": image["uri"], "cloudType": "SECURE", "computeType": "GPU",
            "gpuCount": 1, "gpuTypeIds": [spec["gpu_type"]], "gpuTypePriority": "availability",
            "minRAMPerGPU": spec["minimum_ram_gib"], "minVCPUPerGPU": spec["minimum_vcpus"],
            "containerDiskInGb": spec["container_disk_gb"], "volumeInGb": spec["volume_gb"],
            "volumeMountPath": "/workspace", "interruptible": False, "ports": [], "supportPublicIp": False,
            "dockerEntrypoint": ["/app/.venv/bin/python", "-c", BOOTSTRAP], "dockerStartCmd": [],
            "env": {"EDUGRAPH_GCS_CREDENTIALS_JSON": secret_reference(job["credentials_secret"]),
                    "EDUGRAPH_BUNDLE_URI": staged["uri"], "EDUGRAPH_BUNDLE_SHA256": digest,
                    "EDUGRAPH_RUN_ID": run_id, "EDUGRAPH_EXPECTED_COMMIT": job["code_commit"],
                    "EDUGRAPH_DEADLINE": str(deadline), "TOKENIZERS_PARALLELISM": "false",
                    "HF_HUB_OFFLINE": "1", "TORCH_DISABLE_NATIVE_JIT": "1", "OMP_NUM_THREADS": "4"}}
