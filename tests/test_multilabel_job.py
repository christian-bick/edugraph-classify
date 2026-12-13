"""Verify prediction-only staging and Pod startup without contacting a provider."""

import json
import shutil
import sys
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from edugraph_classify import checkpoint_storage, multilabel_job as job
from edugraph_classify.dataset import file_sha256
from edugraph_classify.gguf_export import MULTILABEL_LLAMA_COMMIT, tree_sha256
from edugraph_classify.learning_data import write_json
from edugraph_classify.multilabel_benchmark import read_job
from edugraph_classify.providers.runpod import _v2_request
from test_full_split_preparation import COMMIT, prepare_split  # noqa: F401
from test_multilabel_inference import exported  # noqa: F401


@pytest.fixture
def launch():
    image = {"uri": "ghcr.io/example/benchmark@sha256:" + "a" * 64, "commit": "b" * 40,
             "llama_cpp_commit": MULTILABEL_LLAMA_COMMIT}
    execution = {"gpu_count": 1, "gpu_type": "NVIDIA H100 PCIe", "minimum_ram_gib": 48,
                 "minimum_vcpus": 8, "container_disk_gb": 40, "volume_gb": 100}
    recipe = {"run_id": "full-validation", "root_uri": "gs://test-bucket/bench", "credentials_secret": "gcs-test",
              "code_commit": "d" * 40, "execution": execution, "image": image}
    digest = "f" * 64
    staged = {"run_id": recipe["run_id"], "sha256": digest,
              "uri": f'{recipe["root_uri"]}/inputs/{recipe["run_id"]}/{digest}.tar'}
    return recipe, staged


@pytest.fixture
def inputs(prepare_split, exported, launch, tmp_path):
    recipe, _ = launch
    path = prepare_split()
    prepared = path.parent
    manifest = json.loads(path.read_bytes())
    # Match the unsampled K–12 recipe, including omission of the old sampler seed.
    manifest["recipe"]["selection"].pop("seed", None)
    write_json(prepared / "recipe.json", manifest["recipe"])
    manifest["files_sha256"]["recipe.json"] = file_sha256(prepared / "recipe.json")
    write_json(path, manifest)

    candidate = tmp_path / "candidate"
    source = shutil.copytree(exported.directory, candidate / "source")
    for filename in ("manifest.json", "result.json"):
        record = json.loads((source / filename).read_bytes())
        write_json(source / filename, {**record, "run_id": manifest["run_id"]})
    controls = tree_sha256(source)
    revision = "e" * 40
    release = {"revision": revision, "code_commit": COMMIT,
               "files": {name: {"sha256": digest} for name, digest in controls.items()}}
    gguf = {"llama_cpp_commit": MULTILABEL_LLAMA_COMMIT, "quantization": "Q4_K_M"}
    receipt = {"native_revision": revision, "files": {}}
    for key, name in (("language_bf16", "model-BF16.gguf"), ("language_quantized", "model-Q4_K_M.gguf"),
                      ("mmproj_bf16", "mmproj-BF16.gguf")):
        (candidate / name).write_bytes(key.encode())
        sha = file_sha256(candidate / name)
        gguf[key] = {"path": "D:\\models\\" + name, "sha256": sha}
        receipt["files"][name] = {"sha256": sha, "size": len(key)}
    write_json(candidate / "export.json", {"gguf": gguf, "merged_hf": {"path": "/local/merged"},
               "native_release": revision, "source_files_sha256": controls,
               "output_policy_sha256": exported.policy.sha256})
    receipt["local_export_sha256"] = file_sha256(candidate / "export.json")

    checkout = tmp_path / "checkout"
    package = checkout / "src/edugraph_classify"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("# classifier")
    (package / "scratch.txt").write_text("exclude")
    (checkout / "uv.lock").write_text("locked")
    wheel = tmp_path / "ontology.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("edugraph/__init__.py", "# ontology")
    recipe.update(source_run_id=manifest["run_id"], source_manifest_sha256=file_sha256(path),
                  dataset_revision=manifest["recipe"]["dataset"]["revision"], native_release=revision,
                  output_policy_sha256=exported.policy.sha256, ontology_version=manifest["recipe"]["ontology_version"],
                  ontology_wheel_sha256=file_sha256(wheel), uv_lock_sha256=file_sha256(checkout / "uv.lock"),
                  validation_count=manifest["cohort_counts"]["validation"])
    recipe["image"]["lock_sha256"] = recipe["uv_lock_sha256"]
    return dict(recipe=recipe, prepared=prepared, candidate=candidate, receipt=receipt, release=release,
                destination=tmp_path / "bundle", checkout=checkout, code_commit=recipe.pop("code_commit"), wheel=wheel)


def test_prepare_prediction_only_bundle_matches_worker_contract(inputs, launch):
    result = job.prepare_job(**inputs)
    bundle = inputs["destination"]
    request = job.render_request(result, launch[1], deadline=100)
    env = {**request["env"], "EDUGRAPH_CODE_COMMIT": result["image"]["commit"],
           "EDUGRAPH_LLAMA_CPP_COMMIT": MULTILABEL_LLAMA_COMMIT}
    restored, rows = read_job(bundle, inputs["checkout"] / "uv.lock", env)
    assert restored == result
    assert [row["id"] for row in rows] == [f"validation/{i}.png" for i in range(3)]
    assert all(set(row) == {"id", "image_path", "image_sha256", "prompt_tokens"} for row in rows)
    assert tree_sha256(bundle / "images") == {
        row["image_path"].removeprefix("images/"): row["image_sha256"] for row in rows}
    assert not (bundle / "examples.json").exists()
    assert tree_sha256(bundle / "candidate/source") == tree_sha256(inputs["candidate"] / "source")
    assert result["source_sha256"] == tree_sha256(bundle / "src")
    assert list(result["source_sha256"]) == ["edugraph_classify/__init__.py"]
    assert (bundle / "vendor/edugraph/__init__.py").read_text() == "# ontology"
    export = json.loads((bundle / "candidate/export.json").read_bytes())
    assert "merged_hf" not in export
    assert {v["path"] for v in export["gguf"].values() if isinstance(v, dict)} == set(result["weights"])
    assert not list(bundle.rglob("*.gguf"))
    for name, ref in result["weights"].items():
        assert ref["bytes"] == inputs["receipt"]["files"][name]["size"]
        assert ref["uri"] == f'gs://test-bucket/bench/inference/gguf/sha256/{ref["sha256"]}/{name}'
    with pytest.raises(FileExistsError):
        job.prepare_job(**inputs)


@pytest.mark.parametrize("field", ["run_id", "uv_lock_sha256", "ontology_wheel_sha256", "source_manifest_sha256",
                                   "native_release", "source_run_id", "dataset_revision", "ontology_version",
                                   "output_policy_sha256", "validation_count"])
def test_prepare_rejects_mismatched_pins_before_copying(inputs, field):
    inputs["recipe"][field] = "../other"
    with pytest.raises(ValueError):
        job.prepare_job(**inputs)
    assert not inputs["destination"].exists()


def test_prepare_checks_both_receipts(inputs):
    inputs["release"]["files"]["adapter/classifier_head.safetensors"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native release"):
        job.prepare_job(**inputs)
    inputs["release"]["files"]["adapter/classifier_head.safetensors"]["sha256"] = file_sha256(
        inputs["candidate"] / "source/adapter/classifier_head.safetensors")
    inputs["receipt"]["files"]["model-Q4_K_M.gguf"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="weight hash"):
        job.prepare_job(**inputs)


def test_prepare_excludes_wrong_image_directory(inputs):
    run = inputs["prepared"]
    examples = json.loads((run / "examples.json").read_bytes())
    manifest = json.loads((run / "manifest.json").read_bytes())
    examples[-1].update(image_path="recipe.json", image_sha256=manifest["files_sha256"]["recipe.json"])
    write_json(run / "examples.json", examples)
    manifest["files_sha256"]["examples.json"] = file_sha256(run / "examples.json")
    write_json(run / "manifest.json", manifest)
    inputs["recipe"]["source_manifest_sha256"] = file_sha256(run / "manifest.json")
    with pytest.raises(ValueError, match="under images"):
        job.prepare_job(**inputs)


def test_prepare_checks_wheel_members_before_extraction(inputs):
    with zipfile.ZipFile(inputs["wheel"], "a") as archive:
        archive.writestr("../escape.py", "unsafe")
    inputs["recipe"]["ontology_wheel_sha256"] = file_sha256(inputs["wheel"])
    with pytest.raises(ValueError, match="safe relative"):
        job.prepare_job(**inputs)
    assert not (inputs["destination"] / "vendor").exists()


def test_render_is_private_single_secure_and_uses_secret_references(launch):
    request = job.render_request(*launch, deadline=123)
    translated = _v2_request(request)
    assert translated["cloud"] == "SECURE"
    assert translated["ports"] == []
    assert translated["gpu"] == {"id": "NVIDIA H100 PCIe", "count": 1, "minRamPerGpu": 48, "minVcpuCountPerGpu": 8}
    assert translated["env"]["EDUGRAPH_GCS_CREDENTIALS_JSON"] == "{{ RUNPOD_SECRET_gcs-test }}"
    assert translated["env"]["EDUGRAPH_DEADLINE"] == "123"
    assert translated["env"]["HF_HUB_OFFLINE"] == "1"
    assert translated["entrypoint"] == ["/app/.venv/bin/python", "-c", job.BOOTSTRAP]


@pytest.mark.parametrize("part,field,value", [
    ("recipe", "run_id", "Bad/Run"), ("recipe", "credentials_secret", "bad name"),
    ("execution", "gpu_count", 2), ("image", "uri", "image:latest"), ("image", "llama_cpp_commit", "f" * 40),
    ("staged", "run_id", "other"), ("staged", "uri", "gs://other/object"), ("staged", "sha256", "bad"),
])
def test_request_rejects_unpinned_inputs(launch, part, field, value):
    recipe, staged = launch
    {"recipe": recipe, "staged": staged, "execution": recipe["execution"], "image": recipe["image"]}[part][field] = value
    with pytest.raises(ValueError, match="invalid pinned"):
        job.render_request(*launch, deadline=123)


@pytest.mark.parametrize("deadline", [0, -1, True, 1.5])
def test_request_requires_positive_integer_deadline(launch, deadline):
    with pytest.raises(ValueError, match="invalid pinned"):
        job.render_request(*launch, deadline=deadline)


@pytest.mark.parametrize("corrupt", [False, True])
def test_isolated_bootstrap_verifies_bundle_before_exec_and_stops_on_failure(tmp_path, launch, capsys, corrupt):
    # The bootstrap only sees fake process, storage and Pod boundaries. Exercise
    # real checksum verification and extraction in a temporary directory.
    env = job.render_request(*launch, deadline=123)["env"]
    env.update(RUNPOD_API_KEY="fixture", RUNPOD_POD_ID="pod")
    archive = tmp_path / "input.tar"
    (tmp_path / "job.json").write_text("{}")
    digest = checkpoint_storage.pack_files(tmp_path, ["job.json"], archive)
    if not corrupt:
        env["EDUGRAPH_BUNDLE_SHA256"] = digest
    process = SimpleNamespace(environ=env, chdir=Mock(), execv=Mock())
    storage, client = Mock(), Mock()
    modules = {
        "os": process, "sys": sys,
        "pathlib": SimpleNamespace(Path=lambda p: tmp_path / p.removeprefix("/workspace/")),
        "edugraph_classify.checkpoint_storage": SimpleNamespace(
            GcsBundles=storage, unpack_verified=checkpoint_storage.unpack_verified),
        "edugraph_classify.providers.runpod": SimpleNamespace(RunpodPodClient=client),
    }
    script = compile(job.BOOTSTRAP, "<pod-bootstrap>", "exec")
    namespace = {"__builtins__": {"__import__": lambda name, *args: modules[name],
                                 "dict": dict, "Exception": Exception, "print": print, "str": str, "type": type}}
    bundle = tmp_path / "replay"
    if corrupt:
        with pytest.raises(SystemExit) as exc:
            exec(script, namespace)
        assert exc.value.code == 1
        assert capsys.readouterr().out == "Bundle startup failed ValueError\n"
        client.return_value.stop.assert_called_once_with("pod")
        process.execv.assert_not_called()
        assert not bundle.exists()
    else:
        exec(script, namespace)
        assert (bundle / "job.json").read_text() == "{}" and not archive.exists()
        assert env["PYTHONPATH"] == str(bundle / "src") + ":" + str(bundle / "vendor")
        process.chdir.assert_called_once_with(bundle)
        process.execv.assert_called_once_with(sys.executable,
                                              [sys.executable, "-m", "edugraph_classify.multilabel_benchmark"])
        client.assert_not_called()
    storage.from_environment.return_value.download.assert_called_once_with(
        {"uri": env["EDUGRAPH_BUNDLE_URI"], "sha256": env["EDUGRAPH_BUNDLE_SHA256"]}, archive)
