"""Check release provenance and whole-split coverage before any training preparation."""
import json

import httpx
import pytest

from edugraph_classify import cli, runpod_cli, runpod_config
from edugraph_classify.dataset_release import pin_dataset
from test_label_lenses import companion, schema_two_catalog
from test_learning import FOUR_A40, recipe


@pytest.fixture
def release():
    template = json.loads(FOUR_A40.read_bytes())
    dataset = recipe()["dataset"]
    repository = template["dataset"]["repository"]
    dataset["repository"] = repository
    tag, revision = dataset["release"], dataset["revision"]
    raw = schema_two_catalog(dataset)
    catalog = json.loads(raw)
    supervision = companion(dataset, raw, [
        {"split": "train", "file_name": "a.png", "active_lens_ids": ["divisorType"]},
        {"split": "validation", "file_name": "a.png", "active_lens_ids": []},
    ])
    pins = dataset["lens_supervision"]
    manifest = {
        "release": tag, "ontologyVersion": catalog["ontology"]["version"], "sourceSha": catalog["source"]["sha"],
        "lensSupervision": {"filename": "lens-supervision.json", "schemaVersion": 1,
                            "sha256": pins["sha256"], "evidenceSha256": pins["evidence_sha256"],
                            "policyHash": pins["supervision_policy_hash"],
                            "catalog": {"filename": "label-lenses.json", "sha256": dataset["lens_catalog"]["sha256"]}},
    }
    files = {"refs": {"tags": [{"name": tag, "targetCommit": revision}]}, "release-manifest.json": manifest,
             "label-lenses.json": raw, "lens-supervision.json": supervision,
             "train/metadata.jsonl": {"file_name": "a.png", "labels": ["Addition"], "solution": False},
             "validation/metadata.jsonl": {"file_name": "a.png", "labels": ["Addition"], "solution": True}}

    def fetch(url):
        prefix = f"https://huggingface.co/datasets/{repository}/resolve/{revision}/"
        assert url.startswith(prefix) or url == f"https://huggingface.co/api/datasets/{repository}/refs"
        value = files[url.removeprefix(prefix) if url.startswith(prefix) else "refs"]
        return value if isinstance(value, bytes) else json.dumps(value).encode()

    return template, files, dataset, fetch


def test_pin_published_tag_writes_verified_recipe_once(release, tmp_path, monkeypatch, capsys):
    template, _, expected, fetch = release
    path = tmp_path / "recipe.json"
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=fetch(str(req.url)))))
    monkeypatch.setattr(runpod_cli.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(cli, "_code_commit", lambda *_: pytest.fail("no prepared commit yet"))
    args = ["runpod", "pin-dataset", "--template", str(FOUR_A40), "--output", str(path)]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["images"] == {"train": 1, "validation": 1} and result["supervision_rows"] == 2
    assert result["eligible_labels"] == 1355 and result["dataset"] == expected
    assert runpod_config.load_runpod_recipe(path) == {**template, "dataset": expected}
    assert cli.main(args) == 2
    assert "new recipe output" in capsys.readouterr().err


@pytest.mark.parametrize("mutate,match", [
    (lambda t, f: t["dataset"].update(release="main"), "tag matching"),
    (lambda t, f: f["refs"].update(tags=[]), "published revision"),
    (lambda t, f: f["release-manifest.json"].pop("lensSupervision"), "provenance"),
    (lambda t, f: f["release-manifest.json"].update(sourceSha="a" * 40), "catalog source"),
    (lambda t, f: f["release-manifest.json"]["lensSupervision"].update(policyHash="a" * 64), "provenance"),
    (lambda t, f: f.update({"validation/metadata.jsonl": b""}), "nonempty"),
    (lambda t, f: f["validation/metadata.jsonl"].update(file_name="b.png"), "sorted supervision"),
    (lambda t, f: f["validation/metadata.jsonl"].update(labels=["IntegerDivisor"]), "suppresses supplied gold"),
    (lambda t, f: f.update({"lens-supervision.json": b"changed"}), "SHA256"),
])
def test_rejects_unreleased_or_inconsistent_dataset(release, mutate, match):
    template, files, _, fetch = release
    mutate(template, files)
    with pytest.raises(ValueError, match=match):
        pin_dataset(template, fetch)
