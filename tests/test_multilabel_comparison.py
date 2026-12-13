"""Paired replay must compare the same images and score only the released gold."""

import json
from types import SimpleNamespace

import pytest

from edugraph_classify.dataset import file_sha256
from edugraph_classify.learning_data import write_json
from edugraph_classify.multilabel import OutputPolicy
from edugraph_classify.multilabel_comparison import compare_multilabel
from test_full_split_preparation import prepare_split  # noqa: F401


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def case(prepare_split, tmp_path):
    path = prepare_split()
    policy = OutputPolicy.from_mapping(json.loads(path.read_bytes())["multilabel_policy"])
    rows = [r for r in json.loads((path.parent / "examples.json").read_bytes()) if r["split"] == "validation"]

    def predictions(sets, native=False):
        result = []
        for example, labels in zip(rows, sets, strict=True):
            scores = [.5 if name in labels else .1 for name in policy.labels]
            row = {"id": example["id"], "usage": {"prompt_tokens": example["prompt_tokens"], "completion_tokens": 0},
                   "latency_seconds": 1.5, "probabilities": scores, "output_policy_sha256": policy.sha256,
                   "label_order": list(policy.labels), "text": policy.decode(scores).to_json()}
            if not native:
                row["image_sha256"] = example["image_sha256"]
            result.append(row)
        return result

    correct = {"Addition", "OneDigit"}
    native = predictions([correct, {"Addition"}, correct], native=True)
    bf16 = predictions([correct | {"TwoDigits"}, correct, correct | {"Negative"}])
    q4 = predictions([correct, {"OneDigit"}, {"Addition"}])
    paths = (path.parent, tmp_path / "native.json", tmp_path / "bf16.jsonl", tmp_path / "q4.jsonl")
    write_json(paths[1], native)
    jsonl(paths[2], reversed(bf16))
    jsonl(paths[3], q4)
    return SimpleNamespace(paths=paths, native=native, bf16=bf16, q4=q4)


def test_paired_replay_aligns_ids_and_distinguishes_inactive_labels(case):
    report = compare_multilabel(*case.paths)
    assert report["provenance"]["predictions_sha256"]["native"] == file_sha256(case.paths[1])
    assert report["provenance"]["cohort_counts"]["validation"] == 3
    assert {name: route["exact_count"] for name, route in report["routes"].items()} == {
        "native": 2, "BF16": 2, "Q4_K_M": 1}
    route = report["routes"]["BF16"]
    assert route["invalid_count"] == 0
    assert route["unmasked"]["explicit"]["exact_set_match"] == 1 / 3
    assert route["explicit"]["exact_set_match"] == 2 / 3
    assert route["per_label"]["OneDigit"]["train_positive"] == 5
    assert route["per_lens"]["digits"]["fp"] == 1
    assert route["inactive_predictions"]["labels"] == 1
    assert route["assessments"][2]["ignored_labels"]["scopes"] == ["Negative"]
    assert route["latency_seconds"] == {"median": 1.5, "p95": 1.5}
    assert route["per_view"]["solution"]["n"] == 1
    pair = report["pairs"]["native_to_BF16"]
    assert pair["counts"] == {"both_correct": 1, "both_wrong": 0, "regressed": 1, "recovered": 1}
    assert pair["regressed_ids"] == ["validation/0.png"]
    assert pair["recovered_ids"] == ["validation/1.png"]
    assert pair["probability_shift"]["assessed"]["added_predictions"] == 2
    assert pair["probability_shift"]["unassessed"] == {
        "decisions": 6, "mean_absolute_change": .4 / 6, "max_absolute_change": .4,
        "changed_images": 1, "added_predictions": 1, "dropped_predictions": 0}
    assert report["pairs"]["native_to_Q4_K_M"]["regressed_ids"] == ["validation/2.png"]
    quantization = report["pairs"]["BF16_to_Q4_K_M"]
    assert quantization["regressed_ids"] == ["validation/1.png", "validation/2.png"]
    assert quantization["recovered_ids"] == ["validation/0.png"]
    assert quantization["probability_shift"]["unassessed"]["dropped_predictions"] == 1
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("change", [
    {"id": "train/0.png"}, {"id": []}, {"id": "validation/1.png"}, {"image_sha256": "0"*64},
    {"output_policy_sha256": "f"*64}, {"label_order": []}, {"text": "{}"}, {"probabilities": None},
    {"probabilities": [0.2]}, {"probabilities": [float("nan")] * 7},
    {"latency_seconds": float("inf")}, {"latency_seconds": -1},
    {"usage": {"prompt_tokens": 999, "completion_tokens": 0}}, {"usage": None},
])
def test_rejects_misaligned_or_inconsistent_records(case, change):
    case.q4[0].update(change)
    jsonl(case.paths[3], case.q4)
    with pytest.raises(ValueError):
        compare_multilabel(*case.paths)


def test_requires_every_candidate_hash_and_complete_coverage(case):
    case.bf16[0].pop("image_sha256")
    jsonl(case.paths[2], case.bf16)
    with pytest.raises(ValueError, match="image hash"):
        compare_multilabel(*case.paths)
    jsonl(case.paths[2], case.bf16[1:])
    with pytest.raises(ValueError, match="cover every"):
        compare_multilabel(*case.paths)


@pytest.mark.parametrize("value", [{}, [None]])
def test_rejects_malformed_native_array(case, value):
    write_json(case.paths[1], value)
    with pytest.raises(ValueError):
        compare_multilabel(*case.paths)


def test_cross_checks_native_inputs_and_prepared_image_binding(case):
    case.native[0]["image_sha256"] = "0"*64
    write_json(case.paths[1], case.native)
    with pytest.raises(ValueError, match="image hash"):
        compare_multilabel(*case.paths)
    prepared = case.paths[0]
    manifest = json.loads((prepared / "manifest.json").read_bytes())
    examples = json.loads((prepared / "examples.json").read_bytes())
    examples[-1]["image_sha256"] = "0"*64
    write_json(prepared / "examples.json", examples)
    manifest["files_sha256"]["examples.json"] = file_sha256(prepared / "examples.json")
    write_json(prepared / "manifest.json", manifest)
    with pytest.raises(ValueError, match="prepared image hashes"):
        compare_multilabel(*case.paths)


@pytest.mark.parametrize("selection", [{"train": 2}, {"validation": 2}, {"train_diagnostic": 2}])
def test_rejects_sampled_or_probe_inputs(prepare_split, tmp_path, selection):
    prepared = prepare_split(**selection).parent
    with pytest.raises(ValueError, match="full multilabel"):
        compare_multilabel(prepared, tmp_path, tmp_path, tmp_path)
