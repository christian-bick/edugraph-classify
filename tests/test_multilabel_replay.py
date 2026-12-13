"""Replay the released image-only contract without starting a GPU or a server."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from edugraph_classify.dataset import file_sha256
from edugraph_classify.multilabel_replay import replay_split


def _rows(root, count):
    (root / "images").mkdir()
    rows = []
    for i in range(count):
        image = f"pixels-{i}".encode()
        name = f"images/{i}.png"
        (root / name).write_bytes(image)
        rows.append({"id": f"validation/{i}.png", "image_path": name,
                     "image_sha256": hashlib.sha256(image).hexdigest(), "prompt_tokens": 123})
    return rows


@pytest.fixture
def job(tmp_path):
    predictor = Mock()
    predictor.predict_record.return_value = {
        "text": '{"areas":[],"scopes":[],"abilities":[]}', "label_order": ["Addition"],
        "probabilities": [.12], "output_policy_sha256": "a" * 64, "latency_seconds": .2,
        "usage": {"prompt_tokens": 123, "completion_tokens": 0},
    }

    @contextmanager
    def server(*args, **kwargs):
        try:
            yield predictor
        finally:
            predictor.shutdown()

    options = dict(candidate=tmp_path / "model", images=tmp_path, output=tmp_path / "reports" / "result.jsonl",
                   precision="Q4_K_M", binary=tmp_path / "server", progress=Mock(),
                   stop_requested=lambda: False, predictor_factory=Mock(side_effect=server))
    return options, predictor


@pytest.mark.parametrize("precision,count,milestones", [
    ("BF16", 1, [1]), ("Q4_K_M", 100, [1, 100]), ("BF16", 201, [1, 100, 200, 201]),
])
def test_streaming_one_server_complete_split_in_order(job, precision, count, milestones):
    opts, model = job
    rows = _rows(opts["images"], count)
    opts["precision"] = precision
    output = opts["output"]
    calls = []

    def observe(done, total):
        assert total == count
        assert len(output.read_bytes().splitlines()) == done
        calls.append(done)

    opts["progress"] = observe
    result = replay_split(rows=rows, **opts)
    assert calls == milestones
    assert result["total"] == count and result["precision"] == precision
    assert result["sha256"] == file_sha256(output)
    assert result["elapsed_seconds"] >= result["prediction_seconds"] >= 0
    opts["predictor_factory"].assert_called_once_with(
        opts["candidate"], precision=precision, binary=opts["binary"], log_path=output.with_suffix(".log"))
    model.shutdown.assert_called_once_with()
    assert [call.args for call in model.predict_record.call_args_list] == [
        (f"pixels-{i}".encode(),) for i in range(count)]
    assert [json.loads(line) for line in output.read_bytes().splitlines()] == [
        {**model.predict_record.return_value, "id": r["id"], "image_sha256": r["image_sha256"]} for r in rows]
    with pytest.raises(FileExistsError):
        replay_split(rows=rows, **opts)
    assert result["sha256"] == file_sha256(output)
    opts["predictor_factory"].assert_called_once()


@pytest.mark.parametrize("change", [
    {"gold": []}, {"id": ""}, {"image_sha256": "x" * 64}, {"prompt_tokens": True},
    {"prompt_tokens": 0}, {"image_path": None}, {"image_path": "images/./0.png"},
    {"image_path": "../task.png"}, {"image_path": "missing"}, {"image_path": "images"},
])
def test_reject_invalid_or_supervised_inputs_before_loading(job, change):
    opts, _ = job
    rows = _rows(opts["images"], 1)
    rows[0].update(change)
    with pytest.raises(ValueError):
        replay_split(rows=rows, **opts)
    opts["predictor_factory"].assert_not_called()


@pytest.mark.parametrize("name", ["id", "image_path", "image_sha256"])
def test_duplicate_identity_rejected(job, name):
    opts, _ = job
    rows = _rows(opts["images"], 2)
    rows[1][name] = rows[0][name]
    with pytest.raises(ValueError, match="duplicate"):
        replay_split(rows=rows, **opts)
    opts["predictor_factory"].assert_not_called()


def test_links_empty_cohort_bad_precision_and_log_collision(job, monkeypatch):
    opts, _ = job
    rows = _rows(opts["images"], 1)
    with pytest.raises(ValueError, match="nonempty"):
        replay_split(rows=[], **opts)
    with pytest.raises(ValueError, match="BF16"):
        replay_split(rows=rows, **{**opts, "precision": "Q8"})
    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_symlink", lambda path: path.name == "images")
        with pytest.raises(ValueError, match="link"):
            replay_split(rows=rows, **opts)
    opts["output"].parent.mkdir()
    opts["output"].with_suffix(".log").touch()
    with pytest.raises(FileExistsError, match="fresh"):
        replay_split(rows=rows, **opts)
    opts["predictor_factory"].assert_not_called()


def test_hash_drift_aborts_before_prediction(job):
    opts, model = job
    rows = _rows(opts["images"], 1)
    (opts["images"] / rows[0]["image_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        replay_split(rows=rows, **opts)
    model.predict_record.assert_not_called()
    model.shutdown.assert_called_once()
    opts["progress"].assert_not_called()


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 124, "completion_tokens": 0},
                                   {"prompt_tokens": 123.0, "completion_tokens": False},
                                   {"prompt_tokens": 123, "completion_tokens": 1}])
def test_bad_token_usage_is_never_written(job, usage):
    opts, model = job
    rows = _rows(opts["images"], 1)
    model.predict_record.return_value["usage"] = usage
    with pytest.raises(ValueError, match="token usage"):
        replay_split(rows=rows, **opts)
    assert opts["output"].read_bytes() == b""
    model.shutdown.assert_called_once()


def test_stop_preserves_partial_file_and_closes_server(job):
    opts, model = job
    rows = _rows(opts["images"], 3)
    opts["stop_requested"] = Mock(side_effect=[False, True])
    with pytest.raises(InterruptedError):
        replay_split(rows=rows, **opts)
    assert json.loads(opts["output"].read_bytes())["id"] == rows[0]["id"]
    opts["progress"].assert_called_once_with(1, 3)
    model.predict_record.assert_called_once()
    model.shutdown.assert_called_once()
