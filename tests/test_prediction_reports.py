"""Compatibility, linear serialization and recovery of streamed prediction reports."""

import json

import pytest

from edugraph_classify.learning_data import write_json
from edugraph_classify.self_hosted_run import _prediction_report


@pytest.mark.parametrize("records", [
    [],
    [{}],
    [
        {"text": "é, 数\nline\u2028separator", "id": "validation/2.png",
         "probabilities": [0.125, 0.875], "extra": {"empty": [], "active": True}},
        {"id": "validation/1.png", "text": '"quotes" and \\slashes', "extra": None},
    ],
])
def test_streamed_report_matches_atomic_json_bytes(tmp_path, records):
    final = tmp_path / "epoch-1-predictions.json"
    expected = tmp_path / "expected.json"
    write_json(expected, records)

    with _prediction_report(final) as append:
        for record in records:
            append(record)
            assert not final.exists()

    assert final.read_bytes() == expected.read_bytes()
    assert set(tmp_path.iterdir()) == {expected, final}


def test_each_prediction_is_serialized_once(tmp_path):
    class CountedPrediction(dict):
        serializations = 0

        def items(self):
            self.serializations += 1
            return super().items()

    records = [CountedPrediction(id=f"validation/{i}.png") for i in range(12)]
    final = tmp_path / "baseline-predictions.json"
    with _prediction_report(final) as append:
        for record in records:
            append(record)

    assert [record.serializations for record in records] == [1] * len(records)
    assert json.loads(final.read_bytes()) == records


def test_failed_pass_preserves_prefix_and_retry_publishes_only_fresh_rows(tmp_path):
    final = tmp_path / "epoch-1-predictions.json"
    partial = final.with_suffix(".partial.json")
    write_json(final, [{"id": "old"}])
    previous = final.read_bytes()

    with pytest.raises(RuntimeError, match="prediction failed"):
        with _prediction_report(final) as append:
            append({"id": "first"})
            append({"id": "second"})
            raise RuntimeError("prediction failed")

    assert final.read_bytes() == previous
    assert json.loads(partial.read_bytes()) == [{"id": "first"}, {"id": "second"}]
    with _prediction_report(final) as append:
        append({"id": "retry"})
        assert final.read_bytes() == previous

    assert json.loads(final.read_bytes()) == [{"id": "retry"}]
    assert list(tmp_path.iterdir()) == [final]


def test_serialization_error_keeps_only_complete_predictions(tmp_path):
    final = tmp_path / "final-predictions.json"
    with pytest.raises(TypeError):
        with _prediction_report(final) as append:
            append({"id": "first"})
            append({"id": "unserializable", "value": object()})

    assert not final.exists()
    assert json.loads(final.with_suffix(".partial.json").read_bytes()) == [{"id": "first"}]
