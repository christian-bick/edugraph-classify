"""Exercise Imagine's WSGI contract without a model, Waitress or a listening socket."""
import base64
import io
import json
import logging
import sys
from contextlib import contextmanager
from copy import deepcopy
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from edugraph_classify import imagine_predictor as service
from edugraph_classify.multilabel import OutputPolicy


def image_bytes(mode="RGB", size=(13, 9), *, animated=False, fmt="PNG"):
    stream = io.BytesIO()
    options = {"save_all": True, "append_images": [Image.new(mode, size, "red")]} if animated else {}
    Image.new(mode, size).save(stream, format=fmt, **options)
    return stream.getvalue()


def payload(image=None):
    encoded = base64.b64encode(image if image is not None else image_bytes()).decode()
    return {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Classify the exercise."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
        ]}],
        "temperature": 0, "max_tokens": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object", "schema": {"type": "object"}},
    }


def prediction(policy, scores):
    return {
        "text": policy.decode(scores).to_json(),
        "usage": {"prompt_tokens": 242, "completion_tokens": 0},
        "probabilities": scores, "label_order": list(policy.labels), "output_policy_sha256": policy.sha256,
    }


@pytest.fixture
def app():
    policy = OutputPolicy(
        labels=("Addition", "Base10", "ConceptClassification", "InverseElement", "ProcedureExecution", "RationalNumbers"),
        dimensions=("areas", "scopes", "abilities", "areas", "abilities", "scopes"),
        threshold=0.5, ontology_version="0.40.0", ontology_snapshot_sha256="a" * 64, lens_catalog_sha256="b" * 64,
    )
    record = prediction(policy, [0.5, 0.5, 0.6, 0.8, 0.5, 0.9])
    return service.ImaginePredictor(SimpleNamespace(
        renderer=SimpleNamespace(user="Classify the exercise."), schema={"type": "object"}, policy=policy,
        predict_record=Mock(return_value=record), engine=SimpleNamespace(client=Mock()),
    ))


def request(app, body=None, *, status=200, method="POST", path="/v1/chat/completions", **extra):
    if not isinstance(body, bytes):
        body = json.dumps(payload() if body is None else body).encode()
    environ = {
        "REQUEST_METHOD": method, "PATH_INFO": path, "CONTENT_TYPE": "Application/JSON; charset=utf-8",
        "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body), **extra,
    }
    start = Mock()
    data = b"".join(app(environ, start))
    start.assert_called_once()
    line, headers = start.call_args.args
    assert line == f"{status} {HTTPStatus(status).phrase}"
    assert dict(headers) == {"Content-Type": "application/json", "Content-Length": str(len(data))}
    return json.loads(data)


@pytest.mark.parametrize("temperature", [0, 0.0])
def test_lossless_image_and_complete_raw_labels_survive_without_extra_diagnostics(app, temperature, caplog):
    caplog.set_level(logging.INFO, logger=service.LOG.name)
    image = image_bytes(size=(10, 20))
    expected_text = app.predictor.predict_record.return_value["text"]
    result = request(app, {**payload(image), "temperature": temperature})
    app.predictor.predict_record.assert_called_once_with(image)
    assert not caplog.messages
    assert result == {
        "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": expected_text,
        }}],
        "usage": {"prompt_tokens": 242, "completion_tokens": 0, "total_tokens": 242},
    }


@pytest.mark.parametrize(("scores", "areas", "scopes", "abilities", "missing"), [
    ([0.01, 0.99, 0.5, 0.04, 0.8, 0.7], ["InverseElement"], ["Base10", "RationalNumbers"],
     ["ConceptClassification", "ProcedureExecution"], "areas"),
    ([0.9, 0.2, 0.1, 0.5, 0.3, 0.1], ["Addition", "InverseElement"], [], ["ProcedureExecution"], "abilities"),
    ([0.4, 0.9, 0.02, 0.2, 0.03, 0.1], ["Addition"], ["Base10"], ["ProcedureExecution"], "areas,abilities"),
    ([0.0] * 6, ["Addition"], [], ["ConceptClassification"], "areas,abilities"),
])
def test_fallback_fills_only_empty_dimensions_and_preserves_record(app, caplog, scores, areas, scopes, abilities, missing):
    model = app.predictor.predict_record
    model.return_value = prediction(app.predictor.policy, scores)
    raw = deepcopy(model.return_value)
    with caplog.at_level(logging.INFO, logger=service.LOG.name):
        response = request(app)
    model.assert_called_once()
    assert model.return_value == raw
    assert caplog.messages == [f"Classifier fallback dimensions={missing}"]
    message = response["choices"][0]["message"]
    assert json.loads(message["content"]) == {"areas": areas, "scopes": scopes, "abilities": abilities}


@pytest.mark.parametrize("body", [
    b"not-json", b"null", {}, {"messages": []}, {"messages": [None]},
    {"messages": [{"content": [None, None]}]},
])
def test_malformed_requests_do_not_reach_model(app, body):
    assert "error" in request(app, body, status=400)
    app.predictor.predict_record.assert_not_called()


@pytest.mark.parametrize("url", [
    None, "https://example.invalid/never-fetch", "data:image/jpeg;base64,AA==",
    "data:image/png;base64,not!base64", "data:image/png;base64,",
])
def test_only_inline_png_is_allowed(app, url):
    data = payload()
    data["messages"][0]["content"][1]["image_url"]["url"] = url
    request(app, data, status=400)
    app.predictor.predict_record.assert_not_called()


def test_valid_png_with_an_incorrect_message_mime_type_is_rejected(app):
    data = payload()
    image = data["messages"][0]["content"][1]["image_url"]
    image["url"] = image["url"].replace("image/png", "image/jpeg")
    request(app, data, status=400)
    app.predictor.predict_record.assert_not_called()


@pytest.mark.parametrize("override", [
    {"temperature": 1}, {"temperature": False}, {"temperature": "0"},
    {"max_tokens": 512}, {"max_tokens": False}, {"max_tokens": 0.0},
    {"stream": True}, {"stream": 0}, {"stream": 0.0},
    {"chat_template_kwargs": {"enable_thinking": True}},
    {"chat_template_kwargs": {"enable_thinking": 0}},
    {"chat_template_kwargs": {"enable_thinking": 0.0}},
    {"response_format": {"type": "json_object", "schema": {}}}, {"lens": "override"},
])
def test_request_cannot_override_prediction_contract(app, override):
    request(app, {**payload(), **override}, status=400)
    app.predictor.predict_record.assert_not_called()


def test_prompt_and_single_image_are_fixed(app):
    data = payload()
    content = data["messages"][0]["content"]
    content[0]["text"] = "Use another prompt."
    request(app, data, status=400)
    content[0]["text"] = app.predictor.renderer.user
    content.append(content[1])
    request(app, data, status=400)
    app.predictor.predict_record.assert_not_called()


@pytest.mark.parametrize("options", [
    {"fmt": "JPEG"}, {"mode": "RGBA"}, {"animated": True},
    {"size": (4097, 1)}, {"size": (1024, 3073)},
])
def test_image_must_be_one_bounded_rgb_png(app, options):
    request(app, payload(image_bytes(**options)), status=400)
    app.predictor.predict_record.assert_not_called()


@pytest.mark.parametrize(("extra", "status"), [
    ({"method": "GET"}, 404), ({"path": "/v1/embeddings"}, 404),
    ({"CONTENT_TYPE": "text/plain"}, 415), ({"CONTENT_LENGTH": ""}, 413),
    ({"CONTENT_LENGTH": "-1"}, 413), ({"CONTENT_LENGTH": str(service.MAX_BODY + 1)}, 413),
    ({"CONTENT_LENGTH": "invalid"}, 400),
])
def test_route_and_header_checks_precede_body_parsing(app, extra, status):
    stream = Mock()
    request(app, status=status, **{**extra, "wsgi.input": stream})
    stream.read.assert_not_called()
    app.predictor.predict_record.assert_not_called()


def test_health_checks_engine_even_when_the_single_slot_is_busy(app):
    get = app.predictor.engine.client.get
    with app.slot:
        assert request(app, status=503) == {"error": "Classifier busy"}
        assert request(app, method="GET", path="/health") == {"status": "ok"}
        get.assert_called_once_with("/health", timeout=3)
        get.return_value.raise_for_status.assert_called_once_with()
        get.side_effect = httpx.ConnectError("unavailable")
        assert request(app, method="GET", path="/health", status=503) == {"status": "unavailable"}
    app.predictor.predict_record.assert_not_called()
    request(app)


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout("private input"), RuntimeError("private input"), OSError("private input"),
    {}, {"usage": None},
])
def test_inference_failure_releases_slot_and_does_not_log_inputs(app, failure, caplog):
    model = app.predictor.predict_record
    model.side_effect = [failure, model.return_value]
    assert request(app, status=502) == {"error": "Classifier inference failed"}
    assert "private input" not in caplog.text
    request(app)


@pytest.mark.parametrize(("field", "value"), [
    ("completion_tokens", 1), ("completion_tokens", False), ("completion_tokens", 0.0),
    ("prompt_tokens", True), ("prompt_tokens", 242.0), ("prompt_tokens", 0), ("prompt_tokens", -1),
])
def test_invalid_usage_never_reaches_client(app, field, value):
    app.predictor.predict_record.return_value["usage"][field] = value
    assert request(app, status=502) == {"error": "Classifier inference failed"}
    assert not app.slot.locked()


@pytest.mark.parametrize("failure", [False, True])
def test_cli_owns_one_predictor_and_cleans_up_on_exit(app, tmp_path, monkeypatch, failure):
    monkeypatch.setenv("PORT", "8192")
    monkeypatch.setattr(service.tempfile, "tempdir", str(tmp_path))
    events = []

    @contextmanager
    def open_predictor(directory, *, binary, log_path):
        assert directory == tmp_path
        assert binary == (tmp_path / "server").resolve()
        assert log_path.parent.parent == tmp_path
        assert log_path.name == "llama-server.log"
        log_path.write_text("test")
        events.append("open")
        try:
            yield app.predictor
        finally:
            assert log_path.is_file()
            events.append("close")

    def serve(instance, **kwargs):
        assert instance.predictor is app.predictor
        assert kwargs == {"host": "0.0.0.0" if failure else "127.0.0.1",
                          "port": 9000 if failure else 8192, "threads": 2,
                          "max_request_body_size": service.MAX_BODY}
        events.append("serve")
        if failure:
            raise RuntimeError("bind failed")

    monkeypatch.setattr(service, "gguf_predictor", open_predictor)
    monkeypatch.setitem(sys.modules, "waitress", SimpleNamespace(serve=serve))
    args = ["--model-directory", str(tmp_path), "--binary", str(tmp_path / "server")]
    if failure:
        with pytest.raises(RuntimeError, match="bind failed"):
            service.main([*args, "--host", "0.0.0.0", "--port", "9000"])
    else:
        service.main(args)
    assert events == ["open", "serve", "close"]
    assert not list(tmp_path.iterdir())
