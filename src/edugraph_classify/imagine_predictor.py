"""Serve the K–12 classifier head behind Imagine's single-image HTTP interface."""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import tempfile
import threading
from http import HTTPStatus
from pathlib import Path

import httpx
from PIL import Image

from .contracts import LabelSet
from .multilabel import OutputPolicy
from .multilabel_gguf import gguf_predictor

# 3 Mi RGB pixels transported as base64 PNG, plus the closed label schema.
MAX_BODY = 16 * 1024 * 1024
PNG_PREFIX = "data:image/png;base64,"
LOG = logging.getLogger(__name__)


def _request_image(body: bytes, predictor) -> bytes:
    """Accept only the pinned request. Never fetch a caller-supplied URL."""
    request = json.loads(body)
    try:
        url = request["messages"][0]["content"][1]["image_url"]["url"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("Missing inline image") from error
    if not isinstance(url, str) or not url.startswith(PNG_PREFIX):
        raise ValueError("Expected lossless image transport")
    expected = {
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": predictor.renderer.user},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
        "temperature": 0,
        "max_tokens": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object", "schema": predictor.schema},
        "stream": False,
    }
    # Python equates False with zero. Keep JSON booleans and numeric controls distinct.
    if (request != expected or type(request["max_tokens"]) is not int
            or type(request["temperature"]) not in (int, float)
            or request["stream"] is not False
            or request["chat_template_kwargs"]["enable_thinking"] is not False):
        raise ValueError("Unexpected classifier settings")
    raw = base64.b64decode(url[len(PNG_PREFIX):], validate=True)
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
        if (image.mode != "RGB" or max(image.size) > 4096 or image.width * image.height > 3145728
                or image.is_animated):
            raise ValueError("Expected one bounded RGB image")
        image.verify()
    return raw


def _serving_text(record: dict, policy: OutputPolicy) -> str:
    """Fill empty Imagine dimensions without changing the verified prediction record."""
    labels = json.loads(record["text"])
    missing = [field for field in ("areas", "abilities") if not labels[field]]
    if not missing:
        return record["text"]

    scores = record["probabilities"]
    for field in missing:
        columns = (i for i, dimension in enumerate(policy.dimensions) if dimension == field)
        # max keeps the first column in the pinned label order on ties.
        best = max(columns, key=lambda i: scores[i])
        labels[field] = [policy.labels[best]]
    text = LabelSet.from_mapping(labels).to_json()
    LOG.info("Classifier fallback dimensions=%s", ",".join(missing))
    return text


def _reply(start_response, status: HTTPStatus, body: dict):
    data = json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    start_response(f"{status.value} {status.phrase}", [
        ("Content-Type", "application/json"), ("Content-Length", str(len(data))),
    ])
    return [data]


class ImaginePredictor:
    """One warm llama.cpp slot. A second worker can answer health probes."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.slot = threading.Lock()

    def __call__(self, environ, start_response):
        route = environ["REQUEST_METHOD"], environ["PATH_INFO"]
        if route == ("GET", "/health"):
            try:
                self.predictor.engine.client.get("/health", timeout=3).raise_for_status()
            except httpx.HTTPError:
                return _reply(start_response, HTTPStatus.SERVICE_UNAVAILABLE, {"status": "unavailable"})
            return _reply(start_response, HTTPStatus.OK, {"status": "ok"})
        if route != ("POST", "/v1/chat/completions"):
            return _reply(start_response, HTTPStatus.NOT_FOUND, {"error": "Unknown route"})
        if environ.get("CONTENT_TYPE", "").split(";")[0].strip().lower() != "application/json":
            return _reply(start_response, HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected JSON"})
        try:
            length = int(environ.get("CONTENT_LENGTH") or "0")
            if not 0 < length <= MAX_BODY:
                return _reply(start_response, HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Invalid body size"})
            image = _request_image(environ["wsgi.input"].read(length), self.predictor)
        except (ValueError, OSError, SyntaxError, RecursionError, Image.DecompressionBombError):
            return _reply(start_response, HTTPStatus.BAD_REQUEST, {"error": "Invalid K–12 classification request"})

        if not self.slot.acquire(blocking=False):
            return _reply(start_response, HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Classifier busy"})
        try:
            result = self.predictor.predict_record(image)
            usage = result["usage"]
            if (not isinstance(usage, dict) or type(usage["prompt_tokens"]) is not int
                    or usage["prompt_tokens"] < 1 or type(usage["completion_tokens"]) is not int
                    or usage["completion_tokens"] != 0):
                raise ValueError("Unexpected token usage")
            text = _serving_text(result, self.predictor.policy)
            return _reply(start_response, HTTPStatus.OK, {
                "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {**usage, "total_tokens": usage["prompt_tokens"]},
            })
        except (httpx.HTTPError, OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            LOG.error("Classifier inference failed (%s)", type(error).__name__)
            return _reply(start_response, HTTPStatus.BAD_GATEWAY, {"error": "Classifier inference failed"})
        finally:
            self.slot.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8080"))
    args = parser.parse_args(argv)
    from waitress import serve

    LOG.setLevel(logging.INFO)
    with tempfile.TemporaryDirectory(prefix="edugraph-") as logs, gguf_predictor(
        args.model_directory, binary=args.binary.resolve(), log_path=Path(logs) / "llama-server.log"
    ) as predictor:
        serve(ImaginePredictor(predictor), host=args.host, port=args.port, threads=2, max_request_body_size=MAX_BODY)


if __name__ == "__main__":  # pragma: no cover
    main()
