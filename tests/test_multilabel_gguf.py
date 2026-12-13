"""Exercise the local GGUF request and classifier contract without a model download."""
import base64
import io
import json
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import torch
from PIL import Image

from edugraph_classify import multilabel_gguf as gguf
from edugraph_classify.qwen_rendering import VisionExample
from test_learning import png
from test_multilabel_inference import exported, write_json


@pytest.fixture
def candidate(exported, monkeypatch, tmp_path):
    root = tmp_path / "candidate"
    root.mkdir()
    shutil.copytree(exported.directory, root / "source")
    language = root / "model-Q4_K_M.gguf"
    bf16 = root / "model-BF16.gguf"
    projector = root / "mmproj-BF16.gguf"
    for path in (language, bf16, projector):
        path.write_bytes(path.name.encode())
    receipt = {"source_files_sha256": gguf.tree_sha256(root / "source"),
               "hidden_size": 2, "output_policy_sha256": exported.policy.sha256,
               "source_run_id": "selected-run",
               "gguf": {"llama_cpp_commit": gguf.MULTILABEL_LLAMA_COMMIT, "quantization": "Q4_K_M",
                        "language_quantized": {"sha256": gguf.file_sha256(language)},
                        "language_bf16": {"sha256": gguf.file_sha256(bf16)},
                        "mmproj_bf16": {"sha256": gguf.file_sha256(projector)}}}
    write_json(root / "export.json", receipt)
    props = {"model_path": str(language), "build_info": "b11384-0faee5004",
             "modalities": {"vision": True}, "media_marker": "<__media_random__>"}
    answer = {"usage": {"prompt_tokens": 10}, "data": [{"embedding": [3., 4.], "index": 0}]}
    calls = []

    def respond(request):
        assert request.url.host == "127.0.0.1"
        if request.method == "GET":
            assert request.url.path == "/props"
            return httpx.Response(200, json=props)
        assert request.url.path == "/v1/embeddings"
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=answer)

    client = httpx.Client
    monkeypatch.setattr(gguf.httpx, "Client", lambda **kw: client(**kw, transport=httpx.MockTransport(respond)))
    starts, exits = [], []
    monkeypatch.setattr(gguf.LlamaServer, "__enter__", lambda server: starts.append(server))
    monkeypatch.setattr(gguf.LlamaServer, "__exit__", lambda server, *args: exits.append(server))
    example = VisionExample((1, 2), (4, 5), (), png(), 6, 3)
    tokenizer = SimpleNamespace(encode=Mock(return_value=example.sampling_tokens()),
                                decode=Mock(return_value=f"prefix{gguf._IMAGE_SPAN}assistant"))
    processor = SimpleNamespace(patch_size=1, merge_size=2, size={}, resample=3,
                                resize=Mock(return_value=torch.zeros(1, 3, 6, 4, dtype=torch.uint8)))
    renderer = SimpleNamespace(tokenizer=tokenizer, image_processor=processor, render=Mock(return_value=example))
    load = gguf.load_predictor
    monkeypatch.setattr(gguf, "load_predictor", lambda source, **kw: load(
        source, renderer_factory=lambda *args: renderer, **kw))

    def open_model(precision="Q4_K_M"):
        return gguf.gguf_predictor(root, binary=root / "server", log_path=tmp_path / "log", precision=precision)

    return SimpleNamespace(root=root, receipt=receipt, exported=exported, bf16=bf16, props=props,
                           processor=processor, tokenizer=tokenizer, calls=calls, answer=answer,
                           starts=starts, exits=exits, open_model=open_model)


@pytest.mark.parametrize("precision", ["BF16", "Q4_K_M"])
def test_candidate_uses_the_rendered_image_and_entire_head(candidate, precision):
    c = candidate
    if precision == "BF16":
        c.props["model_path"] = str(c.bf16)
    with c.open_model(precision) as predictor:
        record = predictor.predict_record(b"original")
        assert record["usage"] == {"prompt_tokens": 10, "completion_tokens": 0}
        assert record["probabilities"] == [.5] * len(c.exported.policy.labels)
        assert json.loads(record["text"]) == predictor.predict(b"original")
    assert c.exits == c.starts and len(c.starts) == 1
    assert str(c.starts[0].model) == c.props["model_path"]
    assert c.starts[0]._mode_args()[:5] == ["--embeddings", "--pooling", "last", "--embd-normalize", "-1"]
    assert c.calls[0] == c.calls[1]
    body = c.calls[0]
    assert set(body) == {"input", "embd_normalize"} and body["embd_normalize"] == -1
    assert body["input"]["prompt_string"] == "prefix<__media_random__>assistant"
    encoded, = body["input"]["multimodal_data"]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
        assert image.size == (4, 6) and image.format == "PNG"


@pytest.mark.parametrize("name", ["model-Q4_K_M.gguf", "mmproj-BF16.gguf", "source/adapter/classifier_head.safetensors"])
def test_changed_artifacts_fail_before_server_start(candidate, name):
    (candidate.root / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned export"), candidate.open_model():
        pytest.fail()
    assert not candidate.starts


def test_reject_unsupported_precision_wrong_runtime_and_policy(candidate):
    with pytest.raises(ValueError, match="BF16"), candidate.open_model("Q8"):
        pytest.fail()
    candidate.props["build_info"] = "b1-aaaaaaa"
    with pytest.raises(ValueError, match="multimodal"), candidate.open_model():
        pytest.fail()
    candidate.props["build_info"] = "b11384-0faee5004"
    candidate.receipt["output_policy_sha256"] = "0" * 64
    write_json(candidate.root / "export.json", candidate.receipt)
    with pytest.raises(ValueError, match="label order"), candidate.open_model():
        pytest.fail()
    assert candidate.exits == candidate.starts


def test_refuse_drift_in_rendering_scoring_and_pooling(candidate):
    with candidate.open_model() as predictor:
        candidate.answer["usage"]["prompt_tokens"] = 9
        with pytest.raises(ValueError, match="token counts"):
            predictor.predict(b"input")
        candidate.answer["usage"]["prompt_tokens"] = 10
        candidate.answer["data"] *= 2
        with pytest.raises(ValueError, match="one pooled"):
            predictor.predict(b"input")
        candidate.processor.resize.return_value = torch.zeros(1, 3, 2, 2)
        with pytest.raises(ValueError, match="image span"):
            predictor.predict(b"input")
        candidate.tokenizer.encode.return_value = [1]
        with pytest.raises(ValueError, match="single-image prompt"):
            predictor.predict(b"input")
        predictor.config["evaluation"]["threshold"] = .9
        with pytest.raises(ValueError, match="threshold"):
            predictor.predict(b"input")
    assert len(candidate.calls) == 2
