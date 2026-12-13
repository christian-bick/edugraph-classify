"""Local GGUF comparison with the native K–12 renderer, FP32 head and decoder."""
from __future__ import annotations

import base64
import io
import json
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from PIL import Image

from .gguf_export import MULTILABEL_LLAMA_COMMIT, file_sha256, tree_sha256
from .inference_benchmark import LlamaServer
from .multilabel import OutputPolicy
from .multilabel_head import CpuClassifierHead
from .multilabel_inference import load_predictor
from .qwen_rendering import VisionExample

_IMAGE_SPAN = "<|vision_start|><|image_pad|><|vision_end|>"


def _image(example: VisionExample, processor) -> str:
    """Decode and resize just as in training, then transport the RGB pixels losslessly."""
    from torchvision.transforms.functional import pil_to_tensor, to_pil_image

    factor = processor.patch_size * processor.merge_size
    with Image.open(io.BytesIO(example.image)) as jpeg:
        rgb = pil_to_tensor(jpeg.convert("RGB")).unsqueeze(0)
    resized = processor.resize(rgb, size=processor.size, resample=processor.resample, factor=factor)
    height, width = resized.shape[-2:]
    if height * width != example.image_tokens * factor ** 2:
        raise ValueError("resized image differs from the native image span")
    png = io.BytesIO()
    to_pil_image(resized[0]).save(png, format="PNG")
    return base64.b64encode(png.getvalue()).decode("ascii")


def _prompt(example: VisionExample, tokenizer, marker: str) -> str:
    # mtmd supplies its own vision boundary tokens around the image. Preserve
    # every other token, including the final assistant prefix used in training.
    tokens = example.sampling_tokens()
    prompt = tokenizer.decode(tokens, skip_special_tokens=False)
    if (prompt.count(_IMAGE_SPAN) != 1 or marker in prompt or
            tokenizer.encode(prompt, add_special_tokens=False) != tokens):
        raise ValueError("cannot reproduce the native single-image prompt")
    return prompt.replace(_IMAGE_SPAN, marker)


class _EmbeddingEngine:
    def __init__(self, client, renderer, marker, policy, hidden_size):
        self.client, self.renderer, self.marker = client, renderer, marker
        self.policy, self.hidden_size = policy, hidden_size

    def load_adapter(self, adapter: Path):
        # The language LoRA is already merged into the GGUF weights.
        self.head = CpuClassifierHead(adapter, self.policy, self.hidden_size)

    def predict(self, example: VisionExample, evaluation: dict, schema: dict) -> dict:
        if evaluation["threshold"] != self.policy.threshold:
            raise ValueError("inference threshold differs from the pinned output policy")
        start = time.monotonic()
        payload = {
            "input": {"prompt_string": _prompt(example, self.renderer.tokenizer, self.marker),
                      "multimodal_data": [_image(example, self.renderer.image_processor)]},
            "embd_normalize": -1,
        }
        result = self.client.post("/v1/embeddings", json=payload).raise_for_status().json()
        if result.get("usage", {}).get("prompt_tokens") != example.prompt_tokens:
            raise ValueError("llama.cpp and native prompt token counts differ")
        rows = result.get("data")
        if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("index") != 0:
            raise ValueError("expected exactly one pooled embedding")
        record = self.head.predict(rows[0].get("embedding"))
        return {**record, "latency_seconds": time.monotonic() - start,
                "usage": {"prompt_tokens": example.prompt_tokens, "completion_tokens": 0}}


@contextmanager
def gguf_predictor(directory: Path, *, binary: Path, log_path: Path, precision: str = "Q4_K_M"):
    """Run one verified candidate locally. The caller must trust the export receipt."""
    if precision not in ("BF16", "Q4_K_M"):
        raise ValueError("expected BF16 or Q4_K_M")
    root = Path(directory).resolve()
    source = root / "source"
    receipt = json.loads((root / "export.json").read_bytes())
    gguf = receipt["gguf"]
    model, projector = root / f"model-{precision}.gguf", root / "mmproj-BF16.gguf"
    language = "language_bf16" if precision == "BF16" else "language_quantized"
    if (gguf["llama_cpp_commit"] != MULTILABEL_LLAMA_COMMIT or gguf["quantization"] != "Q4_K_M"
            or tree_sha256(source) != receipt["source_files_sha256"]
            or file_sha256(projector) != gguf["mmproj_bf16"]["sha256"]
            or file_sha256(model) != gguf[language]["sha256"]):
        raise ValueError("GGUF candidate differs from the pinned export")
    config = json.loads((source / "manifest.json").read_bytes())["recipe"]
    server = LlamaServer(model=model, mmproj=projector, chat_template=None, parallel=1,
                         context_per_slot=config["training"]["max_context_tokens"], ubatch_size=512,
                         log_path=log_path, binary=binary)
    with server, httpx.Client(base_url=f"http://127.0.0.1:{server.port}", trust_env=False, timeout=300) as client:
        props = client.get("/props").raise_for_status().json()
        marker = props.get("media_marker")
        revision = props["build_info"].split("-")[-1]
        if (len(revision) < 7 or not MULTILABEL_LLAMA_COMMIT.startswith(revision)
                or props.get("model_path") != str(model) or not props["modalities"].get("vision")
                or not isinstance(marker, str) or not marker):
            raise ValueError("expected the pinned multimodal llama.cpp server and model")

        def factory(manifest, renderer):
            policy = OutputPolicy.from_mapping(manifest["multilabel_policy"])
            if policy.sha256 != receipt["output_policy_sha256"] or manifest["run_id"] != receipt["source_run_id"]:
                raise ValueError("GGUF source identity or label order differs from the export")
            return _EmbeddingEngine(client, renderer, marker, policy, receipt["hidden_size"])

        yield load_predictor(source, engine_factory=factory)
