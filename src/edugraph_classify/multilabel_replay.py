"""Replay a pinned validation split on one GGUF precision without exposing gold."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from .learning_data import safe_relative
from .multilabel_gguf import gguf_predictor


def _image_paths(images: Path, rows: list[dict]) -> list[Path]:
    if not rows or not images.is_dir() or images.is_symlink() or images.is_junction():
        raise ValueError("expected a nonempty replay split and a local image directory")
    paths = []
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"id", "image_path", "image_sha256", "prompt_tokens"}
                or not isinstance(row["id"], str) or not row["id"].strip()
                or not isinstance(row["image_path"], str)
                or not isinstance(row["image_sha256"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", row["image_sha256"])
                or type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 1):
            raise ValueError("invalid replay row or unexpected supervision")
        relative = Path(safe_relative(row["image_path"]))
        if relative.as_posix() != row["image_path"]:
            raise ValueError("noncanonical replay image path")
        path = images
        for part in relative.parts:
            path = path / part
            if path.is_symlink() or path.is_junction():
                raise ValueError("replay image path contains a link")
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("expected a regular, unlinked replay image file")
        paths.append(path)
    if (len(set(paths)) != len(rows) or len({row["id"] for row in rows}) != len(rows)
            or len({row["image_sha256"] for row in rows}) != len(rows)):
        raise ValueError("duplicate replay ID, image path or digest")
    return paths


def replay_split(candidate: Path, images: Path, rows: list[dict], output: Path, *,
                 precision: str, binary: Path, progress, stop_requested,
                 predictor_factory=gguf_predictor) -> dict:
    """Stream one record per image in prepared order. The caller pins the full cohort."""
    started = time.monotonic()
    if precision not in ("BF16", "Q4_K_M"):
        raise ValueError("expected BF16 or Q4_K_M")
    paths = _image_paths(images, rows)
    log = output.with_suffix(".log")
    if log == output or log.exists() or log.is_symlink():
        raise FileExistsError("replay requires a fresh server log")
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = len(rows)
    with output.open("xb") as stream, predictor_factory(
        candidate, precision=precision, binary=binary, log_path=log
    ) as predictor:
        ready = time.monotonic()
        for done, (row, path) in enumerate(zip(rows, paths, strict=True), 1):
            if stop_requested():
                raise InterruptedError("stop requested during GGUF replay")
            image = path.read_bytes()
            if hashlib.sha256(image).hexdigest() != row["image_sha256"]:
                raise ValueError("replay image bytes differ from the prepared hash")
            record = predictor.predict_record(image)
            usage = record.get("usage")
            if (usage != {"prompt_tokens": row["prompt_tokens"], "completion_tokens": 0}
                    or any(type(value) is not int for value in usage.values())):
                raise ValueError("GGUF token usage differs from the prepared prompt")
            result = {**record, "id": row["id"], "image_sha256": row["image_sha256"]}
            line = (json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
            stream.write(line)
            digest.update(line)
            if done == 1 or done % 100 == 0 or done == total:
                stream.flush()
                progress(done, total)
        prediction_seconds = time.monotonic() - ready
    return {"precision": precision, "total": total, "sha256": digest.hexdigest(),
            "elapsed_seconds": time.monotonic() - started, "prediction_seconds": prediction_seconds}
