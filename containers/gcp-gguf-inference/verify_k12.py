"""Check the exact K–12 release directory before packaging the predictor."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REPOSITORY = "christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF"
CONTROLS = ("prompt.json", "closed_schema.json", "chat_template.jinja")
REQUIRED = {
    "export.json", "model-Q4_K_M.gguf", "mmproj-BF16.gguf", "LICENSE", "provenance.json",
    "source/manifest.json", "source/adapter/classifier_head.safetensors",
    "source/adapter/multilabel.json", "source/adapter/adapter_model.safetensors",
    *CONTROLS, *("source/" + name for name in CONTROLS),
}


def verify(directory: Path, receipt: dict, revision: str) -> None:
    if (receipt.get("repository") != REPOSITORY or not re.fullmatch("[0-9a-f]{40}", revision)
            or receipt.get("revision") != revision):
        raise ValueError("Expected the pinned K–12 GGUF repository and immutable revision")
    files = receipt["files"]
    if not REQUIRED.issubset(files):
        raise ValueError("Missing required K–12 inference assets in receipt")
    for name in CONTROLS:
        if files[name]["sha256"] != files["source/" + name]["sha256"]:
            raise ValueError(f"Imagine and predictor controls differ for {name}")

    # Enumerate local entries first so receipt keys can never address external paths.
    actual = {}
    if not directory.is_dir() or directory.is_symlink() or directory.is_junction():
        raise ValueError("Expected a regular release directory")
    for path in directory.rglob("*"):
        if path.is_symlink() or path.is_junction() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Expected regular release files only: {path.name}")
        if path.is_file():
            actual[path.relative_to(directory).as_posix()] = path
    if actual.keys() != files.keys():
        raise ValueError("Release files differ from the publication receipt")
    for name, path in actual.items():
        if path.stat().st_size != files[name]["size"]:
            raise ValueError(f"Unexpected size for {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != files[name]["sha256"]:
                raise ValueError(f"Unexpected SHA-256 for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    verify(args.directory, json.loads(args.receipt.read_bytes()), args.revision)
    print(f"Verified {REPOSITORY} at {args.revision}")
