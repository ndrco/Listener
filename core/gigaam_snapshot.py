"""Integrity checks and explicit provisioning for the GigaAM RNN-T snapshot."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


MODEL_REVISION = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
MODEL_URL = f"https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/resolve/{MODEL_REVISION}"
DEFAULT_MODEL_PATH = "models/gigaam-multilingual-v2"
# Pin code, config, weights, tokenizers and the VAD assets resolved by from_pretrained.
SHA256 = {
    "config.json": "a5d0b02874ba2956558a43a230b74faa71ae4dc491c26b68caf4f6c3cc862dda",
    "modeling_gigaam.py": "8d3f50834b60fe515d02232345314df083f9527910fb6e45fb5c4bd0f089c7a1",
    "raw_tokenizer.model": "c51fe228b747218891e3facdaeda12957065f4238452c377f38f76d3c2d4c423",
    "e2e_tokenizer.model": "3b049685e51a893350452f31613b47f4bd7640857f53facdf32266de82df3c0a",
    "vad_config.json": "a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141",
    "vad.safetensors": "fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692",
    "model.safetensors": "1ea6b24faa308791b02e6916450a63b2a2ff401a7d890e08deaf34fc2acfe869",
}


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"GigaAM SHA-256 mismatch for {path} (expected revision {MODEL_REVISION})")


def prepare_snapshot(directory: Path, *, download: bool = False) -> Path:
    """Never execute, trust or overwrite an unverified local model."""
    directory = directory.expanduser().resolve()
    missing = [name for name in SHA256 if not (directory / name).is_file()]
    if missing and not download:
        raise FileNotFoundError(
            f"GigaAM snapshot incomplete in {directory}: {', '.join(missing)}. "
            "Run python -m utils.gigaam_model to download the pinned revision."
        )
    for name, digest in SHA256.items():
        path = directory / name
        if name not in missing:
            _verify(path, digest)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        # Keep a partial download out of the model directory's public filenames.
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            temp = Path(staging) / name
            with urlopen(f"{MODEL_URL}/{name}", timeout=120) as source, temp.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            _verify(temp, digest)
            path.hardlink_to(temp)
    return directory
