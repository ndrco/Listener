"""Download or verify the pinned Listener ASR snapshot without loading it."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.config import cfg, load
from core.gigaam_snapshot import MODEL_REVISION, prepare_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only check local files")
    parser.add_argument("--path", type=Path, help="Override audio.stt.model_path")
    args = parser.parse_args()
    load()
    directory = args.path or Path(cfg.audio.stt.model_path)
    try:
        path = prepare_snapshot(directory, download=not args.check)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"GigaAM {MODEL_REVISION} verified in {path}")


if __name__ == "__main__":
    main()
