from __future__ import annotations

from pathlib import Path


def resolvePath(repo_root: Path, relative: str) -> Path:
    return (repo_root / relative).resolve()


def findRepoRoot(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        marker = candidate / "storage" / "configs" / "modelConfigV1.json"
        if marker.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate repo root (missing storage/configs/modelConfigV1.json)"
    )
