from __future__ import annotations

import json
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def final_val_loss(metrics_path: Path) -> float | None:
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    losses = data.get("valLoss")
    if not isinstance(losses, list) or not losses:
        return None
    last = losses[-1]
    return float(last) if isinstance(last, (int, float)) else None


def main() -> None:
    training = repo_root() / "storage" / "models" / "training"
    best_dir: Path | None = None
    best_loss = float("inf")
    for run_dir in sorted(training.glob("run_*")):
        if not run_dir.is_dir():
            continue
        ckpt = run_dir / "checkpoint.pt"
        metrics = run_dir / "metrics.json"
        if not ckpt.is_file() or not metrics.is_file():
            continue
        loss = final_val_loss(metrics)
        if loss is None:
            continue
        better = False
        if best_dir is None:
            better = True
        elif loss < best_loss:
            better = True
        elif loss == best_loss and run_dir.name > best_dir.name:
            better = True
        if better:
            best_loss = loss
            best_dir = run_dir
    if best_dir is None:
        sys.stderr.write("Nenhuma run com metrics.json e checkpoint.pt encontrada.\n")
        sys.exit(1)
    print(best_dir.resolve(), end="")


if __name__ == "__main__":
    main()
