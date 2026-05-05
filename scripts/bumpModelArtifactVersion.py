from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def apply_repo_dotenv(root: Path) -> None:
    path = root / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val


def neural_python(root: Path) -> Path:
    v = root / "neural-core" / "pyvenv" / "bin" / "python"
    return v if v.is_file() else Path(sys.executable)


def load_registry(path: Path) -> dict:
    if not path.is_file():
        return {"sequence": 0, "entries": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--print-version-id",
        action="store_true",
        help="If bump succeeds, print only the version id (e.g. v0001) to stdout; logs go to stderr.",
    )
    args = parser.parse_args()
    if os.environ.get("ORION_SKIP_VERSION_BUMP", "").strip() in ("1", "true", "yes"):
        return
    root = repo_root()
    apply_repo_dotenv(root)
    pointer = root / "storage" / "models" / "training" / ".last_run_dir.txt"
    if not pointer.is_file():
        print("[version] Sem .last_run_dir.txt; ignorando versão.", file=sys.stderr)
        sys.exit(0)
    run_dir = Path(pointer.read_text(encoding="utf-8").strip()).resolve()
    if not run_dir.is_dir() or not (run_dir / "checkpoint.pt").is_file():
        print(f"[version] Run inválida: {run_dir}", file=sys.stderr)
        sys.exit(1)

    versions_dir = root / "storage" / "models" / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    reg_path = versions_dir / "registry.json"
    reg = load_registry(reg_path)
    seq = int(reg.get("sequence", 0)) + 1
    label = f"v{seq:04d}"
    dest = versions_dir / label
    if dest.exists():
        print(f"[version] Pasta já existe: {dest}", file=sys.stderr)
        sys.exit(1)

    dest.mkdir(parents=True)
    for name in ("checkpoint.pt", "metrics.json", "modelConfigV1.snapshot.json", "vocabulary.json"):
        src = run_dir / name
        if src.is_file():
            shutil.copy2(src, dest / name)

    orion_out = dest / "model.orion"
    if os.environ.get("ORION_MODEL_AES_KEY", "").strip():
        subprocess.run(
            [
                str(neural_python(root)),
                "-m",
                "orion_neural.serialization.runExportOrion",
                "--checkpoint",
                str(run_dir / "checkpoint.pt"),
                "--output",
                str(orion_out),
            ],
            cwd=str(root / "neural-core"),
            check=True,
            stdout=sys.stderr,
        )
        print(f"[version] Exportado {orion_out}", file=sys.stderr)
    else:
        print(
            "[version] ORION_MODEL_AES_KEY não definida; sem model.orion nesta versão. "
            "Exporte manualmente ou repita o treino com a chave.",
            file=sys.stderr,
        )

    entry = {
        "id": label,
        "runDir": str(run_dir),
        "createdAtUnix": int(time.time()),
    }
    reg["sequence"] = seq
    reg.setdefault("entries", []).append(entry)
    save_registry(reg_path, reg)
    print(
        f"[version] Artefacto {label} em storage/models/versions/{label}/",
        file=sys.stderr,
    )
    print(
        f"[version] Ativar no runtime: npm run model:active -- {label}",
        file=sys.stderr,
    )
    if args.print_version_id:
        print(label)


if __name__ == "__main__":
    main()
