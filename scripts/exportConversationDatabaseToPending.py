#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    db_path = root / "storage" / "database" / "conversationDatabase.json"
    out_path = root / "storage" / "datasets" / "pending" / "conversationDatabaseExport.jsonl"
    if not db_path.is_file():
        print(f"[export] Ficheiro inexistente: {db_path}", file=sys.stderr)
        sys.exit(1)
    raw = json.loads(db_path.read_text(encoding="utf-8"))
    entries = raw.get("entries", {})
    if not isinstance(entries, dict):
        print("[export] Campo entries inválido.", file=sys.stderr)
        sys.exit(1)
    rows: list[tuple[int, dict[str, str]]] = []
    for _h, payload in entries.items():
        if not isinstance(payload, dict):
            continue
        inp = payload.get("input")
        out = payload.get("output")
        if not isinstance(inp, str) or not isinstance(out, str):
            continue
        if not inp.strip() or not out.strip():
            continue
        ts = payload.get("firstSeenAtUnix", 0)
        try:
            ts_i = int(ts)
        except (TypeError, ValueError):
            ts_i = 0
        rows.append((ts_i, {"input": inp.strip(), "output": out.strip()}))
    rows.sort(key=lambda x: (x[0], x[1]["input"][:80]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for _, obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"[export] wrote={out_path} lines={len(rows)}")


if __name__ == "__main__":
    main()
