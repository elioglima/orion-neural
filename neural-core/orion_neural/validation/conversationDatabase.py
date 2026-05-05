from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence, Tuple

from orion_neural.validation.datasetRecord import DatasetRecord
from orion_neural.validation.storagePaths import resolvePath

_DB_VERSION = 1
_DEFAULT_REL_DIR = "storage/database"
_DEFAULT_FILE = "conversationDatabase.json"


def defaultConversationDatabasePath(repo_root: Path) -> Path:
    return (resolvePath(repo_root, _DEFAULT_REL_DIR) / _DEFAULT_FILE).resolve()


def conversationPairFingerprint(message: str, response: str) -> str:
    a = message.strip()
    b = response.strip()
    payload = a.encode("utf-8") + b"\x00" + b.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _loadRaw(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"version": _DB_VERSION, "entries": {}}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("conversationDatabase: root must be an object")
    entries = raw.get("entries", {})
    if not isinstance(entries, dict):
        raise ValueError("conversationDatabase: entries must be an object")
    return {"version": int(raw.get("version", _DB_VERSION)), "entries": entries}


def _saveRaw(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def mergeRecordsIntoConversationDatabase(
    repo_root: Path,
    records: Sequence[DatasetRecord],
    db_path: Path | None = None,
) -> Tuple[List[DatasetRecord], Dict[str, int]]:
    path = db_path or defaultConversationDatabasePath(repo_root)
    now = int(time.time())
    blob = _loadRaw(path)
    entries: MutableMapping[str, Any] = blob["entries"]

    deduped: List[DatasetRecord] = []
    seen_run: set[str] = set()
    added_new = 0
    updated_existing = 0
    skipped_duplicate_in_batch = 0

    for rec in records:
        if not rec.input.strip() or not rec.output.strip():
            continue
        fp = conversationPairFingerprint(rec.input, rec.output)
        if fp in seen_run:
            skipped_duplicate_in_batch += 1
            if fp in entries:
                e = entries[fp]
                if isinstance(e, dict):
                    e["lastSeenAtUnix"] = now
                    e["seenCount"] = int(e.get("seenCount", 1)) + 1
                    updated_existing += 1
            continue
        seen_run.add(fp)

        if fp not in entries:
            entries[fp] = {
                "input": rec.input.strip(),
                "output": rec.output.strip(),
                "firstSeenAtUnix": now,
                "lastSeenAtUnix": now,
                "seenCount": 1,
            }
            added_new += 1
        else:
            e = entries[fp]
            if isinstance(e, dict):
                e["lastSeenAtUnix"] = now
                e["seenCount"] = int(e.get("seenCount", 1)) + 1
                updated_existing += 1

        deduped.append(rec)

    blob["version"] = _DB_VERSION
    blob["entries"] = dict(sorted(entries.items(), key=lambda kv: kv[0]))
    _saveRaw(path, blob)

    stats = {
        "path": str(path),
        "recordsIn": len(records),
        "recordsAfterDedupe": len(deduped),
        "skippedDuplicateInBatch": skipped_duplicate_in_batch,
        "newHashesStored": added_new,
        "existingHashesTouched": updated_existing,
        "totalHashesInStore": len(entries),
    }
    return deduped, stats
