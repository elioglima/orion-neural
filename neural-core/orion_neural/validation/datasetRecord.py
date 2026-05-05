from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class DatasetRecord:
    input: str
    output: str
    source: Optional[str] = None
    approved: Optional[bool] = None
    tags: Optional[Tuple[str, ...]] = None
    language: Optional[str] = None


_ALLOWED_KEYS = frozenset(
    {"input", "output", "source", "approved", "tags", "language"}
)


def parseDatasetRecord(raw: Mapping[str, Any]) -> DatasetRecord:
    unknown = set(raw.keys()) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f"Unknown fields: {sorted(unknown)}")

    if "input" not in raw or "output" not in raw:
        raise ValueError("Missing required fields: input, output")

    input_text = raw["input"]
    output_text = raw["output"]
    if not isinstance(input_text, str) or not isinstance(output_text, str):
        raise ValueError("Fields input and output must be strings")
    if len(input_text.strip()) == 0 or len(output_text.strip()) == 0:
        raise ValueError("Fields input and output must be non-empty")

    source = raw.get("source", None)
    if source is not None and not isinstance(source, str):
        raise ValueError("Field source must be a string when present")

    approved = raw.get("approved", None)
    if approved is not None and not isinstance(approved, bool):
        raise ValueError("Field approved must be a boolean when present")

    tags_raw = raw.get("tags", None)
    tags: Optional[Tuple[str, ...]] = None
    if tags_raw is not None:
        if not isinstance(tags_raw, list):
            raise ValueError("Field tags must be a list of strings when present")
        for item in tags_raw:
            if not isinstance(item, str):
                raise ValueError("Field tags must contain only strings")
        tags = tuple(tags_raw)

    language = raw.get("language", None)
    if language is not None:
        if not isinstance(language, str):
            raise ValueError("Field language must be a string when present")
        if len(language) < 2:
            raise ValueError("Field language must have at least 2 characters")

    return DatasetRecord(
        input=input_text,
        output=output_text,
        source=source,
        approved=approved,
        tags=tags,
        language=language,
    )
