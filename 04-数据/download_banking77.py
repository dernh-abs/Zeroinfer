"""Download and convert the official PolyAI Banking77 CSV files to ZeroInfer JSONL."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BASE = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{REVISION}/banking_data"


def convert(split: str, output: Path) -> int:
    with urlopen(f"{BASE}/{split}.csv", timeout=60) as response:
        content = response.read().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))
    if not {"text", "category"}.issubset(reader.fieldnames or []):
        raise ValueError(f"Unexpected {split}.csv fields: {reader.fieldnames}")
    rows = list(reader)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(rows, 1):
            f.write(json.dumps({"id": f"{split}-{i}", "text": row["text"], "label": row["category"]}, ensure_ascii=False) + "\n")
    return len(rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent / "banking77"
    for split in ("train", "test"):
        count = convert(split, root / f"{split}.jsonl")
        print(f"{split}: {count} rows -> {root / f'{split}.jsonl'}")
