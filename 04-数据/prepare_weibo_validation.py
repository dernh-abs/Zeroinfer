"""Create a leakage-aware development/blind-test split from the full Weibo CSV."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "weibo_senti_100k.csv"
PREVIOUS = ROOT / "weibo_senti.jsonl"
OUT = ROOT / "weibo_senti_validation"
LABEL_MAP = {"1": "正面", "0": "负面"}


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"https?://\S+|www\.\S+", "<url>", text)
    text = re.sub(r"@[\w\-]+", "<user>", text)
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    previous = set()
    for line in PREVIOUS.open(encoding="utf-8"):
        if line.strip():
            previous.add(canonical(json.loads(line)["text"]))

    unique: dict[str, dict] = {}
    conflicting: set[str] = set()
    removed_seen = 0
    removed_duplicate = 0
    with RAW.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row_no, row in enumerate(reader, 1):
            label = LABEL_MAP.get(str(row.get("label", "")).strip())
            text = (row.get("review") or "").strip()
            key = canonical(text)
            if not label or not key:
                continue
            if key in previous:
                removed_seen += 1
                continue
            if key in unique:
                removed_duplicate += 1
                if unique[key]["label"] != label:
                    conflicting.add(key)
                continue
            unique[key] = {"id": f"raw-{row_no}", "text": text, "label": label}

    for key in conflicting:
        unique.pop(key, None)
    rows = list(unique.values())
    labels = [row["label"] for row in rows]
    dev, blind = train_test_split(
        rows, test_size=0.20, random_state=20261209, stratify=labels
    )
    OUT.mkdir(parents=True, exist_ok=True)
    dev_path, blind_path = OUT / "dev.jsonl", OUT / "blind_test.jsonl"
    write_jsonl(dev_path, dev)
    write_jsonl(blind_path, blind)

    manifest = {
        "seed": 20261209,
        "raw_file": RAW.name,
        "raw_sha256": sha256(RAW),
        "previous_sample_excluded": PREVIOUS.name,
        "previous_unique_normalized_texts": len(previous),
        "removed_exact_or_normalized_matches_to_prior_sample": removed_seen,
        "removed_duplicate_rows_within_remaining_source": removed_duplicate,
        "removed_conflicting_duplicate_groups": len(conflicting),
        "dev_rows": len(dev),
        "blind_test_rows": len(blind),
        "dev_label_counts": dict(Counter(row["label"] for row in dev)),
        "blind_test_label_counts": dict(Counter(row["label"] for row in blind)),
        "dev_sha256": sha256(dev_path),
        "blind_test_sha256": sha256(blind_path),
        "note": "Only normalized exact duplicates were grouped. Near-duplicate semantic texts may remain.",
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
