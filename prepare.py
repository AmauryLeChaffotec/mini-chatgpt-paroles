"""
Prepare the local lyrics corpus for a tiny character-level GPT.

Input:
    jul/*.md

Output:
    data/processed/train.bin
    data/processed/val.bin
    data/processed/meta.json
    data/processed/source_lines.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CORPUS_DIR = PROJECT_DIR / "jul"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def clean_markdown(text: str) -> str:
    """Keep the lyric body and remove scraper metadata."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    after_separator = False

    for raw_line in text.split("\n"):
        line = raw_line.strip()

        if line == "---":
            after_separator = True
            continue

        if not after_separator:
            continue

        if not line:
            lines.append("")
            continue

        if line.startswith("**Artiste") or line.startswith("**Source"):
            continue

        # Remove common markdown decoration while keeping the lyric text.
        line = re.sub(r"^\s{0,3}#+\s*", "", line)
        line = line.replace("**", "").replace("__", "")
        line = re.sub(r"\s+", " ", line).strip()
        lines.append(line)

    # Collapse very large blank areas.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def title_from_path(path: Path) -> str:
    words = path.stem.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", words).strip().title()


def build_document(title: str, lyrics: str) -> str:
    return (
        "<|song|>\n"
        f"Theme: {title}\n"
        "Paroles originales:\n"
        f"{lyrics}\n"
        "<|end|>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local lyrics corpus")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.08)
    args = parser.parse_args()

    corpus_dir = args.corpus_dir.resolve()
    if not corpus_dir.exists():
        raise SystemExit(f"Corpus folder not found: {corpus_dir}")

    files = sorted(corpus_dir.glob("*.md"))
    if not files:
        raise SystemExit(f"No .md files found in: {corpus_dir}")

    documents: list[str] = []
    source_lines: set[str] = set()
    total_chars = 0

    for path in files:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        lyrics = clean_markdown(raw)
        if len(lyrics) < 100:
            continue

        title = title_from_path(path)
        documents.append(build_document(title, lyrics))
        total_chars += len(lyrics)

        for line in lyrics.splitlines():
            line = re.sub(r"\s+", " ", line).strip().lower()
            if len(line) >= 24:
                source_lines.add(line)

    if not documents:
        raise SystemExit("No usable lyric documents after cleaning.")

    text = "\n".join(documents)
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    ids = np.array([stoi[ch] for ch in text], dtype=np.uint16)
    split = int(len(ids) * (1.0 - args.val_ratio))
    train_ids = ids[:split]
    val_ids = ids[split:]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(PROCESSED_DIR / "train.bin")
    val_ids.tofile(PROCESSED_DIR / "val.bin")

    meta = {
        "vocab_size": len(chars),
        "chars": chars,
        "stoi": stoi,
        "itos": {str(k): v for k, v in itos.items()},
        "num_files": len(files),
        "num_documents": len(documents),
        "total_lyric_chars": total_chars,
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "source": str(corpus_dir),
    }
    (PROCESSED_DIR / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (PROCESSED_DIR / "source_lines.json").write_text(
        json.dumps(sorted(source_lines), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Corpus: {corpus_dir}")
    print(f"Files found: {len(files)}")
    print(f"Documents kept: {len(documents)}")
    print(f"Characters in cleaned lyrics: {total_chars:,}")
    print(f"Vocab size: {len(chars)}")
    print(f"Train tokens: {len(train_ids):,}")
    print(f"Val tokens: {len(val_ids):,}")
    print(f"Output: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
