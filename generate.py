"""
Command-line generation.
"""

from __future__ import annotations

import argparse
import sys

from generator import LyricGenerator


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Generate original lyrics from a theme")
    parser.add_argument("theme", nargs="?", default="la nuit")
    parser.add_argument("--max-new-chars", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    gen = LyricGenerator()
    print(gen.generate(args.theme, args.max_new_chars, args.temperature, args.top_k))


if __name__ == "__main__":
    main()
