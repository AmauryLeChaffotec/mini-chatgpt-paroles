"""
Load a checkpoint and generate original lyrics from a theme.
"""

from __future__ import annotations

import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

import torch

from model import GPT, GPTConfig


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CKPT = PROJECT_DIR / "checkpoints" / "latest" / "ckpt.pt"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


FALLBACK_WORDS = [
    "la nuit", "la route", "les rêves", "la famille", "la ville",
    "le coeur", "la pluie", "les amis", "le soleil", "la scène",
]


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().lower()


def load_source_lines() -> list[str]:
    path = PROCESSED_DIR / "source_lines.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def line_is_too_close(line: str, source_lines: list[str]) -> bool:
    norm = normalize_line(line)
    if len(norm) < 24:
        return False
    if norm in source_lines:
        return True
    for source in source_lines:
        if abs(len(source) - len(norm)) > 20:
            continue
        if SequenceMatcher(None, norm, source).ratio() >= 0.92:
            return True
    return False


def filter_copied_lines(text: str, source_lines: list[str]) -> str:
    safe_lines = []
    for line in text.splitlines():
        if line_is_too_close(line, source_lines):
            continue
        safe_lines.append(line)
    return "\n".join(safe_lines).strip()


def build_prompt(theme: str) -> str:
    theme = re.sub(r"\s+", " ", theme).strip()
    if not theme:
        theme = "la nuit"
    return (
        "<|song|>\n"
        f"Theme: {theme}\n"
        "Paroles originales:\n"
    )


class LyricGenerator:
    def __init__(self, ckpt_path: Path = DEFAULT_CKPT, device: str = "auto"):
        self.ckpt_path = ckpt_path
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto"
            else device
        )
        self.source_lines = load_source_lines()
        self.model: GPT | None = None
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        self.ready = False
        self.status = "No checkpoint loaded."
        self._load()

    def _load(self) -> None:
        if not self.ckpt_path.exists():
            self.status = f"Checkpoint not found: {self.ckpt_path}"
            return

        ckpt = torch.load(self.ckpt_path, map_location=self.device)
        config = GPTConfig(**ckpt["model_config"])
        model = GPT(config)
        model.load_state_dict(ckpt["model"])
        model.to(self.device)
        model.eval()

        meta = ckpt["meta"]
        self.stoi = meta["stoi"]
        self.itos = {int(k): v for k, v in meta["itos"].items()}
        self.model = model
        self.ready = True
        self.status = f"Loaded checkpoint: {self.ckpt_path}"

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def fallback(self, theme: str, lines: int = 16) -> str:
        rng = random.Random(theme.lower())
        safe_theme = re.sub(r"\s+", " ", theme).strip() or "la nuit"
        out = []
        for i in range(lines):
            a = rng.choice(FALLBACK_WORDS)
            b = rng.choice(FALLBACK_WORDS)
            if i % 4 == 0:
                out.append(f"Refrain, je pense à {safe_theme}, j'avance malgré {a}")
            else:
                out.append(f"J'écris dans {a}, le regard vers {b}")
        return "\n".join(out)

    @torch.no_grad()
    def generate(
        self,
        theme: str,
        max_new_chars: int = 1200,
        temperature: float = 0.85,
        top_k: int = 40,
    ) -> str:
        if self.model is None:
            return self.fallback(theme)

        prompt = build_prompt(theme)
        ids = self.encode(prompt)
        if not ids:
            return self.fallback(theme)

        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        y = self.model.generate(
            x,
            max_new_tokens=max_new_chars,
            temperature=temperature,
            top_k=top_k,
        )[0].tolist()

        text = self.decode(y)
        generated = text[len(prompt):]
        generated = generated.split("<|end|>", 1)[0].strip()
        generated = filter_copied_lines(generated, self.source_lines)
        return generated or self.fallback(theme)
