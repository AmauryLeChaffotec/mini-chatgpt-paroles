"""
FastAPI app for the local mini lyric ChatGPT.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from generator import LyricGenerator


PROJECT_DIR = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_DIR / "static"

app = FastAPI(title="Mini ChatGPT Paroles", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

generator = LyricGenerator()


class GenerateRequest(BaseModel):
    theme: str = Field(default="la nuit", max_length=200)
    max_new_chars: int = Field(default=1200, ge=200, le=4000)
    temperature: float = Field(default=0.85, ge=0.2, le=1.5)
    top_k: int = Field(default=40, ge=0, le=200)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    return {
        "ready": generator.ready,
        "status": generator.status,
        "device": str(generator.device),
    }


@app.post("/api/generate")
def generate(req: GenerateRequest):
    text = generator.generate(
        theme=req.theme,
        max_new_chars=req.max_new_chars,
        temperature=req.temperature,
        top_k=req.top_k,
    )
    return {
        "theme": req.theme,
        "lyrics": text,
        "model_ready": generator.ready,
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

