"""Settings, read from environment variables or a .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load variables from a .env file in the project folder
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-flash-latest"))
    temperature: float = field(default_factory=lambda: float(os.getenv("TEMPERATURE", "0.2")))
    whisper_size: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "small"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "3")))
    max_agent_steps: int = field(default_factory=lambda: int(os.getenv("MAX_AGENT_STEPS", "4")))
    faq_dir: Path = ROOT / "data" / "faqs"
    orders_file: Path = ROOT / "data" / "orders.json"
    runtime_dir: Path = ROOT / "runtime"
    chroma_dir: Path = ROOT / "runtime" / "chroma"
