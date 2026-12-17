"""Environment configuration. Secrets come only from the environment or ``.env`` (never committed)."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT: Final = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # Gemini: an AI Studio key, or Vertex AI via Application Default Credentials.
    gemini_api_key: str = ""
    google_cloud_project: str = ""
    google_cloud_location: str = "global"

    baseline_model: str = "gemini-3.5-flash-lite"  # the model the agent uses today
    teacher_model: str = "gemini-3.8-flash"  # labels and filters synthetic data
    writer_model: str = "gemini-3.8-flash"  # writes synthetic messages
    teacher_thinking: str = "medium"
    teacher_timeout_s: float = 90.0  # thinking models are slow; a timeout is retried, never a rejection

    # Any OpenAI-compatible endpoint: vLLM in production, Ollama / llama.cpp for local checks.
    student_base_url: str = "http://localhost:8000/v1"
    student_model: str = "distill-student"
    student_api_key: str = ""

    catalog_path: Path = ROOT / "config" / "catalog.yaml"
    pricing_path: Path = ROOT / "config" / "pricing.yaml"
    gold_dir: Path = ROOT / "data" / "gold"
    results_dir: Path = ROOT / "results"
    synth_dir: Path = ROOT / "data" / "synth"
