"""Configuration and calibrated thresholds for the RADIN demo system."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _detect_cuda() -> bool:
    """Safely detect whether CUDA GPU acceleration is available."""
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:
        return False


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"


@dataclass
class Settings:
    """Runtime settings controllable via environment variables."""

    light_mode: bool = field(default_factory=lambda: _init_light_mode())
    observer_model: str = field(
        default_factory=lambda: os.getenv("RADIN_OBSERVER_MODEL", "Qwen/Qwen2.5-1.5B")
    )
    performer_model: str = field(
        default_factory=lambda: os.getenv(
            "RADIN_PERFORMER_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"
        )
    )
    embed_model: str = field(
        default_factory=lambda: os.getenv(
            "RADIN_EMBED_MODEL", "sentence-transformers/LaBSE"
        )
    )
    citation_timeout: float = field(
        default_factory=lambda: float(os.getenv("RADIN_CITATION_TIMEOUT", "6.0"))
    )
    contact_email: str = field(
        default_factory=lambda: os.getenv("RADIN_CONTACT_EMAIL", "radin-demo@irandoc.ac.ir")
    )
    enable_live_citations: bool = field(
        default_factory=lambda: os.getenv("RADIN_LIVE_CITATIONS", "1") != "0"
    )
    max_tokens_per_paragraph: int = 384

    # Calibrated layer weights for risk fusion (sum = 1.0 when citations present)
    weight_statistical: float = 0.34
    weight_stylometry: float = 0.22
    weight_crosslingual: float = 0.22
    weight_citation: float = 0.22

    # 3-tier verdict thresholds
    low_risk_max: float = 31.0
    medium_risk_max: float = 64.0


def _init_light_mode() -> bool:
    env_val = os.getenv("RADIN_LIGHT_MODE")
    if env_val is not None:
        return env_val.strip() in {"1", "true", "True", "yes"}
    return not _detect_cuda()


settings = Settings()
