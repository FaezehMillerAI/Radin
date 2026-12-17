"""Entrypoint for free Hugging Face Spaces (Gradio SDK) running RADIN FastAPI."""

from __future__ import annotations

import os
import uvicorn

os.environ.setdefault("RADIN_LIGHT_MODE", "1")

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
