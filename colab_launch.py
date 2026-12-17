"""One-command launcher for running RADIN Demo on Google Colab Pro (NVIDIA GPU)."""

from __future__ import annotations

import os
import subprocess
import time


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    # Ensure GPU mode unless explicitly overridden
    os.environ.setdefault("RADIN_LIGHT_MODE", "0")

    print("🚀 Starting RADIN FastAPI server on port", port)
    server_proc = subprocess.Popen(
        ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    time.sleep(3)

    ngrok_token = os.getenv("NGROK_AUTHTOKEN")
    try:
        from pyngrok import ngrok  # type: ignore

        if ngrok_token:
            ngrok.set_auth_token(ngrok_token)
        tunnel = ngrok.connect(port, bind_tls=True)
        print(f"✅ Public RADIN Demo URL: {tunnel.public_url}")
        print(f"📘 OpenAPI Docs (Hamanandjoo API): {tunnel.public_url}/docs")
    except Exception as exc:
        print(f"⚠️ pyngrok unavailable or failed ({exc}).")
        print("💡 You can expose port 8000 using cloudflared:")
        print(f"   !npx localtunnel --port {port}  OR  cloudflared tunnel --url http://localhost:{port}")

    try:
        server_proc.wait()
    except KeyboardInterrupt:
        server_proc.terminate()


if __name__ == "__main__":
    main()
