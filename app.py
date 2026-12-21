"""Local web UI server for Bengali-script Rajbonshi / Rangpuri TTS.

Runs with Python's standard library (zero extra web dependencies) and keeps the
VITS model loaded in memory so each synthesis request is fast.

Usage:
    python app.py
    python app.py --port 7860 --no-browser
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav

import speak

WEB_DIR = Path(__file__).parent / "web"
ALLOWED_MODELS = {
    "facebook/mms-tts-rkt": "Rajbonshi / Rangpuri (mms-tts-rkt)",
    "facebook/mms-tts-ben": "Standard Bengali (mms-tts-ben)",
}
MAX_TEXT_LENGTH = 2000
_SYNTH_LOCK = threading.Lock()


def waveform_to_wav_bytes(sr: int, waveform: np.ndarray) -> bytes:
    audio_int16 = np.clip(waveform * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wav.write(buf, sr, audio_int16)
    return buf.getvalue()


class TTSHandler(BaseHTTPRequestHandler):
    server_version = "RajbonshiTTS/1.0"

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            index_path = WEB_DIR / "index.html"
            if not index_path.exists():
                self._send_json({"error": "web/index.html not found"}, HTTPStatus.NOT_FOUND)
                return
            html = index_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/health":
            self._send_json(
                {
                    "status": "ok",
                    "loaded_models": list(speak._MODEL_CACHE.keys()),
                    "available_models": ALLOWED_MODELS,
                    "default_model": speak.MODEL_ID,
                }
            )
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/synthesize":
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
            return

        if length <= 0 or length > 64_000:
            self._send_json({"error": "Request body must be between 1 and 64000 bytes"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return

        text = str(data.get("text", "")).strip()
        if not text:
            self._send_json({"error": "Please enter some Bengali-script text."}, HTTPStatus.BAD_REQUEST)
            return
        if len(text) > MAX_TEXT_LENGTH:
            self._send_json(
                {"error": f"Text is too long (max {MAX_TEXT_LENGTH} characters)."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        model_id = str(data.get("model", speak.MODEL_ID))
        if model_id not in ALLOWED_MODELS:
            self._send_json({"error": "Unsupported model selected."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            speed = max(0.5, min(1.8, float(data.get("speed", 1.0))))
            pause = max(0.0, min(1.5, float(data.get("pause", 0.28))))
            seed = int(data.get("seed", 42))
        except (TypeError, ValueError):
            self._send_json({"error": "Invalid speed, pause, or seed value."}, HTTPStatus.BAD_REQUEST)
            return

        try:
            with _SYNTH_LOCK:
                start = time.perf_counter()
                tokenizer, _ = speak.load_model(model_id)
                skipped = speak.find_unsupported_chars(text, tokenizer.get_vocab())
                sr, waveform = speak.synthesize(
                    text,
                    model_id=model_id,
                    speed=speed,
                    seed=seed,
                    pause_seconds=pause,
                )
                elapsed = time.perf_counter() - start
                wav_bytes = waveform_to_wav_bytes(sr, waveform)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            self._send_json({"error": f"Synthesis failed: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        duration = len(waveform) / sr
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Audio-Duration", f"{duration:.2f}")
        self.send_header("X-Elapsed-Sec", f"{elapsed:.2f}")
        self.send_header("X-Sample-Rate", str(sr))
        self.send_header(
            "X-Skipped-Chars",
            urllib.parse.quote("".join(skipped), safe=""),
        )
        self.end_headers()
        self.wfile.write(wav_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local Rajbonshi TTS web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser")
    parser.add_argument("--no-preload", action="store_true", help="Load the model lazily on first request")
    args = parser.parse_args()

    if not args.no_preload:
        print(f"Preloading {speak.MODEL_ID} into memory...")
        t0 = time.perf_counter()
        speak.load_model(speak.MODEL_ID)
        print(f"Model ready in {time.perf_counter() - t0:.2f}s")

    url = f"http://{args.host}:{args.port}"
    server = ThreadingHTTPServer((args.host, args.port), TTSHandler)
    print(f"Rajbonshi TTS Web UI running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
