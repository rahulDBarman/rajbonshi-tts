"""Local Bengali-script Rajbonshi / Rangpuri Text-to-Speech using Meta MMS-TTS (rkt).

Usage:
    python speak.py "আপনার রাজবংশী বাক্য এটে লিখুন।"
    python speak.py --file input.txt --out out.wav --speed 0.95
"""

from __future__ import annotations

import argparse
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav
import torch
from transformers import AutoTokenizer, VitsModel

MODEL_ID = "facebook/mms-tts-rkt"

# Characters verified to exist in facebook/mms-tts-rkt/vocab.json
# Note: Precomposed nukta letters (ড়, ঢ়, য়) are decomposed to base + nukta (়).
PRECOMPOSED_TO_DECOMPOSED = {
    "\u09dc": "\u09a1\u09bc",  # ড় -> ড + ়
    "\u09dd": "\u09a2\u09bc",  # ঢ় -> ঢ + ়
    "\u09df": "\u09af\u09bc",  # য় -> য + ়
    "ঊ": "উ",  # 'ঊ' is absent from mms-tts-rkt vocab
}


def normalize_bengali_for_mms(text: str, vocab: dict[str, int]) -> str:
    """Normalize Bengali-script text to match mms-tts-rkt's character vocabulary."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in PRECOMPOSED_TO_DECOMPOSED.items():
        text = text.replace(src, dst)

    # Convert common dash/quote variants to supported forms
    text = text.replace("–", "—").replace("’", "'").replace("‘", "'")
    text = text.replace(",", " ")

    # Keep only characters present in the tokenizer vocab
    cleaned = "".join(ch if ch in vocab else " " for ch in text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_sentences(text: str) -> list[str]:
    """Split input into sentences so long paragraphs get natural pauses."""
    parts = re.split(r"[।?!;\n]+", text)
    return [p.strip() for p in parts if p.strip()]


_MODEL_CACHE: dict[str, tuple[AutoTokenizer, VitsModel]] = {}


def load_model(model_id: str = MODEL_ID) -> tuple[AutoTokenizer, VitsModel]:
    """Load and cache tokenizer + VITS model in memory for fast repeat synthesis."""
    if model_id not in _MODEL_CACHE:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = VitsModel.from_pretrained(model_id)
        model.eval()
        _MODEL_CACHE[model_id] = (tokenizer, model)
    return _MODEL_CACHE[model_id]


def find_unsupported_chars(text: str, vocab: dict[str, int]) -> list[str]:
    """Return unique non-punctuation characters absent from the tokenizer vocab."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in PRECOMPOSED_TO_DECOMPOSED.items():
        text = text.replace(src, dst)
    text = text.replace("–", "—").replace("’", "'").replace("‘", "'")
    ignored = set(" \t\r\n।?!;,.:\"'()[]{}")
    missing: list[str] = []
    for ch in text:
        if ch not in vocab and ch not in ignored and ch not in missing:
            missing.append(ch)
    return missing


def synthesize(
    text: str,
    model_id: str = MODEL_ID,
    speed: float = 1.0,
    seed: int = 42,
    pause_seconds: float = 0.28,
) -> tuple[int, np.ndarray]:
    """Generate a mono float32 waveform for Bengali-script text."""
    tokenizer, model = load_model(model_id)

    # Adjust speaking rate (higher speaking_rate = faster speech in VITS)
    model.speaking_rate = float(speed)

    vocab = tokenizer.get_vocab()
    sr = model.config.sampling_rate
    pause = np.zeros(int(sr * pause_seconds), dtype=np.float32)

    chunks: list[np.ndarray] = []
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("Input text is empty.")

    torch.manual_seed(seed)
    for idx, sent in enumerate(sentences):
        norm = normalize_bengali_for_mms(sent, vocab)
        if not norm:
            continue
        inputs = tokenizer(norm, return_tensors="pt")
        with torch.no_grad():
            audio = model(**inputs).waveform.squeeze().cpu().numpy().astype(np.float32)
        chunks.append(audio)
        if idx < len(sentences) - 1:
            chunks.append(pause)

    if not chunks:
        raise ValueError(
            "No supported Bengali-script characters found in input text. "
            "Note: digits must be written out as words (e.g. 'দশ' instead of '১০')."
        )

    full_audio = np.concatenate(chunks)
    peak = float(np.max(np.abs(full_audio)))
    if peak > 0.99:
        full_audio = full_audio * (0.98 / peak)
    return sr, full_audio


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthesize Rajbonshi / Rangpuri speech (Bengali script) locally."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("text", nargs="?", help="Bengali-script text to speak")
    group.add_argument("--file", type=Path, help="Path to UTF-8 text file to speak")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("rajbonshi_out.wav"),
        help="Output WAV file path (default: rajbonshi_out.wav)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speaking rate multiplier (default: 1.0; e.g. 0.9 slower, 1.1 faster)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible output (default: 42)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_ID,
        help=f"Hugging Face model ID (default: {MODEL_ID})",
    )
    args = parser.parse_args()

    text = args.file.read_text(encoding="utf-8") if args.file else args.text
    if not text or not text.strip():
        raise SystemExit("Please provide non-empty Bengali-script text.")

    start = time.perf_counter()
    sr, waveform = synthesize(text, model_id=args.model, speed=args.speed, seed=args.seed)
    elapsed = time.perf_counter() - start

    audio_int16 = np.clip(waveform * 32767.0, -32768, 32767).astype(np.int16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wav.write(str(args.out), sr, audio_int16)

    duration = len(audio_int16) / sr
    print(f"Saved: {args.out.resolve()}")
    print(f"Audio duration: {duration:.2f}s | Sample rate: {sr} Hz | Elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
