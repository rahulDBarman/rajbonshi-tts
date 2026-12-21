"""Prepare a public Bengali-script Rajbonshi / Rangpuri audio+transcript dataset
for TTS fine-tuning (LJSpeech format: wavs/<id>.wav + metadata.csv).

Requires `ffmpeg` on PATH (already installed on this machine).

Example:
    python prepare_dataset.py --input-tsv data/transcripts.tsv --audio-dir data/clips --out-dir dataset_ljspeech --sr 22050
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import unicodedata
from pathlib import Path

BENGALI_RE = re.compile(r"[\u0980-\u09FF]")


def clean_transcript(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def convert_audio(src: Path, dst: Path, sample_rate: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def get_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a public Rajbonshi/Rangpuri TSV+audio dataset to LJSpeech format."
    )
    parser.add_argument("--input-tsv", type=Path, required=True, help="TSV/CSV metadata file")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory containing source audio")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset_ljspeech"))
    parser.add_argument("--file-col", type=str, default="path", help="Column name for audio filename")
    parser.add_argument("--text-col", type=str, default="sentence", help="Column name for transcript")
    parser.add_argument("--sr", type=int, default=16000, help="Target sample rate (16000 for MMS, 22050 for Piper)")
    parser.add_argument("--min-sec", type=float, default=1.0)
    parser.add_argument("--max-sec", type=float, default=12.0)
    parser.add_argument("--limit", type=int, default=0, help="Optional max clips (0 = all)")
    args = parser.parse_args()

    wavs_dir = args.out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    delimiter = "\t" if args.input_tsv.suffix.lower() == ".tsv" else ","
    kept = 0
    skipped = 0
    total_sec = 0.0
    rows_out: list[tuple[str, str]] = []

    with args.input_tsv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            if args.limit and kept >= args.limit:
                break
            rel = (row.get(args.file_col) or "").strip()
            text = clean_transcript(row.get(args.text_col) or "")
            if not rel or not text or not BENGALI_RE.search(text):
                skipped += 1
                continue

            src = args.audio_dir / rel
            if not src.exists():
                skipped += 1
                continue

            try:
                dur = get_duration(src)
            except (subprocess.CalledProcessError, ValueError):
                skipped += 1
                continue

            if dur < args.min_sec or dur > args.max_sec:
                skipped += 1
                continue

            clip_id = f"utt_{kept + 1:05d}"
            dst = wavs_dir / f"{clip_id}.wav"
            convert_audio(src, dst, args.sr)
            rows_out.append((clip_id, text))
            kept += 1
            total_sec += dur

    meta_path = args.out_dir / "metadata.csv"
    with meta_path.open("w", encoding="utf-8", newline="") as f:
        for clip_id, text in rows_out:
            f.write(f"{clip_id}|{text}\n")

    print(f"Done! Kept: {kept} clips ({total_sec / 3600:.2f} hours) | Skipped: {skipped}")
    print(f"Metadata written to: {meta_path.resolve()}")


if __name__ == "__main__":
    main()
