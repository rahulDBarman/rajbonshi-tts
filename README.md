# Rajbonshi / Rangpuri TTS (Bengali Script)

Local, offline **Text-to-Speech** studio for **Rajbonshi / Rangpuri** in **Bengali script**, powered by Meta's open-source [`facebook/mms-tts-rkt`](https://huggingface.co/facebook/mms-tts-rkt) (~139 MB) VITS model.

- Runs **fast on CPU** (no GPU required for inference)
- Includes a **zero-dependency local web UI** (uses Python's built-in `http.server`)
- Keeps the model **preloaded in memory** for faster-than-real-time repeat synthesis
- Automatically normalizes Bengali Unicode (`ড়`, `ঢ়`, `য়`, `ঊ` → `উ`, sentence pauses) to match `mms-tts-rkt`'s character vocabulary

> **Why `mms-tts-rkt` instead of `mms-tts-rjs`?**  
> On Hugging Face, `facebook/mms-tts-rkt` (Rangpuri) uses **Bengali script**, whereas `facebook/mms-tts-rjs` (Rajbanshi) uses **Devanagari script**.

## Requirements

- Python 3.10+
- Git (to clone the repository)
- ~500 MB free disk space for dependencies + cached model (~139 MB)
- Optional: `ffmpeg` (only needed for `prepare_dataset.py`)

## How to Install

### 1. Clone the repository

```bash
git clone https://github.com/rahulDBarman/rajbonshi-tts.git
cd rajbonshi-tts
```

### 2. Create a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. First run (downloads model automatically)

```bash
python app.py
```

On the first run, `facebook/mms-tts-rkt` (~139 MB) is downloaded from Hugging Face and cached locally. After that, it works offline on CPU.

> **Windows tips:**
> - If you see a Hugging Face `symlinks` warning on Windows, it is harmless and safe to ignore.
> - Optional FFmpeg install (only if using `prepare_dataset.py`): `winget install Gyan.FFmpeg`
> - If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## 1. Local Web UI

```bash
python app.py
```

Opens **`http://127.0.0.1:7860`** in your browser with:
- Bengali-script input box, sample phrase chips, and `Ctrl + Enter` shortcut
- Model selector (`facebook/mms-tts-rkt` or `facebook/mms-tts-ben` to compare)
- Speed, sentence pause, and seed controls
- Warnings when unsupported characters (such as digits) are skipped
- Inline player, one-click `.wav` download, and session history

Options: `--port 7860`, `--no-browser`, `--no-preload`.

## 2. Command Line

```bash
python speak.py "হামার নাম রাজবংশী। তুমি কেমন আছেন?"
python speak.py "আপনার বাক্য" --out hello.wav --speed 0.9
python speak.py --file script.txt --out story.wav
```

> **Note:** `facebook/mms-tts-rkt` has no digits (`0-9` / `০-৯`) or `ঊ` in its vocabulary. Write numbers as Bengali words (e.g., `দশ` instead of `১০`).

## 3. Fine-Tune Multi-Voice Zero-Shot Cloning (Google Colab T4)

Want multiple voice types (young woman, old man, narrator, etc.) from 5–15 second consenting reference clips? Open the ready-to-run **IndicF5** fine-tuning notebook directly in Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rahulDBarman/rajbonshi-tts/blob/main/colab/finetune_indicf5_rajbonshi.ipynb)

Notebook file: [`colab/finetune_indicf5_rajbonshi.ipynb`](colab/finetune_indicf5_rajbonshi.ipynb) (runs on a free T4 GPU, saves checkpoints to Google Drive, and includes a zero-shot test cell before fine-tuning).

## 4. Free Public Datasets

Free ($0) Hugging Face datasets with Rajbanshi speech (free account + accepting gated terms required):
- **`ARTPARK-IISc/Vaani-transcription-part`** — verified Rajbanshi audio + transcripts (~14 min in baseline releases; adult male & female, ages 20–70)
- **`shiprocket-ai/vaani-non-null`** — cleaned Vaani subset organized by language
- **`kapturecx/bolAIndia`** — growing Indian speech corpus that includes Rajbanshi entries

*(Commercial alternative: **Rangpuri 10 Hours TTS** on Mozilla Data Collective is not free / requires a paid license.)*

Convert a downloaded TSV + audio directory into LJSpeech format (`wavs/` + `metadata.csv`):

```bash
python prepare_dataset.py \
  --input-tsv path/to/transcripts.tsv \
  --audio-dir path/to/clips \
  --file-col path \
  --text-col sentence \
  --sr 16000 \
  --out-dir dataset_ljspeech
```

Use `--sr 16000` for fine-tuning `mms-tts-rkt`, or `--sr 22050` for **Piper TTS** (`.onnx` offline voice).
