# Vendored ClipsAI

This directory contains the ClipsAI clip-finding pipeline, copied from
<https://github.com/ClipsAI/clipsai> at commit `main` (package version 0.2.1,
inspected 2026-11-23). ClipsAI is MIT licensed; see `LICENSE` in this folder.

Bread uses these upstream components as its authoritative speech-based clip
engine:

| Bread file | Upstream file |
| --- | --- |
| `clip/clip.py` | `clipsai/clip/clip.py` |
| `clip/clipfinder.py` | `clipsai/clip/clipfinder.py` |
| `clip/texttiler.py` | `clipsai/clip/texttiler.py` |
| `clip/text_embedder.py` | `clipsai/clip/text_embedder.py` |
| `clip/exceptions.py` | `clipsai/clip/exceptions.py` |
| `transcribe/transcription.py` | `clipsai/transcribe/transcription.py` |
| `transcribe/transcription_element.py` | `clipsai/transcribe/transcription_element.py` |
| `transcribe/exceptions.py` | `clipsai/transcribe/exceptions.py` |
| `utils/*.py` | `clipsai/utils/*.py` (subset required by the clip engine) |

## Documented modifications

1. **`clip/texttiler.py`** — the unused `FileSystemManager` import and instance
   are removed. Upstream's `filesys` package imports `python-magic`, `mediapipe`
   and `pyannote`, none of which the TextTiling algorithm uses. The algorithm is
   unchanged.
2. **`clip/text_embedder.py`** — the sentence-transformer model and PyTorch
   device are constructor arguments instead of a hard-coded
   `SentenceTransformer("all-roberta-large-v1")`. The upstream model name is
   still the default, and encoding/pooling behaviour is unchanged.
3. **`clip/clipfinder.py`** — the `TextEmbedder` can be injected so Bread can
   load one model per job, choose a device, and report loading errors. The
   `final_clips=[]` mutable default argument (which leaked clips between calls
   in one process) is replaced with `None`. `find_clips` returns early for an
   empty transcript instead of raising inside PyTorch. The TextTiling rounds,
   duplicate rule and length filters are unchanged.
4. **`transcribe/transcription.py`** — `nltk.download("punkt")` at import time is
   removed; Bread ships the NLTK `punkt`/`punkt_tab` data and registers it
   instead (no network at runtime). `JSONFile`/`FileSystemManager` storage
   support is removed because Bread always constructs the transcription from a
   dictionary. Sentence, word and character derivation is unchanged.
5. **`utils/pytorch.py`** — `mem_stats` reports CUDA memory through
   `torch.cuda.mem_get_info` instead of the optional `pynvml` package; every
   other helper is unchanged.

Docstrings are shortened in places to keep the vendored tree readable; the
executable logic is the upstream logic unless listed above.

## Not vendored

ClipsAI's `transcribe/transcriber.py` (WhisperX), `diarize/` (pyannote) and
`resize/` (mediapipe/OpenCV) are not vendored. Bread's transcription adapter
(`bread_worker/speech.py`) uses Faster-Whisper, the engine WhisperX wraps, and
produces the same `Transcription` contract. See `docs/CLIPSAI.md` for the
measured reasons.
