# ClipsAI integration

Bread's clip detection is ClipsAI's speech pipeline. Nothing else selects
candidates: there is no audio-peak detector, no visual frame-difference detector,
no lexical TextTiling imitation, no signal-fusion ranking and no AI re-ranking.

## What runs

```
recording ──ffmpeg──▶ 16 kHz mono WAV ──Faster-Whisper──▶ word timestamps
        ──Transcription (char/word/sentence)──▶ ClipFinder(TextTiling, sentence embeddings)
        ──Clip[]──▶ Bread candidates ──▶ editor / export / Postiz
```

| Stage | Implementation | File |
| --- | --- | --- |
| Audio extraction | FFmpeg → temporary 16 kHz mono PCM | `worker/bread_worker/speech.py` |
| Transcription | Faster-Whisper, VAD filter, word timestamps | `worker/bread_worker/speech.py` |
| Transcription model | ClipsAI `Transcription` | `worker/bread_worker/clipsai/transcribe/` |
| Walker | `build_char_info` / `build_transcription` | `worker/bread_worker/clipsai_adapter.py` |
| Topic boundaries | ClipsAI `TextTiler` (TextTiling over embeddings) | `worker/bread_worker/clipsai/clip/texttiler.py` |
| Clip selection | ClipsAI `ClipFinder.find_clips` | `worker/bread_worker/clipsai/clip/clipfinder.py` |
| Embeddings | ClipsAI `TextEmbedder` + SentenceTransformer | `worker/bread_worker/clipsai/clip/text_embedder.py` |
| Candidate contract | Word-aligned boundaries, speech score, evidence | `worker/bread_worker/analysis.py` |
| Orchestration | stages, cancellation, progress, notices | `worker/bread_worker/pipeline.py` |

Provenance and the exact list of modifications to upstream files are in
`worker/bread_worker/clipsai/UPSTREAM.md`.

## Licensing audit

ClipsAI is MIT (`Copyright (c) 2023 Clips AI, Inc.`); the license text ships at
`worker/bread_worker/clipsai/LICENSE.txt`. The vendored files are copied from
<https://github.com/ClipsAI/clipsai> (main, package version 0.2.1).

Runtime dependencies of the integrated path:

| Package | License | Used for |
| --- | --- | --- |
| clipsai (vendored subset) | MIT | TextTiling clip finding, transcription model |
| sentence-transformers | Apache-2.0 | sentence embeddings |
| transformers | Apache-2.0 | model loading |
| tokenizers | Apache-2.0 | tokenizer runtime |
| safetensors | Apache-2.0 | weight format |
| huggingface-hub | Apache-2.0 | local model loading |
| torch | BSD-3-Clause | tensor math/device selection |
| numpy | BSD-3-Clause | signal smoothing, arrays |
| nltk | Apache-2.0 | punkt sentence tokenizer |
| faster-whisper | MIT | ASR |
| ctranslate2 | MIT | ASR runtime |
| PyAV (`av`) | BSD-3-Clause | audio decoding inside Faster-Whisper |
| onnxruntime | MIT | Silero VAD inside Faster-Whisper |
| scipy / scikit-learn / joblib | BSD-3-Clause | pulled in by sentence-transformers |
| psutil | BSD-3-Clause | memory statistics only |

Models:

| Model | Size | License | Bundled |
| --- | --- | --- | --- |
| `all-MiniLM-L6-v2` (default) | 87.6 MB | Apache-2.0 | yes, `.models/text-embedding/` |
| `all-roberta-large-v1` (ClipsAI default, optional) | ~1.4 GB | MIT | no |
| `faster-whisper-base.en` | 140.9 MB | MIT (Systran model) | yes, `.models/faster-whisper-base.en/` |
| NLTK `punkt` + `punkt_tab` (English) | 0.66 MB | Apache-2.0 | yes, `worker/nltk_data/` |

No AGPL, SSPL or other copyleft dependency was introduced. The removed AI
provider stack (Gemini/Groq/OpenAI-compatible) is no longer part of Bread.

## Components adapted, not integrated unchanged

1. **WhisperX is not installed.** ClipsAI's `Transcriber` wraps WhisperX, which
   pins `torch`/`torchaudio` and pulls `pyannote.audio`; it is not published as a
   pinned wheel that installs cleanly on Windows + Python 3.12, and its diarization
   models are gated behind a Hugging Face token. Bread therefore drives
   **Faster-Whisper**, the ASR engine WhisperX itself wraps, and converts its
   word timestamps into ClipsAI's `Transcription`. This is documented as an
   adapter, not as ClipsAI's `Transcriber` class.
2. **Diarization is not available.** ClipsAI's `diarize/` needs `pyannote.audio`
   plus gated weights (~1 GB) and a user token. `ClipFinder` does not use speaker
   labels, so Bread omits diarization rather than fake it.
3. **`all-roberta-large-v1` is opt-in.** Upstream hard-codes it. Bread defaults to
   `all-MiniLM-L6-v2` for the 4 GB VRAM target and keeps upstream's model as a
   configuration option (`clipsai.model`).

## Hardware and measurements

Machine: RTX 3050 Ti Laptop (4 GB), i7-12700H, 16 GB RAM, Windows, Python 3.12.16.

Measured on 2026-11-23 with `faster-whisper-base.en`, CPU int8, beam 1, VAD on,
and `all-MiniLM-L6-v2` on CPU:

| Measurement | Result |
| --- | --- |
| 33.0 s speech, transcription | 2.37 s (13.9× realtime) |
| ASR peak RSS after transcription | 365 MB |
| Embedding model load | 2.78 s |
| ClipsAI TextTiling (8 sentences) | 0.03 s |
| Peak RSS after embeddings | 526 MB |
| Sentence embedding throughput | ~3–8 ms/sentence (CPU) |

The installed PyTorch in this environment is a **CPU build** (`2.15.0+cpu`,
`torch.cuda.is_available() == False`). ctranslate2 still reports a CUDA device,
but `cublas64_12.dll` is missing, so CUDA inference fails at the first encode.
Bread attempts CUDA, detects the runtime failure, retries the same transcription
on CPU (int8) and reports the fallback in the analysis notices and metadata.

To use the GPU: install a CUDA 12 build of PyTorch and CUDA 12 cuBLAS/cuDNN 9
runtimes, then set `transcription.device` to `cuda`. Nothing else changes.

## From ClipsAI clips to Bread candidates

`ClipFinder.find_clips` returns overlapping clips from several tiling rounds,
including — for any recording shorter than the configured maximum — a clip that
spans the whole recording. `analysis.build_candidates` keeps the topic-level
result deterministic and honest:

1. The whole-recording placeholder is dropped when ClipsAI also produced narrower
   clips; it is kept only when it is the only clip (a short recording without a
topic boundary).
2. A clip that merely merges finer clips is dropped: if at least two narrower
   clips lie inside it and their union covers ≥70% of its span, it is a coarser
   tiling round, not its own topic.
3. Edges snap to the nearest word boundary within 1.5 s; clips shorter than
   `boundaries.min_clip_ms` or longer than `max_clip_ms` are rejected.
4. Segments with less than 10% speech coverage are not proposed.
5. Clips overlapping more than 50% are reduced to the higher-scoring one, and the
   list is capped at `clipsai.max_candidates` (12).

On a 94 s recording with three spoken topics this yields **4 candidates**
(6–40 s, 37–57 s, 53–72 s, 67–93 s) from ClipsAI's 6 raw clips, instead of one
whole-recording clip.

## What ClipsAI can and cannot find

ClipsAI segments **speech by topic**. It does not understand gameplay: goals,
kills, headshots, clutches or explosions are invisible to it. A silent gameplay
recording yields no candidates, and Bread says so instead of inventing them. The
candidate contract keeps `start_char`/`end_char`, sentence counts, speech coverage
and the transcript excerpt so a future visual-understanding engine can be fused
without changing storage.

## Configuration (`worker/config.json`)

```json
{
  "analysis_version": "0.5.0-clipsai",
  "clipsai": {
    "min_clip_seconds": 15, "max_clip_seconds": 300,
    "cutoff_policy": "high", "embedding_aggregation_pool_method": "max",
    "smoothing_width": 3, "window_compare_pool_method": "mean",
    "model": "sentence-transformers/all-MiniLM-L6-v2", "device": "auto",
    "max_candidates": 12, "min_speech_coverage": 0.1
  },
  "transcription": {
    "model": "base.en", "device": "auto", "compute_type": "auto",
    "beam_size": 1, "language": null
  },
  "boundaries": {"snap_to_words": true, "min_clip_ms": 8000, "max_clip_ms": 120000}
}
```

Environment overrides: `BREAD_WHISPER_MODEL`, `BREAD_MODELS_DIR`,
`BREAD_EMBEDDING_MODEL`, `BREAD_NLTK_DATA`, `BREAD_TRANSCRIPT_CACHE`,
`BREAD_FORCE_CPU`.

## Tests

`npm run test:worker` runs the suite (103 tests). ClipsAI-specific coverage:

- `worker/tests/test_clipsai_engine.py` — transcription contract, sentence
  segmentation, topic-boundary detection, duration limits, word-aligned
  boundaries, deterministic output, no-speech filtering, long transcripts.
- `worker/tests/test_speech.py` — real FFmpeg extraction, real Whisper
  transcription of synthesized speech, noise, long recording, cache reuse,
  cancellation, device fallback, missing/broken model errors.
- `worker/tests/test_pipeline.py` — the worker process end to end (candidates,
  rendered MP4s, cancellation, no-audio, silent audio, missing model).
- `worker/tests/test_legacy_removed.py` — removed modules/config/signals cannot
  come back.
- `worker/tests/test_database_schema.py` — migration 7 and legacy marking.

Speech fixtures are Windows SAPI renderings, not fabricated transcripts.
