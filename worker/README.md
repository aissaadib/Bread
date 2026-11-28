# Python worker

`clipper_worker.py` is launched by the Rust host with a media path, job
identifier, and the analysis configuration stored in SQLite. Events are one JSON
object per stdout line and always contain `job_id` and `type`. Progress, stage,
candidate, completion, cancellation and structured error events are supported.
Worker diagnostics go to stderr.

The host keeps the worker's stdin open as its control channel. A matching
`{"command":"cancel","job_id":"…"}` request raises a cancellation token; closing
the pipe also asks the worker to stop.

## Analysis pipeline

Candidate selection is **ClipsAI** (`bread_worker/clipsai/`, MIT, vendored — see
`UPSTREAM.md`). There is no other detector and no fallback ranking.

- `bread_worker/media.py`: validates local sources and probes streams.
- `bread_worker/speech.py`: FFmpeg audio extraction, local Faster-Whisper
  transcription with word timestamps, transcript cache, CPU/CUDA selection with a
  reported CPU fallback, cancellation, model load/unload.
- `bread_worker/clipsai_adapter.py`: converts Whisper words into ClipsAI's
  `Transcription` (char/word/sentence timings).
- `bread_worker/embeddings.py`: resolves the local SentenceTransformer model and
  torch device; never downloads anything.
- `bread_worker/analysis.py`: runs `ClipFinder.find_clips`, then turns ClipsAI
  clips into Bread candidates (word-aligned boundaries, speech score, evidence,
  transcript excerpt, de-duplication).
- `bread_worker/pipeline.py`: stages the pipeline and emits protocol events.
- `bread_worker/clips.py`, `titles.py`: render preview MP4s and derive titles
  from the selected transcript.
- `bread_worker/export.py`, `captions.py`, `framing.py`: the short-form export
  worker's rendering, burned-in captions from real word timestamps, and framing.
- `bread_worker/download.py`, `postiz.py`: URL import and publication helpers.
- `config.json`: shared, versioned ClipsAI/transcription/boundary settings. Rust
  stores the same bytes in each job record and passes them to the worker.

Dependencies are in `requirements-optional.txt`. Models are never downloaded by
Bread: `faster-whisper-base.en` and `all-MiniLM-L6-v2` ship in `.models/`, and
NLTK `punkt` ships in `worker/nltk_data/`. `BREAD_WHISPER_MODEL`,
`BREAD_MODELS_DIR` and `BREAD_EMBEDDING_MODEL` override their locations.

See `../docs/CLIPSAI.md` for licensing, model sizes and measured performance.
