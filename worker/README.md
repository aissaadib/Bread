# Python worker

`clipper_worker.py` is launched by the Rust host with a media path, job identifier, and the exact JSON analysis configuration stored in SQLite. Events are one JSON object per stdout line and always contain `job_id` and `type`. Progress, stage, candidate, completion, cancellation, and structured error events are supported. Worker diagnostics are written to stderr.

The host keeps the worker's stdin open as its control channel. A matching `{"command":"cancel","job_id":"…"}` request sets a cancellation token; the worker terminates the active FFmpeg process and reports a cancelled terminal event. Closing the host pipe also asks the worker to stop.

Pipeline modules are independent of Tauri:

- `bread_worker/media.py`: validates local sources and probes streams.
- `bread_worker/audio.py`: streamed PCM features and adaptive local anomaly detection, with optional Silero speech intervals.
- `bread_worker/video.py`: bounded low-resolution grayscale frame-difference analysis.
- `bread_worker/transcription.py`: optional local-only Faster-Whisper transcription.
- `bread_worker/ranking.py`: transparent signal fusion, timestamp boundaries, and deduplication.
- `bread_worker/pipeline.py`: stages these components and emits protocol events.
- `bread_worker/ai.py`: optional AI layer's pure logic - window planning over local candidates, the assessment prompt and JSON schema, strict validation of model replies, the shared normalized result, evidence fusion and AI titles. No network access, fully unit-tested.
- `bread_worker/evidence.py`: builds the timestamped text-assisted evidence package (transcript cues, detector events, candidate metadata) and its prompt, which states that the model cannot see or hear the recording.
- `bread_worker/frames.py`: extracts a bounded number of timestamped JPEG frames per window for image-capable providers.
- `bread_worker/gemini.py`: the Google Gemini Developer API client (resumable Files API upload, `generateContent` with a response schema, model discovery, bounded retries with backoff, 429/quota handling, remote file deletion). The transport is injectable, so tests never touch the network. The API key is sent only in the `x-goog-api-key` header, never in a URL.
- `bread_worker/providers/base.py`: the provider contract shared by every adapter - capabilities, input modes, normalized errors, retry/error classification and requirement that a mode be declared before it is used.
- `bread_worker/providers/gemini_adapter.py`, `groq.py`, `openai_compat.py`: the three adapters. Gemini keeps native video; Groq adds its documented GPT-OSS text models and `qwen/qwen3.8-27b` vision model (three images per request); the OpenAI-compatible adapter serves custom endpoints with Chat Completions (or the compatible Responses API) and optional model discovery.
- `ai_worker.py`: the AI analysis process. Launched by the host only when the user enabled AI analysis; it reads the API key from the first stdin line, prepares the declared input (segment, sampled frames or text evidence), validates the normalized reply, and reports JSONL events. `--probe text|image|video` and `--models` are the capability tests and discovery entry points. Every failure is contained so the local job is unaffected.
- `config.json`: shared, versioned detector parameters plus the `ai` defaults (model, window budget, sampling, retry and fusion weights). Rust stores the same bytes in each job record and passes it to the worker.

Core operation requires Python's standard library plus FFmpeg/FFprobe. Optional model packages are listed in `requirements-optional.txt`; the app never downloads models. For CPU-only Faster-Whisper, set `BREAD_WHISPER_MODEL` to a local model directory.
