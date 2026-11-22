"""Evaluate local highlight detection against a labelled recording.

This is a measurement tool, not a second pipeline. It calls the same modules
Bread's AI worker calls — ``ai.plan_windows``, ``frames.extract_frames``,
``ai.build_frame_prompt``, ``ai.parse_assessment``, ``ai.normalized_result``,
``ai.merge_candidates`` — so the numbers describe the shipped code path.

Usage:
  python worker/evaluate_local_highlights.py \\
      --source C:/videos/gameplay.mp4 \\
      --labels .runtime/local-ai-eval/ground-truth.json \\
      --model qwen2.5vl:3b \\
      --out .runtime/local-ai-eval/result.json

Labels are supplied by a human who watched the recording:

  {"tolerance_seconds": 3.0,
   "highlights": [{"start_ms": 18200, "peak_ms": 20000, "end_ms": 21600,
                   "category": "goal", "note": "goal explosion"}],
   "boring": [{"start_ms": 8000, "end_ms": 17000}]}

Nothing here invents a detection, a timestamp or a resource figure. If the
model is unavailable the run fails loudly with its error.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "worker"))

from bread_worker import ai, media  # noqa: E402
from bread_worker.frames import extract_frames  # noqa: E402
from bread_worker.providers.base import ProviderProfile  # noqa: E402
from bread_worker.providers.ollama import DEFAULT_BASE_URL, OllamaAdapter  # noqa: E402


# --------------------------------------------------------------- resources
class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _current_process() -> int:
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    return kernel32.GetCurrentProcess()


def peak_rss_mb() -> float | None:
    """Peak working set of this process, in MiB (Windows)."""
    try:
        kernel32 = ctypes.windll.kernel32
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        query = getattr(kernel32, "K32GetProcessMemoryInfo", None) \
            or ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Counters), ctypes.c_ulong]
        query.restype = ctypes.c_int
        if not query(ctypes.c_void_p(_current_process()), ctypes.byref(counters),
                     counters.cb):
            return None
        return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)
    except (AttributeError, OSError):
        return None


def process_cpu_seconds() -> float | None:
    """Total CPU time (user + kernel) of this process, in seconds."""
    try:
        class FILETIME(ctypes.Structure):
            _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

        creation, exit_, kernel, user = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        kernel32 = ctypes.windll.kernel32
        kernel32.GetProcessTimes.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME),
            ctypes.POINTER(FILETIME), ctypes.POINTER(FILETIME),
        ]
        kernel32.GetProcessTimes.restype = ctypes.c_int
        if not kernel32.GetProcessTimes(
            ctypes.c_void_p(_current_process()), ctypes.byref(creation),
            ctypes.byref(exit_), ctypes.byref(kernel), ctypes.byref(user),
        ):
            return None
        as_int = lambda ft: (ft.high << 32) | ft.low  # noqa: E731
        return (as_int(kernel) + as_int(user)) / 10_000_000
    except (AttributeError, OSError):
        return None


class OllamaMemorySampler(threading.Thread):
    """Polls the model server's working set.

    Ollama loads the model into ``llama-server``, a child process, so matching
    only ``ollama*`` reports a few megabytes of idle supervisor.
    """

    QUERY = ("Get-Process | Where-Object {$_.ProcessName -match 'ollama|llama'} | "
             "ForEach-Object { \"$($_.ProcessName) $($_.WorkingSet64)\" }")

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[float] = []
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                output = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", self.QUERY],
                    capture_output=True, text=True, timeout=15, check=False,
                )
                total = 0
                for line in output.stdout.splitlines():
                    parts = line.split()
                    if len(parts) < 2 or not parts[1].isdigit():
                        continue
                    total += int(parts[1])
                if total:
                    self.samples.append(round(total / (1024 * 1024), 1))
            except (OSError, subprocess.SubprocessError):
                return
            self.stop.wait(1.0)


class VramSampler(threading.Thread):
    """Polls nvidia-smi while inference runs; None when no GPU tool is present."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: list[int] = []
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                output = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                for line in output.stdout.splitlines():
                    if line.strip().isdigit():
                        self.samples.append(int(line.strip()))
            except (OSError, subprocess.SubprocessError):
                return
            self.stop.wait(0.5)


# ---------------------------------------------------------------- activity
def scene_activity(source: str) -> list[dict[str, Any]]:
    """Visual activity candidates from ffmpeg scene-change scores.

    Bread's local detector scores visual activity and audio onsets; this uses
    the same evidence family (a frame-to-frame change metric) so the planner is
    fed realistic candidates rather than a hand-written list.
    """
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-i", source,
        "-vf", "select='gt(scene,0.25)',showinfo", "-an", "-f", "null", "-",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600,
                            check=False)
    stamps = [float(match) for match in re.findall(r"pts_time:([0-9.]+)", result.stderr)]
    clusters: list[list[float]] = []
    for stamp in sorted(stamps):
        if clusters and stamp - clusters[-1][-1] <= 2.0:
            clusters[-1].append(stamp)
        else:
            clusters.append([stamp])
    candidates: list[dict[str, Any]] = []
    for index, cluster in enumerate(clusters, start=1):
        peak = cluster[len(cluster) // 2]
        score = int(min(95, 52 + 7 * len(cluster)))
        candidates.append({
            "id": index,
            "start_ms": int(max(0.0, peak - 3.0) * 1000),
            "peak_ms": int(peak * 1000),
            "end_ms": int((peak + 4.0) * 1000),
            "score": score,
            "signals": ["visual_activity"],
            "explanation": "scene change activity",
        })
    return candidates


# -------------------------------------------------------------- evaluation
def overlaps(peak_ms: int, start_ms: int, end_ms: int, tolerance_ms: int) -> bool:
    return start_ms - tolerance_ms <= peak_ms <= end_ms + tolerance_ms


def evaluate(labels: dict[str, Any], detections: list[dict[str, Any]],
             tolerance_ms: int) -> dict[str, Any]:
    """Greedy one-to-one matching, highest-confidence detection first."""
    truth = labels.get("highlights") or []
    matched_truth: set[int] = set()
    matched_detections: set[int] = set()
    pairs: list[dict[str, Any]] = []

    ordered = sorted(range(len(detections)),
                     key=lambda index: -(detections[index].get("combinedScore") or 0))
    for index in ordered:
        detection = detections[index]
        peak = detection["peakMs"]
        best = None
        for position, label in enumerate(truth):
            if position in matched_truth:
                continue
            if overlaps(peak, label["start_ms"], label["end_ms"], tolerance_ms):
                distance = abs(peak - label["peak_ms"])
                if best is None or distance < best[1]:
                    best = (position, distance)
        if best is None:
            continue
        matched_truth.add(best[0])
        matched_detections.add(index)
        pairs.append({
            "labelPeakMs": truth[best[0]]["peak_ms"],
            "detectedPeakMs": peak,
            "errorMs": peak - truth[best[0]]["peak_ms"],
            "category": truth[best[0]].get("category"),
            "detectedCategory": detection.get("eventType"),
            "combinedScore": detection.get("combinedScore"),
        })

    true_positives = len(pairs)
    false_positives = len(detections) - true_positives
    misses = len(truth) - true_positives
    precision = true_positives / len(detections) if detections else 0.0
    recall = true_positives / len(truth) if truth else 0.0
    errors = [abs(pair["errorMs"]) for pair in pairs]

    boring = labels.get("boring") or []
    boring_hits = []
    for detection in detections:
        for window in boring:
            if window["start_ms"] <= detection["peakMs"] <= window["end_ms"]:
                boring_hits.append({
                    "peakMs": detection["peakMs"], "boringWindow": window,
                    "category": detection.get("eventType"),
                })

    return {
        "labelledHighlights": len(truth),
        "detections": len(detections),
        "truePositives": true_positives,
        "falsePositives": false_positives,
        "missedHighlights": misses,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "pairs": pairs,
        "meanAbsoluteTimestampErrorMs": (round(statistics.mean(errors)) if errors else None),
        "maxAbsoluteTimestampErrorMs": (max(errors) if errors else None),
        "boringSelections": boring_hits,
        "toleranceMs": tolerance_ms,
    }


def run(args: argparse.Namespace) -> int:
    source = str(Path(args.source).resolve())
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    tolerance_ms = int(float(labels.get("tolerance_seconds", 3.0)) * 1000)
    options = ai.settings({
        "max_windows": args.max_windows,
        "frames_per_window": args.frames_per_window,
        "max_clips": args.max_clips,
        "max_clip_seconds": args.max_clip_seconds,
        "sensitivity": args.sensitivity,
        "game_category": args.game_category,
        "custom_instructions": args.instructions,
        "window_seconds": args.window_seconds,
        "pre_roll_seconds": args.pre_roll_seconds,
        "post_roll_seconds": args.post_roll_seconds,
        # Denser than the shipping default so a 37s recording gets real
        # coverage; the app default is one sample every 5 minutes.
        "sample_every_seconds": args.sample_every_seconds,
        "max_sample_windows": args.max_sample_windows,
    })

    info = media.inspect_media(source)
    duration_ms = int(round(info["duration_seconds"] * 1000))
    if duration_ms <= 0:
        raise SystemExit("The recording's duration could not be read.")

    profile = ProviderProfile.from_dict({
        "id": "local-eval", "name": "Ollama (local)", "kind": "ollama",
        "baseUrl": args.base_url, "model": args.model,
        "protocol": "chat_completions",
        "capabilities": ["TEXT_INPUT", "IMAGE_INPUT", "STRUCTURED_JSON"],
        "maxImages": args.frames_per_window,
    })
    adapter = OllamaAdapter(profile, "")
    metadata = adapter.model_metadata()
    if not metadata["vision_tower"]:
        raise SystemExit(
            f"'{args.model}' reports no vision tower; refusing to evaluate vision "
            "detection with a text-only model."
        )

    candidates = scene_activity(source)
    windows = ai.plan_windows(candidates, duration_ms, options)
    if not windows:
        raise SystemExit("No analysis windows were planned for this recording.")

    print(f"source      {source}")
    print(f"duration    {duration_ms / 1000:.1f}s")
    print(f"model       {args.model} ({metadata['family']} {metadata['parameters']}, "
          f"vision tower: {metadata['vision_tower']})")
    print(f"activity    {len(candidates)} candidate cluster(s) -> "
          f"{len(windows)} window(s)")

    peak_sampler = VramSampler()
    peak_sampler.start()
    server_sampler = OllamaMemorySampler()
    server_sampler.start()
    cpu_before = process_cpu_seconds()
    started = time.monotonic()

    items: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    highlights = 0
    try:
        for index, window in enumerate(windows):
            frames = extract_frames(source, info, window,
                                    int(options["frames_per_window"]),
                                    int(options["segment_max_width"]),
                                    peak_ms=window.get("peak_ms"))
            prompt = ai.build_frame_prompt(window, frames, [], options)
            window_started = time.monotonic()
            try:
                raw = adapter.assess_frames(frames, prompt)
            except Exception as error:  # noqa: BLE001 - reported, never hidden
                failures.append({"window": index, "code": getattr(error, "code", "error"),
                                 "message": str(error)[:300]})
                print(f"  window {index + 1}: FAILED {error}")
                continue
            elapsed = time.monotonic() - window_started
            print(f"    raw: {raw[:400]}")
            try:
                assessment = ai.parse_assessment(raw, window, duration_ms=duration_ms,
                                                 options=options)
            except ai.AssessmentError as error:
                failures.append({"window": index, "code": error.code,
                                 "message": str(error)[:300], "raw": raw[:600]})
                print(f"  window {index + 1}: REJECTED {error.code}: {error}")
                continue
            item = ai.normalized_result(assessment, window, provider=profile.name,
                                        model=adapter.model, input_mode="sampled_frames")
            item["combinedScore"] = ai.fuse(int(window.get("local_score", 0)),
                                            assessment, options)
            item["local"] = True
            if item["isHighlight"] and not ai.clipped_event_allowed(assessment, options):
                item["isHighlight"] = False
                item["filtered"] = "excluded_event"
            item["clipAllowed"] = True
            if item["isHighlight"]:
                if highlights >= int(options["max_clips"]):
                    item["clipAllowed"] = False
                    item["filtered"] = "clip_limit"
                else:
                    highlights += 1
            item["inferenceMs"] = int(elapsed * 1000)
            items.append(item)
            print(f"  window {index + 1}/{len(windows)} "
                  f"{window['start_ms'] / 1000:6.1f}-{window['end_ms'] / 1000:6.1f}s "
                  f"highlight={item['isHighlight']} score={item['combinedScore']:3d} "
                  f"{item['eventType']:<18} {elapsed:5.1f}s  {item['reason'][:60]}")
    finally:
        wall = time.monotonic() - started
        peak_sampler.stop.set()
        peak_sampler.join(timeout=3)
        server_sampler.stop.set()
        server_sampler.join(timeout=3)

    cpu_after = process_cpu_seconds()
    kept, merged = ai.merge_candidates(
        [item for item in items if item.get("clipAllowed", True)]
    )
    detections = [item for item in kept if item.get("isHighlight")]
    metrics = evaluate(labels, detections, tolerance_ms)

    inference_times = [item["inferenceMs"] for item in items]
    resources = {
        "wallSeconds": round(wall, 1),
        "inferenceSecondsTotal": round(sum(inference_times) / 1000.0, 1),
        "inferenceMsPerWindow": (round(statistics.mean(inference_times)) if inference_times
                                 else None),
        "peakProcessRamMb": peak_rss_mb(),
        "processCpuSeconds": (round(cpu_after - cpu_before, 1)
                              if cpu_before is not None and cpu_after is not None else None),
        "averageCpuCores": (round((cpu_after - cpu_before) / wall, 2)
                            if cpu_before is not None and cpu_after is not None and wall > 0
                            else None),
        "peakGpuMemoryMb": (max(peak_sampler.samples) if peak_sampler.samples else None),
        "gpuMemorySamples": len(peak_sampler.samples),
        "peakOllamaServerRamMb": (max(server_sampler.samples)
                                  if server_sampler.samples else None),
        "ollamaServerSamples": len(server_sampler.samples),
        "notes": (
            "peakProcessRamMb and processCpuSeconds cover this client process only; "
            "the model runs inside the Ollama server, whose working set is "
            "peakOllamaServerRamMb. GPU memory is the whole-device figure nvidia-smi "
            "reports, so it includes the desktop. No per-process GPU figure is available."
        ),
    }

    report = {
        "source": source,
        "durationMs": duration_ms,
        "model": args.model,
        "modelMetadata": metadata,
        "options": {key: options[key] for key in
                    ("max_windows", "frames_per_window", "max_clips",
                     "max_clip_seconds", "sensitivity", "game_category")},
        "windows": len(windows),
        "activityCandidates": len(candidates),
        "assessments": len(items),
        "mergedDuplicates": len(merged),
        "failures": failures,
        "detections": [
            {key: item.get(key) for key in
             ("peakMs", "clipStartMs", "clipEndMs", "eventType", "category",
              "confidence", "combinedScore", "reason", "windowStartMs", "windowEndMs")}
            for item in detections
        ],
        "allAssessments": [
            {key: item.get(key) for key in
             ("windowStartMs", "windowEndMs", "isHighlight", "eventType", "confidence",
              "peakMs", "clipStartMs", "clipEndMs", "mostlyMenu", "combinedScore",
              "reason", "inferenceMs", "filtered")}
            for item in items
        ],
        "metrics": metrics,
        "resources": resources,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- metrics ---")
    print(f"labelled highlights     {metrics['labelledHighlights']}")
    print(f"detections              {metrics['detections']}")
    print(f"true positives          {metrics['truePositives']}")
    print(f"false positives         {metrics['falsePositives']}")
    print(f"missed                  {metrics['missedHighlights']}")
    print(f"precision / recall      {metrics['precision']:.2f} / {metrics['recall']:.2f}")
    print(f"timestamp error (mean)  {metrics['meanAbsoluteTimestampErrorMs']} ms")
    print(f"boring-section hits     {len(metrics['boringSelections'])}")
    print(f"failures                {len(failures)}")
    print("\n--- resources ---")
    for key, value in resources.items():
        print(f"{key:24} {value}")
    print(f"\nreport written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--out", default=str(ROOT / ".runtime/local-ai-eval/result.json"))
    parser.add_argument("--max-windows", type=int, default=6)
    parser.add_argument("--frames-per-window", type=int, default=4)
    parser.add_argument("--max-clips", type=int, default=4)
    parser.add_argument("--max-clip-seconds", type=float, default=20)
    parser.add_argument("--sensitivity", type=int, default=1)
    parser.add_argument("--game-category", default="Rocket League")
    parser.add_argument("--instructions", default="")
    parser.add_argument("--sample-every-seconds", type=float, default=10)
    parser.add_argument("--max-sample-windows", type=int, default=3)
    parser.add_argument("--window-seconds", type=float, default=12)
    parser.add_argument("--pre-roll-seconds", type=float, default=4)
    parser.add_argument("--post-roll-seconds", type=float, default=6)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
