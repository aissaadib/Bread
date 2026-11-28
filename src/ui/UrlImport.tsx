import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { AutoClip, AutoEvent, AutoResult } from "./types";

type Props = {
  disabled?: boolean;
  onBusyChange?: (busy: boolean) => void;
  onStudio: (result: AutoResult, clip: AutoClip) => void;
  onFinished: () => void;
};

type ExportEvent = {
  type: string;
  itemId?: string;
  outputPath?: string;
  message?: string;
  framingMode?: string;
  captionsRendered?: boolean;
  finalDurationMs?: number;
};

const STAGES: Array<{ key: string; label: string }> = [
  { key: "validating", label: "Validating link" },
  { key: "fetching_info", label: "Fetching video information" },
  { key: "downloading", label: "Downloading source" },
  { key: "transcribing", label: "Transcribing audio" },
  { key: "analyzing", label: "Analyzing content" },
  { key: "finding_clips", label: "Finding clips" },
  { key: "rendering", label: "Rendering clips" },
  { key: "saving", label: "Saving results" },
];

const MAX_BUFFERED_EVENTS = 500;

function friendlyError(reason: unknown): string {
  return typeof reason === "string" ? reason : "Something went wrong. Please try again.";
}

function formatTimestamp(milliseconds: number): string {
  const totalSeconds = Math.max(0, Math.floor(milliseconds / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function fileName(path: string | null): string {
  if (!path) return "not written";
  return path.split(/[\\/]/).pop() ?? path;
}

function formatSeconds(milliseconds: number): string {
  return `${(Math.max(0, milliseconds) / 1000).toFixed(1)} s`;
}

function framingLabel(clip: AutoClip): string {
  if (clip.framingMode === "face") return "Face framing";
  if (clip.framingMode === "center") return "Centre framing";
  return "Framing pending";
}

function countClips(clips: AutoClip[]) {
  return {
    created: clips.filter((clip) => clip.status === "completed").length,
    failed: clips.filter((clip) => clip.status !== "completed").length,
  };
}

export default function QuickClips({ disabled, onBusyChange, onStudio, onFinished }: Props) {
  const [url, setUrl] = useState("");
  const [rights, setRights] = useState(false);
  const [running, setRunning] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [stage, setStage] = useState("");
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("");
  const [title, setTitle] = useState("");
  const [counts, setCounts] = useState({ candidates: 0, rendered: 0, failed: 0 });
  const [result, setResult] = useState<AutoResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const pipelineRef = useRef<string | null>(null);
  const pendingRef = useRef<AutoEvent[]>([]);
  const applyRef = useRef<(event: AutoEvent) => void>(() => {});

  function applyEvent(payload: AutoEvent) {
    if (payload.title) setTitle(payload.title);
    setCounts((current) => ({
      candidates: payload.candidates ?? current.candidates,
      rendered: payload.rendered ?? current.rendered,
      failed: payload.failed ?? current.failed,
    }));
    switch (payload.type) {
      case "stage":
      case "counts":
      case "notice":
        if (payload.stage) setStage(payload.stage);
        if (payload.progress != null) setProgress(payload.progress);
        if (payload.message) setMessage(payload.message);
        return;
      case "completed": {
        pipelineRef.current = null;
        setRunning(false);
        setCancelling(false);
        setStage("completed");
        setProgress(100);
        if (payload.result) {
          setResult(payload.result);
          setCounts({
            candidates: payload.result.clips.length,
            rendered: payload.result.created,
            failed: payload.result.failed,
          });
          setTitle(payload.result.title);
          setMessage(payload.result.message);
          setUrl("");
        }
        onFinished();
        return;
      }
      case "cancelled":
        pipelineRef.current = null;
        setRunning(false);
        setCancelling(false);
        setStage("cancelled");
        setMessage(payload.message ?? "The job was cancelled.");
        onFinished();
        return;
      case "error":
        pipelineRef.current = null;
        setRunning(false);
        setCancelling(false);
        setStage("failed");
        setError(payload.message ?? "The job could not be completed.");
        onFinished();
        return;
      default:
        return;
    }
  }

  useEffect(() => {
    applyRef.current = applyEvent;
  });

  useEffect(() => {
    onBusyChange?.(running);
  }, [running, onBusyChange]);

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let disposed = false;
    void listen<AutoEvent>("auto-event", ({ payload }) => {
      if (!pipelineRef.current) {
        if (payload.pipelineId && pendingRef.current.length < MAX_BUFFERED_EVENTS) {
          pendingRef.current.push(payload);
        }
        return;
      }
      if (payload.pipelineId !== pipelineRef.current) return;
      applyRef.current(payload);
    }).then((stop) => {
      if (disposed) stop();
      else unlisten = stop;
    });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  // A retried clip is rendered by the existing export worker; mirror its
  // progress into the result list instead of re-running the whole pipeline.
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let disposed = false;
    void listen<ExportEvent>("export-event", ({ payload }) => {
      if (!payload.itemId) return;
      setResult((current) => {
        if (!current) return current;
        if (!current.clips.some((clip) => clip.exportId === payload.itemId)) return current;
        const clips = current.clips.map((clip) => {
          if (clip.exportId !== payload.itemId) return clip;
          switch (payload.type) {
            case "item_started":
            case "item_progress":
            case "item_stage":
              return { ...clip, status: "rendering", errorMessage: null };
            case "item_completed":
              return {
                ...clip,
                status: "completed",
                outputPath: payload.outputPath ?? clip.outputPath,
                framingMode: payload.framingMode ?? clip.framingMode,
                captionsRendered: payload.captionsRendered ?? clip.captionsRendered,
                finalDurationMs: payload.finalDurationMs ?? clip.finalDurationMs,
                errorMessage: null,
              };
            case "item_failed":
              return { ...clip, status: "failed", errorMessage: payload.message ?? "The clip could not be rendered." };
            case "item_cancelled":
              return { ...clip, status: "cancelled", errorMessage: "Rendering was cancelled." };
            default:
              return clip;
          }
        });
        return { ...current, clips, ...countClips(clips) };
      });
    }).then((stop) => {
      if (disposed) stop();
      else unlisten = stop;
    });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  async function start() {
    if (!url.trim() || running || !rights || disabled) return;
    setError(null);
    setResult(null);
    setStage("validating");
    setProgress(0);
    setMessage("Validating the link…");
    setCounts({ candidates: 0, rendered: 0, failed: 0 });
    setCancelling(false);
    setRunning(true);
    pendingRef.current = [];
    try {
      const started = await invoke<{ pipelineId: string }>("start_auto_clips", { url: url.trim() });
      pipelineRef.current = started.pipelineId;
      const buffered = pendingRef.current;
      pendingRef.current = [];
      for (const event of buffered) {
        if (pipelineRef.current !== started.pipelineId) break;
        if (event.pipelineId === started.pipelineId) applyRef.current(event);
      }
    } catch (reason) {
      setRunning(false);
      setStage("failed");
      setError(friendlyError(reason));
    }
  }

  async function cancel() {
    setCancelling(true);
    setMessage("Stopping safely…");
    try {
      await invoke("cancel_auto_clips");
    } catch (reason) {
      setError(friendlyError(reason));
      setCancelling(false);
    }
  }

  async function openFolder() {
    if (!result) return;
    try {
      await invoke("open_auto_folder", { pipelineId: result.pipelineId });
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }

  async function openClip(clip: AutoClip) {
    try {
      await invoke("open_short_export", { exportId: clip.exportId });
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }

  async function retryClip(clip: AutoClip) {
    setError(null);
    try {
      await invoke("retry_short_export", { exportId: clip.exportId });
      setResult((current) => {
        if (!current) return current;
        const clips = current.clips.map((item) =>
          item.exportId === clip.exportId ? { ...item, status: "queued", errorMessage: null } : item,
        );
        return { ...current, clips, ...countClips(clips) };
      });
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }

  const stageIndex = STAGES.findIndex((item) => item.key === stage);
  const active = running;
  const finished = !running && result;

  return (
    <section className="url-import quick-clips" aria-labelledby="quick-clips-title">
      <div className="section-heading">
        <div className="section-title-wrap">
          <span className="step-number">01</span>
          <div>
            <p className="eyebrow">PASTE A VIDEO LINK</p>
            <h2 id="quick-clips-title">Get clips in one click</h2>
          </div>
        </div>
        <span className="format-note">YOUTUBE · VIMEO · TWITCH · X</span>
      </div>
      <p className="url-import-note">
        Bread downloads the video with yt-dlp, transcribes it locally, finds speech-based topic
        moments with ClipsAI, keeps each one at 60 seconds or less, follows the visible face with
        Smart Reframe, burns in captions and renders a vertical MP4 in{" "}
        <code>Downloads/Bread Shorts/&lt;video title&gt;</code>. Nothing is uploaded and nothing is published.
      </p>

      <div className="url-import-row">
        <input
          type="url"
          className="url-input"
          value={url}
          placeholder="https://www.youtube.com/watch?v=…"
          aria-label="Video link"
          spellCheck={false}
          disabled={running || disabled}
          onChange={(event) => {
            setUrl(event.target.value);
            setError(null);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              event.preventDefault();
              void start();
            }
          }}
        />
        <button
          className="start-button"
          type="button"
          onClick={() => void start()}
          disabled={!url.trim() || !rights || running || disabled}
        >
          {running ? "Working…" : "Get clips"}
          <span aria-hidden="true">{running ? "···" : "↗"}</span>
        </button>
        {running && (
          <button className="cancel-button" type="button" onClick={() => void cancel()} disabled={cancelling}>
            {cancelling ? "Stopping…" : "Stop"}
          </button>
        )}
      </div>

      {!rights && !running && (
        <label className="url-rights">
          <input type="checkbox" checked={rights} onChange={() => setRights((value) => !value)} />
          <span>I have the right to download and reuse this video.</span>
        </label>
      )}

      {active && (
        <div className="auto-progress">
          <div className="auto-progress-head">
            <strong>{title || STAGES[Math.max(0, stageIndex)]?.label || "Working"}</strong>
            <span className="percent">{progress}%</span>
          </div>
          <div
            className="progress-track progress-active"
            role="progressbar"
            aria-label="Clip job progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progress}
          >
            <span style={{ width: `${Math.min(100, progress)}%` }} />
          </div>
          <ol className="auto-stage-list">
            {STAGES.map((item, index) => {
              const state = stageIndex < 0 ? "pending" : index < stageIndex ? "done" : index === stageIndex ? "current" : "pending";
              return (
                <li className={`auto-stage ${state}`} key={item.key}>
                  <span className="auto-stage-dot" aria-hidden="true" />
                  {item.label}
                </li>
              );
            })}
          </ol>
          <div className="auto-counts">
            <span>{counts.candidates} candidates found</span>
            <span>{counts.rendered} rendered</span>
            {counts.failed > 0 && <span className="auto-count-failed">{counts.failed} failed</span>}
          </div>
          <span className="auto-message">{message}</span>
        </div>
      )}

      {finished && result && (
        <div className="auto-result">
          <div className="auto-result-head">
            <div>
              <strong>{result.title}</strong>
              <span>
                {result.created} {result.created === 1 ? "clip" : "clips"} saved
                {result.failed > 0 ? ` · ${result.failed} failed` : ""}
              </span>
            </div>
            {result.outputDir && (
              <button className="ghost-button" type="button" onClick={() => void openFolder()}>
                Open folder
              </button>
            )}
          </div>
          {result.outputDir ? (
            <p className="folder-path" title={result.outputDir}>{result.outputDir}</p>
          ) : (
            <p className="inline-note">{result.message}</p>
          )}
          {!!result.clips.length && (
            <ul className="auto-clip-list">
              {result.clips.map((clip) => {
                const saved = clip.status === "completed" && clip.outputPath;
                return (
                  <li className={`auto-clip ${saved ? "is-saved" : "is-failed"}`} key={clip.exportId}>
                    <span className="auto-clip-file">{fileName(clip.outputPath)}</span>
                    <div className="auto-clip-info">
                      <span className="auto-clip-title">{clip.title}</span>
                      <span className="auto-clip-meta">
                        {formatSeconds(clip.finalDurationMs ?? clip.endMs - clip.startMs)} · {framingLabel(clip)}
                        {clip.captionsRendered ? " · Captions" : ""}
                        {clip.trimmedAtLimit ? " · Trimmed to 60 s" : ""}
                      </span>
                    </div>
                    <span className="auto-clip-time">
                      {formatTimestamp(clip.startMs)}–{formatTimestamp(clip.endMs)}
                    </span>
                    {saved ? (
                      <div className="auto-clip-actions">
                        <button className="text-button" type="button" onClick={() => void openClip(clip)}>
                          Play
                        </button>
                        <button className="text-button" type="button" onClick={() => onStudio(result, clip)}>
                          Edit in Studio
                        </button>
                      </div>
                    ) : (
                      <div className="auto-clip-actions">
                        <span className="auto-clip-error">{clip.errorMessage ?? clip.status}</span>
                        <button className="text-button" type="button" onClick={() => void retryClip(clip)}>
                          Retry
                        </button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
          {!!result.notes.length && (
            <ul className="notice-list">
              {result.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {!running && !result && message && !error && <p className="inline-note">{message}</p>}
      {error && <p className="error-message" role="alert">{error}</p>}
    </section>
  );
}
