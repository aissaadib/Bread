import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { DownloadEvent, MediaInfo, UrlProbe } from "./types";

type Props = {
  disabled?: boolean;
  onImported: (media: MediaInfo) => void;
};

function friendlyError(reason: unknown): string {
  return typeof reason === "string" ? reason : "Something went wrong. Please try again.";
}

function formatSize(bytes: number | null): string {
  if (!bytes) return "";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

const stageNames: Record<string, string> = {
  starting: "Starting the download",
  downloading: "Downloading the video",
  merging: "Combining video and audio",
  validating: "Checking the downloaded file",
};

export default function UrlImport({ disabled, onImported }: Props) {
  const [url, setUrl] = useState("");
  const [probe, setProbe] = useState<UrlProbe | null>(null);
  const [height, setHeight] = useState<number | null>(null);
  const [checking, setChecking] = useState(false);
  const [importing, setImporting] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState("");
  const [rights, setRights] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const jobRef = useRef<string | null>(null);

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let disposed = false;
    void listen<DownloadEvent>("download-event", ({ payload }) => {
      if (!jobRef.current || payload.job_id !== jobRef.current) return;
      if (payload.type === "progress" || payload.type === "stage") {
        setProgress(payload.progress ?? 0);
        setStage(payload.stage ?? "");
        return;
      }
      if (payload.type === "imported" && payload.media) {
        const media = payload.media;
        jobRef.current = null;
        setImporting(false);
        setProgress(100);
        setProbe(null);
        setUrl("");
        setRights(false);
        onImported(media);
        return;
      }
      if (payload.type === "error") {
        jobRef.current = null;
        setImporting(false);
        setError(payload.message ?? "The download could not be completed.");
      }
      if (payload.type === "cancelled") {
        jobRef.current = null;
        setImporting(false);
        setStage("Download cancelled");
      }
    }).then((stop) => {
      if (disposed) stop();
      else unlisten = stop;
    });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [onImported]);

  async function checkLink() {
    if (!url.trim() || checking || importing) return;
    setError(null);
    setProbe(null);
    setChecking(true);
    try {
      const result = await invoke<UrlProbe>("probe_media_url", { url: url.trim() });
      setProbe(result);
      setHeight(result.formats[0]?.height ?? null);
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setChecking(false);
    }
  }

  async function startImport() {
    if (!probe || importing || !rights) return;
    setError(null);
    setProgress(0);
    setStage("starting");
    setImporting(true);
    try {
      const result = await invoke<{ jobId: string }>("start_url_download", {
        request: { url: probe.url, height },
      });
      jobRef.current = result.jobId;
    } catch (reason) {
      setImporting(false);
      setError(friendlyError(reason));
    }
  }

  async function cancelImport() {
    if (!jobRef.current) return;
    try {
      await invoke("cancel_url_download", { jobId: jobRef.current });
      setStage("Stopping the download");
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }

  return (
    <section className="url-import" aria-labelledby="url-import-title">
      <div className="section-heading">
        <div>
          <p className="eyebrow">OR IMPORT FROM A LINK</p>
          <h3 id="url-import-title">Paste a video address</h3>
        </div>
      </div>
      <p className="url-import-note">
        Bread checks the link first and shows what it found before downloading anything.
        It does not sign in, bypass paywalls, or download live streams.
      </p>
      <div className="url-import-row">
        <input
          type="url"
          className="url-input"
          value={url}
          placeholder="https://www.youtube.com/watch?v=…"
          aria-label="Video link"
          spellCheck={false}
          disabled={checking || importing || disabled}
          onChange={(event) => { setUrl(event.target.value); setProbe(null); setError(null); }}
          onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); void checkLink(); } }}
        />
        <button
          className="ghost-button"
          type="button"
          onClick={() => void checkLink()}
          disabled={!url.trim() || checking || importing || disabled}
        >
          {checking ? "Checking…" : "Check link"}
        </button>
      </div>

      {probe && (
        <div className="url-probe">
          <strong>{probe.title}</strong>
          <span className="url-probe-meta">
            {[probe.uploader, probe.extractor,
              probe.durationSeconds ? `${Math.round(probe.durationSeconds)} sec` : null]
              .filter(Boolean).join(" · ")}
          </span>
          {probe.alreadyImported && (
            <p className="inline-note">
              This link was imported before on {new Date(probe.alreadyImported.downloadedAt).toLocaleDateString()}.
              Importing again adds a second copy.
            </p>
          )}
          {!!probe.formats.length && (
            <label className="url-quality">
              <span>Quality</span>
              <select
                value={height ?? ""}
                disabled={importing}
                onChange={(event) => setHeight(event.target.value ? Number(event.target.value) : null)}
              >
                {probe.formats.map((format) => (
                  <option value={format.height} key={`${format.height}-${format.ext}`}>
                    {format.height}p{format.fps ? ` · ${Math.round(format.fps)} fps` : ""}
                    {format.filesize ? ` · about ${formatSize(format.filesize)}` : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="url-rights">
            <input type="checkbox" checked={rights} disabled={importing} onChange={() => setRights((value) => !value)} />
            <span>I have the right to download and reuse this video.</span>
          </label>
          <div className="url-import-actions">
            <button
              className="start-button"
              type="button"
              onClick={() => void startImport()}
              disabled={importing || !rights || disabled}
            >
              {importing ? "Downloading…" : "Download and analyze"}
            </button>
            {importing && <button className="cancel-button" type="button" onClick={() => void cancelImport()}>Stop</button>}
          </div>
          {importing && (
            <div className="batch-progress">
              <div className="progress-track"><span style={{ width: `${Math.min(100, progress)}%` }} /></div>
              <span>{stageNames[stage] ?? (stage ? stage.replaceAll("_", " ") : "Working")}</span>
            </div>
          )}
        </div>
      )}
      {error && <p className="error-message" role="alert">{error}</p>}
    </section>
  );
}
