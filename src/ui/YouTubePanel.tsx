import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
// window.confirm() is a silent no-op in the Tauri webview (it answers false), so
// every confirmation goes through the native dialog plugin instead.
import { confirm } from "@tauri-apps/plugin-dialog";
import type {
  YoutubeEvent,
  YoutubePrivacy,
  YoutubeQueueEntry,
  YoutubeSettings,
  YoutubeState,
  YoutubeStorageReport,
  YoutubeUpload,
  YoutubeUploadOutcome,
} from "./types";

type Draft = {
  title: string;
  description: string;
  tags: string;
  privacy: YoutubePrivacy;
  madeForKids: "unknown" | "no" | "yes";
};

function friendlyError(reason: unknown): string {
  return typeof reason === "string" ? reason : "Something went wrong. Please try again.";
}

function formatBytes(bytes: number): string {
  if (!bytes) return "0 MB";
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(mb < 10 ? 1 : 0)} MB`;
}

const stateLabels: Record<string, string> = {
  draft: "Ready to review",
  queued: "Queued",
  preparing: "Preparing",
  uploading: "Uploading",
  uploaded: "Uploaded",
  processing: "YouTube processing",
  succeeded: "On YouTube",
  failed: "Failed",
  cancelled: "Cancelled",
};

/// Bread publishes publicly, so a draft always shows what will be sent.
function draftFrom(upload: YoutubeUpload | null): Draft {
  return {
    title: upload?.title ?? "",
    description: upload?.description ?? "",
    tags: (upload?.tags ?? []).join(", "),
    privacy: "public",
    madeForKids: upload?.madeForKids === true ? "yes" : upload?.madeForKids === false ? "no" : "unknown",
  };
}

export default function YouTubePanel() {
  const [state, setState] = useState<YoutubeState | null>(null);
  const [queue, setQueue] = useState<YoutubeQueueEntry[]>([]);
  const [report, setReport] = useState<YoutubeStorageReport | null>(null);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [clientId, setClientId] = useState("");
  const [clientSecret, setClientSecret] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  const draftsRef = useRef(drafts);
  draftsRef.current = drafts;

  // The connection state is read first and on its own: a failing queue or
  // storage call must never leave the panel showing a stale "no channel".
  const refresh = useCallback(async () => {
    const nextState = await invoke<YoutubeState>("youtube_state");
    setState(nextState);
    try {
      const [nextQueue, nextReport] = await Promise.all([
        invoke<YoutubeQueueEntry[]>("youtube_queue"),
        invoke<YoutubeStorageReport>("youtube_storage_report"),
      ]);
      setQueue(nextQueue);
      setReport(nextReport);
      setDrafts((current) => {
        const merged: Record<string, Draft> = { ...current };
        for (const entry of nextQueue) {
          const upload = entry.upload;
          if (!upload) continue;
          const existing = merged[entry.exportId];
          // Never clobber what the user is typing.
          if (!existing || (!existing.title && upload.title)) {
            merged[entry.exportId] = draftFrom(upload);
          } else {
            merged[entry.exportId] = {
              ...existing,
              privacy: "public",
              madeForKids: upload.madeForKids === true ? "yes" : upload.madeForKids === false ? "no" : existing.madeForKids,
            };
          }
        }
        return merged;
      });
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void refresh().catch((reason) => setError(friendlyError(reason)));
  }, [open, refresh]);

  // The collapsed panel reports a failed sign-in too, so the channel state is
  // read once even before the panel is opened.
  useEffect(() => {
    if (open) return;
    void invoke<YoutubeState>("youtube_state").then(setState).catch(() => undefined);
  }, [open]);

  // Coming back from the Google tab is the moment the answer exists. Re-read the
  // real state on focus so a missed event can never leave the panel stale.
  useEffect(() => {
    if (!open) return;
    const onFocus = () => { void refresh().catch((reason) => setError(friendlyError(reason))); };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [open, refresh]);

  useEffect(() => {
    let disposed = false;
    const unsubscribe = listen<YoutubeEvent>("youtube-event", (event) => {
      if (disposed) return;
      const payload = event.payload;
      if (payload.type === "connected") {
        setWaiting(false);
        setError(null);
        setNotice(payload.channel ? `Connected to ${payload.channel.title}.` : "Connected to YouTube.");
        void refresh().catch((reason) => setError(friendlyError(reason)));
      } else if (payload.type === "error") {
        setWaiting(false);
        setError(payload.message ?? "The Google sign-in did not finish.");
      } else if (payload.type === "authorization-pending") {
        setWaiting(true);
      } else if (payload.type === "upload-complete") {
        setNotice("Uploaded. YouTube is processing the video now.");
        void refresh();
      } else if (payload.type === "upload-failed") {
        setError(payload.message ?? "The upload failed.");
        void refresh();
      } else if (payload.type === "upload-progress") {
        setQueue((current) => current.map((entry) => entry.upload && entry.upload.id === payload.uploadId
          ? { ...entry, upload: { ...entry.upload, progress: payload.progress ?? entry.upload.progress, state: "uploading" } }
          : entry));
      } else if (payload.type === "local-removed") {
        void refresh();
      }
    });
    return () => {
      disposed = true;
      void unsubscribe.then((stop) => stop());
    };
  }, [refresh]);

  // While anything is moving, poll the real state instead of guessing.
  const moving = useMemo(
    () => queue.some((entry) => entry.upload && ["queued", "preparing", "uploading"].includes(entry.upload.state)),
    [queue],
  );
  useEffect(() => {
    if (!open || !moving) return;
    const timer = window.setInterval(() => { void refresh().catch(() => undefined); }, 2500);
    return () => window.clearInterval(timer);
  }, [open, moving, refresh]);

  const processing = useMemo(
    () => queue.filter((entry) => entry.upload && ["uploaded", "processing"].includes(entry.upload.state)),
    [queue],
  );
  useEffect(() => {
    if (!open || processing.length === 0) return;
    const timer = window.setInterval(() => {
      for (const entry of processing) {
        if (entry.upload) void invoke("youtube_check_processing", { uploadId: entry.upload.id }).catch(() => undefined);
      }
      void refresh().catch(() => undefined);
    }, 20_000);
    return () => window.clearInterval(timer);
  }, [open, processing, refresh]);

  async function saveSettings(patch: Partial<YoutubeSettings>) {
    if (!state) return;
    setBusy(true);
    setError(null);
    try {
      const next = await invoke<YoutubeSettings>("youtube_save_settings", {
        settings: { ...state.settings, ...patch },
      });
      setState({ ...state, settings: next });
      setNotice("Publishing preferences saved.");
      void refresh();
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function saveCredentials() {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const next = await invoke<YoutubeState>("youtube_configure", { clientId, clientSecret });
      setState(next);
      setClientSecret("");
      setNotice("Google OAuth client saved. Connect your channel next.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function connect() {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await invoke<string>("youtube_connect");
      setWaiting(true);
      setNotice("Your browser is open on Google's consent screen. Finish it there and Bread will pick it up.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function refreshChannel() {
    setBusy(true);
    setError(null);
    try {
      const next = await invoke<YoutubeState>("youtube_refresh");
      setState(next);
      setNotice(next.channel ? `Channel confirmed: ${next.channel.channelTitle}.` : "Connection refreshed.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function disconnect() {
    const sure = await confirm("Disconnect YouTube? Bread will forget the stored token. Uploaded videos stay on YouTube.", {
      title: "Disconnect YouTube",
      kind: "warning",
    });
    if (!sure) return;
    setBusy(true);
    setError(null);
    try {
      setState(await invoke<YoutubeState>("youtube_disconnect"));
      setQueue([]);
      setNotice("Disconnected. The refresh token was removed from Windows Credential Manager.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  function updateDraft(exportId: string, patch: Partial<Draft>) {
    setDrafts((current) => ({ ...current, [exportId]: { ...(current[exportId] ?? draftFrom(null)), ...patch } }));
  }

  async function saveDraft(entry: YoutubeQueueEntry): Promise<boolean> {
    const draft = draftsRef.current[entry.exportId];
    if (!draft || !entry.upload) return true;
    try {
      const updated = await invoke<YoutubeUpload>("youtube_edit_metadata", {
        edit: {
          exportId: entry.exportId,
          title: draft.title,
          description: draft.description,
          tags: draft.tags.split(",").map((tag) => tag.trim()).filter(Boolean),
          privacy: draft.privacy,
          madeForKids: draft.madeForKids === "unknown" ? null : draft.madeForKids === "yes",
        },
      });
      setQueue((current) => current.map((item) => item.exportId === entry.exportId ? { ...item, upload: updated } : item));
      return true;
    } catch (reason) {
      setError(friendlyError(reason));
      return false;
    }
  }

  async function uploadSelected() {
    const ids = Array.from(selected).filter((exportId) => {
      const entry = queue.find((item) => item.exportId === exportId);
      return entry?.upload && entry.shortsEligible
        && !["uploaded", "processing", "succeeded", "uploading", "preparing"].includes(entry.upload.state);
    });
    if (ids.length === 0) {
      setError("Select at least one clip that is ready to upload.");
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      for (const exportId of ids) {
        const entry = queue.find((item) => item.exportId === exportId);
        if (entry) {
          const saved = await saveDraft(entry);
          if (!saved) return;
        }
      }
      const outcome = await invoke<YoutubeUploadOutcome>("youtube_upload", {
        request: {
          exportIds: ids,
          privacy: "public",
          madeForKids: draftsRef.current[ids[0]]?.madeForKids === "yes"
            ? true
            : draftsRef.current[ids[0]]?.madeForKids === "no"
              ? false
              : null,
        },
      });
      if (outcome.errors.length) setError(outcome.errors.join(" "));
      setNotice(`${outcome.items.length} clip${outcome.items.length === 1 ? "" : "s"} queued for upload. They publish as public once YouTube accepts them.`);
      setSelected(new Set());
      await refresh();
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function retry(uploadId: string) {
    setBusy(true);
    setError(null);
    try {
      await invoke("youtube_retry_upload", { uploadId });
      setNotice("Retrying. Bread resumes the same upload when YouTube still holds the session.");
      await refresh();
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function cancel(uploadId: string) {
    setBusy(true);
    try {
      await invoke("youtube_cancel_upload", { uploadId });
      setNotice("Upload cancelled. The clip stays on this device.");
      await refresh();
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function check(uploadId: string) {
    setBusy(true);
    setError(null);
    try {
      await invoke("youtube_check_processing", { uploadId });
      await refresh();
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function removeLocal(uploadId: string) {
    const sure = await confirm("Delete the local MP4? The YouTube video and Bread's history stay.", {
      title: "Remove local copy",
      kind: "warning",
    });
    if (!sure) return;
    setBusy(true);
    setError(null);
    try {
      await invoke("youtube_cleanup_clip", { uploadId });
      setNotice("Local copy removed. The YouTube video is still available.");
      await refresh();
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  const channel = state?.channel ?? null;

  return (
    <section className="youtube-panel" aria-labelledby="youtube-title">
      <div className="section-heading">
        <div className="section-title-wrap">
          <span className="step-number">03</span>
          <div>
            <p className="eyebrow">YOUR OWN CHANNEL</p>
            <h2 id="youtube-title">Publish to YouTube</h2>
          </div>
        </div>
        <button className="text-button" type="button" onClick={() => setOpen((current) => !current)}>
          {open ? "Hide" : "Open"}
        </button>
      </div>

      {!open && (
        <p className="inline-note">
          {channel
            ? `Connected to ${channel.channelTitle}. Open the queue to review titles, tags and privacy.`
            : "Connect your channel once, then review and upload the clips Bread renders. Every upload is published publicly."}
        </p>
      )}

      {/* Outside the body on purpose: a failed connection has to be readable
          while the panel is collapsed, which is where the sign-in starts. */}
      {error && <p className="error-message" role="alert">{error}</p>}
      {!error && !channel && state?.lastError && (
        <p className="error-message" role="alert">
          The last sign-in attempt did not finish: {state.lastError}
        </p>
      )}
      {notice && <p className="success-note"><i />{notice}</p>}

      {open && (
        <div className="yt-body">
          {!state ? (
            <p className="inline-note">Checking the YouTube connection…</p>
          ) : !state.configured ? (
            <div className="yt-setup">
              <p className="inline-note">
                Bread needs a Google OAuth client of type <strong>Desktop app</strong>. Create one in Google Cloud,
                enable <em>YouTube Data API v3</em>, then paste its client ID and secret here. The secret is stored in
                Windows Credential Manager, never in the database.
              </p>
              <label>
                <span>OAuth client ID</span>
                <input
                  type="text"
                  spellCheck={false}
                  value={clientId}
                  placeholder="1234-abc.apps.googleusercontent.com"
                  onChange={(event) => setClientId(event.target.value)}
                />
              </label>
              <label>
                <span>OAuth client secret</span>
                <input
                  type="password"
                  autoComplete="off"
                  value={clientSecret}
                  placeholder="GOCSPX-…"
                  onChange={(event) => setClientSecret(event.target.value)}
                />
              </label>
              <button className="ghost-button" type="button" disabled={busy || !clientId.trim() || !clientSecret.trim()} onClick={() => void saveCredentials()}>
                {busy ? "Saving…" : "Save Google client"}
              </button>
            </div>
          ) : (
            <>
              <div className="yt-head">
                {channel ? (
                  <div className="yt-identity">
                    {channel.avatarUrl
                      ? <img className="yt-avatar" src={channel.avatarUrl} alt="" />
                      : <span className="yt-avatar yt-avatar-empty" aria-hidden="true">▶</span>}
                    <div>
                      <strong>{channel.channelTitle}</strong>
                      <small>
                        {channel.channelHandle ? `${channel.channelHandle} · ` : ""}
                        {channel.channelId}
                      </small>
                    </div>
                  </div>
                ) : (
                  <div className="yt-identity">
                    <span className="yt-avatar yt-avatar-empty" aria-hidden="true">▶</span>
                    <div>
                      <strong>No channel connected</strong>
                      <small>{state.configured ? "Google client saved" : "Add your Google client first"}</small>
                    </div>
                  </div>
                )}
                <div className="yt-actions">
                  {channel ? (
                    <>
                      <button className="text-button" type="button" disabled={busy} onClick={() => void refreshChannel()}>Refresh</button>
                      <button className="text-button" type="button" disabled={busy} onClick={() => void disconnect()}>Disconnect</button>
                    </>
                  ) : (
                    <button className="ghost-button" type="button" disabled={busy || waiting} onClick={() => void connect()}>
                      {waiting ? "Waiting for Google…" : "Connect YouTube"}
                    </button>
                  )}
                </div>
              </div>

              {channel && (
                <div className="yt-settings">
                  <span className="yt-public">Privacy · Public. Every clip Bread uploads is published publicly on your channel.</span>
                  <label className="yt-check">
                    <input
                      type="checkbox"
                      checked={state.settings.autoQueue}
                      disabled={busy}
                      onChange={(event) => void saveSettings({ autoQueue: event.target.checked })}
                    />
                    <span>Add new clips to this queue</span>
                  </label>
                  <label className="yt-check">
                    <input
                      type="checkbox"
                      checked={state.settings.deleteClipAfterProcessing}
                      disabled={busy}
                      onChange={(event) => void saveSettings({ deleteClipAfterProcessing: event.target.checked })}
                    />
                    <span>Delete local clips after successful YouTube processing</span>
                  </label>
                  <label className="yt-check">
                    <input
                      type="checkbox"
                      checked={state.settings.deleteSourceAfterUploads}
                      disabled={busy}
                      onChange={(event) => void saveSettings({ deleteSourceAfterUploads: event.target.checked })}
                    />
                    <span>Delete downloaded source after all its clips are uploaded</span>
                  </label>
                </div>
              )}

              {channel && (
                <>
                  <div className="yt-queue-head">
                    <span>
                      {queue.length === 0
                        ? "No rendered clips yet."
                        : `${queue.length} rendered clip${queue.length === 1 ? "" : "s"} · ${selected.size} selected`}
                    </span>
                    <div className="yt-queue-controls">
                      <span className="yt-public">Public</span>
                      <button className="ghost-button" type="button" disabled={busy || selected.size === 0} onClick={() => void uploadSelected()}>
                        {busy ? "Working…" : `Upload ${selected.size || ""} to YouTube`.replace("  ", " ")}
                      </button>
                    </div>
                  </div>

                  <ul className="yt-list">
                    {queue.slice(0, 24).map((entry) => {
                      const upload = entry.upload;
                      const draft = drafts[entry.exportId] ?? draftFrom(upload);
                      const isSelected = selected.has(entry.exportId);
                      const stateKey = upload?.state ?? "draft";
                      const uploaded = upload && upload.videoId;
                      const removed = upload?.localDeletedAt;
                      const canUpload = upload && !["uploaded", "processing", "succeeded", "uploading", "preparing", "queued"].includes(upload.state);
                      return (
                        <li key={entry.exportId} className={`yt-item${isSelected ? " is-selected" : ""}`}>
                          <div className="yt-item-top">
                            <input
                              type="checkbox"
                              aria-label={`Select ${draft.title || entry.clipTitle}`}
                              checked={isSelected}
                              disabled={!canUpload || !entry.shortsEligible}
                              onChange={(event) => {
                                setSelected((current) => {
                                  const next = new Set(current);
                                  if (event.target.checked) next.add(entry.exportId);
                                  else next.delete(entry.exportId);
                                  return next;
                                });
                              }}
                            />
                            <div className="yt-thumb">
                              {entry.filePresent && entry.outputPath ? (
                                <video src={convertFileSrc(entry.outputPath)} muted preload="metadata" />
                              ) : (
                                <span>{removed ? "Removed" : "No file"}</span>
                              )}
                            </div>
                            <div className="yt-summary">
                              <strong>{draft.title || entry.clipTitle}</strong>
                              <small>
                                {Math.round((entry.endMs - entry.startMs) / 1000)}s · {formatBytes(entry.fileSizeBytes)}
                                {entry.shortsEligible
                                  ? <span className="yt-shorts-ok"> · Short</span>
                                  : <span className="yt-shorts-no"> · Not a Short: {entry.shortsNote}</span>}
                                {entry.sourceTitle ? ` · from “${entry.sourceTitle}”` : ""}
                              </small>
                              <span className={`yt-status state-${stateKey}`}>
                                {stateLabels[stateKey] ?? stateKey}
                                {stateKey === "uploading" && upload ? ` ${upload.progress}%` : ""}
                                {upload?.processingProgress != null && stateKey === "processing" ? ` ${upload.processingProgress}%` : ""}
                              </span>
                            </div>
                            <div className="yt-row-actions">
                              {canUpload && (
                                <button className="text-button" type="button" disabled={busy} onClick={() => {
                                  setSelected(new Set([entry.exportId]));
                                  setExpanded(entry.exportId);
                                }}>Review</button>
                              )}
                              {upload && ["failed", "cancelled"].includes(upload.state) && !upload.videoId && (
                                <button className="text-button" type="button" disabled={busy} onClick={() => void retry(upload.id)}>Retry</button>
                              )}
                              {upload && ["queued", "preparing", "uploading"].includes(upload.state) && (
                                <button className="text-button" type="button" disabled={busy} onClick={() => void cancel(upload.id)}>Cancel</button>
                              )}
                              {uploaded && upload.videoUrl && (
                                <a className="text-button" href={upload.videoUrl} target="_blank" rel="noreferrer">Open on YouTube</a>
                              )}
                              {uploaded && (
                                <button className="text-button" type="button" disabled={busy} onClick={() => void check(upload.id)}>Check processing</button>
                              )}
                              {upload && upload.state === "succeeded" && !removed && state?.settings.deleteClipAfterProcessing && (
                                <button className="text-button" type="button" disabled={busy} onClick={() => void removeLocal(upload.id)}>Remove local copy</button>
                              )}
                            </div>
                          </div>

                          {removed && (
                            <p className="yt-removed">Uploaded to YouTube — local copy removed.</p>
                          )}
                          {upload?.errorMessage && <p className="export-error">{upload.errorMessage}</p>}

                          {(expanded === entry.exportId || isSelected) && upload && canUpload && (
                            <div className="yt-fields">
                              <label>
                                <span>Title · {draft.title.length}/100</span>
                                <input
                                  type="text"
                                  maxLength={100}
                                  value={draft.title}
                                  onChange={(event) => updateDraft(entry.exportId, { title: event.target.value })}
                                  onBlur={() => void saveDraft(entry)}
                                />
                              </label>
                              <label>
                                <span>Description</span>
                                <textarea
                                  rows={3}
                                  maxLength={5000}
                                  value={draft.description}
                                  onChange={(event) => updateDraft(entry.exportId, { description: event.target.value })}
                                  onBlur={() => void saveDraft(entry)}
                                />
                              </label>
                              <label>
                                <span>Tags (comma separated)</span>
                                <input
                                  type="text"
                                  value={draft.tags}
                                  onChange={(event) => updateDraft(entry.exportId, { tags: event.target.value })}
                                  onBlur={() => void saveDraft(entry)}
                                />
                              </label>
                              <div className="yt-field-row">
                                <span className="yt-source">Privacy · Public</span>
                                <label>
                                  <span>Audience</span>
                                  <select
                                    value={draft.madeForKids}
                                    onChange={(event) => {
                                      updateDraft(entry.exportId, { madeForKids: event.target.value as Draft["madeForKids"] });
                                      void saveDraft(entry);
                                    }}
                                  >
                                    <option value="unknown">Not declared</option>
                                    <option value="no">Not made for kids</option>
                                    <option value="yes">Made for kids</option>
                                  </select>
                                </label>
                                <span className="yt-source">Title and tags came from the clip transcript.</span>
                              </div>
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>

                  {report && (
                    <p className="yt-storage">
                      {formatBytes(report.totalClipBytes)} of local clips · {report.uploadedClips} on YouTube ·{" "}
                      {report.removedClipCount} local copies removed ({formatBytes(report.recoveredBytes)} freed) ·{" "}
                      {report.retainedSources} source recordings kept
                      {report.pendingUploads ? ` · ${report.pendingUploads} uploads in progress` : ""}
                    </p>
                  )}
                </>
              )}
            </>
          )}

        </div>
      )}
    </section>
  );
}
