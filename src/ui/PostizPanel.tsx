import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import type { PostizChannel, PostizState, Publication } from "./types";

type Props = {
  exportId: string;
};

function friendlyError(reason: unknown): string {
  return typeof reason === "string" ? reason : "Something went wrong. Please try again.";
}

const statusLabels: Record<string, string> = {
  uploading: "Sending to Postiz",
  draft: "Draft",
  scheduled: "Scheduled",
  published: "Published",
  failed: "Failed",
  deleted: "Deleted",
  unknown: "Reported by Postiz",
};

function localScheduleValue(): string {
  const now = new Date(Date.now() + 60 * 60 * 1000);
  const offset = now.getTimezoneOffset() * 60_000;
  return new Date(now.getTime() - offset).toISOString().slice(0, 16);
}

export default function PostizPanel({ exportId }: Props) {
  const [open, setOpen] = useState(false);
  const [state, setState] = useState<PostizState | null>(null);
  const [channels, setChannels] = useState<PostizChannel[]>([]);
  const [publications, setPublications] = useState<Publication[]>([]);
  const [baseUrl, setBaseUrl] = useState("");
  const [key, setKey] = useState("");
  const [channelId, setChannelId] = useState("");
  const [mode, setMode] = useState<"draft" | "schedule" | "now">("draft");
  const [when, setWhen] = useState(localScheduleValue);
  const [caption, setCaption] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    const next = await invoke<PostizState>("postiz_state");
    setState(next);
    setBaseUrl((current) => current || next.baseUrl);
    const posts = await invoke<Publication[]>("postiz_publications", { exportId });
    setPublications(posts);
    if (next.configured) {
      setChannels(await invoke<PostizChannel[]>("postiz_channels"));
    }
  }, [exportId]);

  useEffect(() => {
    if (!open) return;
    void refresh().catch((reason) => setError(friendlyError(reason)));
  }, [open, refresh]);

  async function connect() {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const next = await invoke<PostizState>("postiz_connect", { baseUrl, key });
      setKey("");
      setState(next);
      setChannels(await invoke<PostizChannel[]>("postiz_channels"));
      setNotice(next.organization ? `Connected to ${next.organization}.` : "Connected to Postiz.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function disconnect() {
    setBusy(true);
    setError(null);
    try {
      setState(await invoke<PostizState>("postiz_disconnect"));
      setChannels([]);
      setNotice("The Postiz key was removed from Windows Credential Manager.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function publish() {
    const channel = channels.find((item) => item.id === channelId);
    if (!channel) {
      setError("Choose a Postiz channel first.");
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const publication = await invoke<Publication>("postiz_publish", {
        request: {
          exportId,
          channelId: channel.id,
          channelName: channel.name,
          providerIdentifier: channel.identifier,
          mode,
          date: mode === "schedule" ? new Date(when).toISOString() : null,
          caption,
        },
      });
      setPublications((current) => [publication, ...current]);
      setNotice(mode === "now"
        ? "Sent to Postiz. Refresh to see the published link."
        : mode === "schedule"
          ? "Scheduled in Postiz."
          : "Saved as a Postiz draft.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function refreshPublication(id: string) {
    setBusy(true);
    setError(null);
    try {
      const updated = await invoke<Publication>("postiz_refresh_publication", { publicationId: id });
      setPublications((current) => current.map((item) => item.id === id ? updated : item));
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  async function deletePublication(id: string) {
    setBusy(true);
    setError(null);
    try {
      const updated = await invoke<Publication>("postiz_delete_publication", { publicationId: id });
      setPublications((current) => current.map((item) => item.id === id ? updated : item));
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <details className="postiz-panel" open={open} onToggle={(event) => setOpen((event.target as HTMLDetailsElement).open)}>
      <summary>Publish to Postiz</summary>
      <div className="postiz-body">
        {!state ? (
          <p className="inline-note">Checking the Postiz connection…</p>
        ) : !state.configured ? (
          <div className="postiz-connect">
            <label>
              <span>Postiz address</span>
              <input
                type="url"
                value={baseUrl}
                placeholder="https://api.postiz.com"
                spellCheck={false}
                onChange={(event) => setBaseUrl(event.target.value)}
              />
            </label>
            <label>
              <span>API key</span>
              <input
                type="password"
                value={key}
                placeholder="Paste the key from Postiz → Settings → API"
                autoComplete="off"
                onChange={(event) => setKey(event.target.value)}
              />
            </label>
            <button className="ghost-button" type="button" disabled={busy || !baseUrl.trim() || !key.trim()} onClick={() => void connect()}>
              {busy ? "Connecting…" : "Connect Postiz"}
            </button>
            <p className="inline-note">
              The key is stored in Windows Credential Manager and never in the database, the interface, or Bread&apos;s logs.
            </p>
          </div>
        ) : (
          <>
            <div className="postiz-head">
              <span>Connected{state.organization ? ` to ${state.organization}` : ""} · {state.baseUrl}</span>
              <button className="text-button" type="button" disabled={busy} onClick={() => void disconnect()}>Disconnect</button>
            </div>
            <div className="postiz-form">
              <label>
                <span>Channel</span>
                <select value={channelId} onChange={(event) => setChannelId(event.target.value)}>
                  <option value="">Choose a channel</option>
                  {channels.map((channel) => (
                    <option key={channel.id} value={channel.id} disabled={channel.disabled}>
                      {channel.name}{channel.identifier ? ` · ${channel.identifier}` : ""}{channel.disabled ? " (disabled)" : ""}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span>When</span>
                <select value={mode} onChange={(event) => setMode(event.target.value as typeof mode)}>
                  <option value="draft">Draft</option>
                  <option value="schedule">Schedule</option>
                  <option value="now">Publish now</option>
                </select>
              </label>
              {mode === "schedule" && (
                <label>
                  <span>Date and time</span>
                  <input type="datetime-local" value={when} onChange={(event) => setWhen(event.target.value)} />
                </label>
              )}
              <label className="postiz-caption">
                <span>Caption</span>
                <textarea
                  rows={3}
                  maxLength={2000}
                  value={caption}
                  placeholder="Optional caption for this clip"
                  onChange={(event) => setCaption(event.target.value)}
                />
              </label>
              <button className="ghost-button" type="button" disabled={busy || !channelId} onClick={() => void publish()}>
                {busy ? "Sending…" : mode === "now" ? "Publish now" : mode === "schedule" ? "Schedule" : "Save draft"}
              </button>
            </div>
            {!!publications.length && (
              <ul className="publication-list">
                {publications.map((publication) => (
                  <li key={publication.id}>
                    <span className={`publication-status status-${publication.status}`}>
                      {statusLabels[publication.status] ?? publication.status}
                    </span>
                    <span className="publication-meta">
                      {publication.channelName ?? publication.channelId}
                      {publication.scheduledFor ? ` · ${new Date(publication.scheduledFor).toLocaleString()}` : ""}
                    </span>
                    {publication.errorMessage && <span className="export-error">{publication.errorMessage}</span>}
                    {publication.releaseUrl && (
                      <a className="text-button" href={publication.releaseUrl} target="_blank" rel="noreferrer">Open post</a>
                    )}
                    {publication.status !== "deleted" && (
                      <span className="publication-actions">
                        <button className="text-button" type="button" disabled={busy} onClick={() => void refreshPublication(publication.id)}>Refresh</button>
                        <button className="text-button" type="button" disabled={busy} onClick={() => void deletePublication(publication.id)}>Delete</button>
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </>
        )}
        {error && <p className="error-message" role="alert">{error}</p>}
        {notice && <p className="success-note"><i />{notice}</p>}
      </div>
    </details>
  );
}
