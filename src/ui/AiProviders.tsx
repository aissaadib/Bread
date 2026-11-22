import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AiEvent,
  AiProbeResult,
  AiProviderKind,
  AiProviderProfile,
  AiState,
} from "./types";

const TEXT = "TEXT_INPUT";
const IMAGE = "IMAGE_INPUT";
const VIDEO = "NATIVE_VIDEO_INPUT";
const STRUCTURED = "STRUCTURED_JSON";

const CAPABILITY_FALLBACK: Record<string, string> = {
  TEXT_INPUT: "Text reasoning",
  IMAGE_INPUT: "Sampled images",
  NATIVE_VIDEO_INPUT: "Native video",
  AUDIO_INPUT: "Audio input",
  STRUCTURED_JSON: "Structured JSON",
  FUNCTION_CALLING: "Function calling",
};

const MODE_LABELS: Record<string, string> = {
  native_video: "Native video analysis",
  sampled_frames: "Sampled-frame visual analysis",
  text_assisted: "Text-assisted analysis",
};

const STATUS: Record<string, { label: string; tone: string }> = {
  not_configured: { label: "NOT CONFIGURED", tone: "empty" },
  key_saved_untested: { label: "KEY SAVED · UNTESTED", tone: "pending" },
  connecting: { label: "CONNECTING", tone: "pending" },
  connected: { label: "CONNECTED", tone: "ok" },
  text_ready: { label: "TEXT READY", tone: "ok" },
  image_ready: { label: "IMAGE READY", tone: "ok" },
  video_ready: { label: "VIDEO READY", tone: "ok" },
  auth_failed: { label: "AUTH FAILED", tone: "bad" },
  model_unavailable: { label: "MODEL UNAVAILABLE", tone: "bad" },
  rate_limited: { label: "RATE LIMITED", tone: "bad" },
  network_error: { label: "NETWORK ERROR", tone: "bad" },
  provider_error: { label: "PROVIDER ERROR", tone: "bad" },
};

const PROBES: { key: "text" | "image" | "video"; label: string; capability: string }[] = [
  { key: "text", label: "Test text", capability: TEXT },
  { key: "image", label: "Test images", capability: IMAGE },
  { key: "video", label: "Test video", capability: VIDEO },
];

const KIND_LABELS: Record<string, string> = {
  gemini: "Gemini",
  groq: "Groq",
  ollama: "Ollama (local)",
  custom: "OpenAI-compatible",
};

/** A loopback provider authenticates nobody, so it must never ask for a key. */
function needsKey(profile: Pick<AiProviderProfile, "baseUrl">): boolean {
  return !/^http:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?(\/|$)/i.test(profile.baseUrl.trim());
}

type AiRun = {
  jobId: string | null;
  status: string;
  message: string | null;
  assessed: number;
  total: number;
  models: string[];
  provider: string | null;
  mode: string | null;
};

const idleRun: AiRun = {
  jobId: null,
  status: "idle",
  message: null,
  assessed: 0,
  total: 0,
  models: [],
  provider: null,
  mode: null,
};

function friendlyError(reason: unknown): string {
  return typeof reason === "string" ? reason : "Something went wrong. Please try again.";
}

function blankProfile(kind: AiProviderKind, state: AiState): AiProviderProfile {
  const entry = state.catalog.kinds.find((item) => item.kind === kind);
  const model = entry?.models[0];
  return {
    id: "",
    name: entry?.label ?? "Provider",
    kind,
    baseUrl: entry?.baseUrl ?? "",
    model: model?.id ?? "",
    protocol: entry?.protocols[0] ?? "chat_completions",
    capabilities: model?.capabilities ?? entry?.capabilities ?? [TEXT, STRUCTURED],
    verifiedCapabilities: [],
    maxImages: model?.maxImages ?? 0,
    reasoningModel: null,
    inputMode: "auto",
    status: "not_configured",
    lastTestedAt: null,
    lastError: null,
    hasKey: false,
  };
}

function formatTestedAt(value: string | null): string {
  if (!value) return "Never tested";
  const numeric = Number(value);
  const date = Number.isFinite(numeric) && String(numeric) === value.trim()
    ? new Date(numeric * 1000)
    : new Date(value);
  if (Number.isNaN(date.getTime())) return "Never tested";
  return `Last tested ${date.toLocaleString()}`;
}

type Props = {
  targetJobId: string | null;
  targetReady: boolean;
  onChanged: () => void;
};

export default function AiProviders({ targetJobId, targetReady, onChanged }: Props) {
  const [state, setState] = useState<AiState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [draft, setDraft] = useState<AiProviderProfile | null>(null);
  const [dirty, setDirty] = useState(false);
  const [keyDraft, setKeyDraft] = useState("");
  const [probes, setProbes] = useState<Record<string, AiProbeResult>>({});
  const [models, setModels] = useState<string[] | null>(null);
  const [confirmRemove, setConfirmRemove] = useState<string | null>(null);
  const [run, setRun] = useState<AiRun>(idleRun);
  const keyRef = useRef<HTMLInputElement | null>(null);

  const reload = useCallback(async () => {
    try {
      setState(await invoke<AiState>("ai_state"));
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void listen<AiEvent>("ai-event", ({ payload }) => {
      setRun((current) => {
        const jobId = payload.jobId ?? current.jobId;
        if (payload.type === "ai_started") {
          return {
            jobId,
            status: "running",
            message: `Reviewing ${payload.total ?? 0} window(s) with ${payload.provider ?? "the provider"} · ${payload.model ?? "model"}`,
            assessed: 0,
            total: payload.total ?? 0,
            models: payload.models ?? (payload.model ? [payload.model] : []),
            provider: payload.provider ?? null,
            mode: payload.inputMode ?? null,
          };
        }
        if (payload.type === "ai_progress") {
          return { ...current, jobId, status: "running" };
        }
        if (payload.type === "ai_item") {
          const rejected = payload.item?.rejected;
          return {
            ...current,
            jobId,
            assessed: current.assessed + (rejected ? 0 : 1),
            message: rejected ? payload.item?.message ?? current.message : current.message,
          };
        }
        if (payload.type === "ai_complete") {
          const status = payload.cancelled
            ? "cancelled"
            : payload.rateLimited
              ? "rate_limited"
              : (payload.assessed ?? 0) > 0
                ? "completed"
                : "failed";
          return {
            ...current,
            jobId,
            status,
            message: payload.message ?? current.message,
            assessed: payload.assessed ?? current.assessed,
            total: payload.total ?? current.total,
            models: payload.models ?? current.models,
            provider: payload.provider ?? current.provider,
            mode: payload.inputMode ?? current.mode,
          };
        }
        if (payload.type === "error") {
          return {
            ...current,
            jobId,
            status: "failed",
            message: payload.message ?? "AI analysis failed.",
            provider: payload.provider ?? current.provider,
          };
        }
        return current;
      });
      if (["ai_item", "ai_complete", "error"].includes(payload.type)) onChanged();
    }).then((stop) => {
      if (disposed) stop();
      else unlisten = stop;
    });
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [onChanged]);

  const active = state?.profiles.find((profile) => profile.id === state.activeId) ?? null;
  const capabilityLabel = (capability: string) =>
    state?.catalog.capabilities[capability] ?? CAPABILITY_FALLBACK[capability] ?? capability;
  const statusInfo = (status: string) => STATUS[status] ?? { label: status.toUpperCase(), tone: "empty" };

  function startEdit(profile: AiProviderProfile) {
    setDraft({ ...profile, capabilities: [...profile.capabilities] });
    setDirty(false);
    setKeyDraft("");
    setModels(null);
    setError(null);
    setNotice(null);
  }

  function updateDraft(patch: Partial<AiProviderProfile>) {
    setDraft((current) => (current ? { ...current, ...patch } : current));
    setDirty(true);
  }

  function changeKind(kind: AiProviderKind) {
    if (!state || !draft) return;
    const entry = state.catalog.kinds.find((item) => item.kind === kind);
    const model = entry?.models[0];
    setDraft({
      ...draft,
      kind,
      name: draft.id ? draft.name : entry?.label ?? draft.name,
      baseUrl: entry?.baseUrl ?? "",
      model: model?.id ?? "",
      protocol: entry?.protocols[0] ?? "chat_completions",
      capabilities: model?.capabilities ?? entry?.capabilities ?? [TEXT, STRUCTURED],
      verifiedCapabilities: [],
      maxImages: model?.maxImages ?? 0,
      inputMode: "auto",
    });
    setDirty(true);
    setModels(null);
  }

  function changeModel(modelId: string) {
    if (!state || !draft) return;
    const entry = state.catalog.kinds.find((item) => item.kind === draft.kind);
    const model = entry?.models.find((item) => item.id === modelId);
    updateDraft({
      model: modelId,
      ...(model
        ? { capabilities: [...model.capabilities], maxImages: model.maxImages }
        : {}),
    });
  }

  function toggleCapability(capability: string) {
    if (!draft) return;
    const enabled = draft.capabilities.includes(capability);
    updateDraft({
      capabilities: enabled
        ? draft.capabilities.filter((item) => item !== capability)
        : [...draft.capabilities, capability],
      maxImages: capability === IMAGE && !enabled ? Math.max(1, draft.maxImages) : draft.maxImages,
    });
  }

  async function saveProvider() {
    if (!draft) return;
    setBusy("save");
    setError(null);
    setNotice(null);
    try {
      const next = await invoke<AiState>("ai_save_provider", { profile: draft });
      setState(next);
      setDraft(null);
      setDirty(false);
      setNotice("Provider saved. Test it to verify what it can do.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function removeProvider(id: string) {
    setBusy(`remove:${id}`);
    setError(null);
    try {
      setState(await invoke<AiState>("ai_delete_provider", { id }));
      setConfirmRemove(null);
      if (draft?.id === id) setDraft(null);
      setProbes({});
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function setActive(id: string) {
    setBusy(`active:${id}`);
    setError(null);
    try {
      setState(await invoke<AiState>("ai_set_active_provider", { id }));
      setNotice("Active provider changed. Accept the privacy notice for this provider before sending evidence.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function saveKey() {
    if (!draft) return;
    const value = keyDraft.trim();
    if (!value) {
      setError("Paste the provider's API key first.");
      return;
    }
    setBusy("key");
    setError(null);
    setNotice(null);
    try {
      if (!needsKey(draft)) {
        setError("This provider runs on this machine and needs no API key.");
        return;
      }
      const next = await invoke<AiState>("ai_store_provider_key", { id: draft.id, key: value });
      setState(next);
      const updated = next.profiles.find((profile) => profile.id === draft.id);
      setDraft((current) => (current ? { ...current, hasKey: true, status: "key_saved_untested" } : current));
      if (updated) setProbes({});
      setKeyDraft("");
      if (keyRef.current) keyRef.current.value = "";
      setNotice("Key saved in the Windows Credential Manager. A saved key is not a connection — run a test.");
    } catch (reason) {
      setKeyDraft("");
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function clearKey() {
    if (!draft) return;
    setBusy("key");
    setError(null);
    try {
      const next = await invoke<AiState>("ai_clear_provider_key", { id: draft.id });
      setState(next);
      setDraft((current) =>
        current ? { ...current, hasKey: false, status: "not_configured", verifiedCapabilities: [] } : current,
      );
      setProbes({});
      setNotice("The stored key was removed for this provider.");
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function probe(kind: "text" | "image" | "video") {
    if (!draft?.id) return;
    setBusy(`probe:${kind}`);
    setError(null);
    try {
      const result = await invoke<AiProbeResult>("ai_test_provider", { id: draft.id, probe: kind });
      setProbes((current) => ({ ...current, [kind]: result }));
      const next = await invoke<AiState>("ai_state");
      setState(next);
      const updated = next.profiles.find((profile) => profile.id === draft.id);
      if (updated) {
        setDraft((current) => (current ? { ...current, verifiedCapabilities: updated.verifiedCapabilities, status: updated.status } : current));
      }
      if (!result.ok) setError(result.message);
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function discoverModels() {
    if (!draft?.id) return;
    setBusy("models");
    setError(null);
    try {
      setModels(await invoke<string[]>("ai_provider_models", { id: draft.id }));
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  async function saveSettings(
    patch: Partial<
      Pick<
        AiState,
        | "enabled"
        | "maxWindows"
        | "framesPerWindow"
        | "consentAccepted"
        | "maxClips"
        | "clipSeconds"
        | "sensitivity"
        | "gameCategory"
        | "includeEvents"
        | "excludeEvents"
        | "customInstructions"
      >
    >,
  ) {
    if (!state) return;
    setBusy("settings");
    setError(null);
    try {
      setState(
        await invoke<AiState>("ai_save_settings", {
          request: {
            enabled: patch.enabled ?? state.enabled,
            maxWindows: patch.maxWindows ?? state.maxWindows,
            framesPerWindow: patch.framesPerWindow ?? state.framesPerWindow,
            consentAccepted: patch.consentAccepted ?? state.consentAccepted,
            maxClips: patch.maxClips ?? state.maxClips,
            clipSeconds: patch.clipSeconds ?? state.clipSeconds,
            sensitivity: patch.sensitivity ?? state.sensitivity,
            gameCategory: patch.gameCategory ?? state.gameCategory,
            includeEvents: patch.includeEvents ?? state.includeEvents,
            excludeEvents: patch.excludeEvents ?? state.excludeEvents,
            customInstructions: patch.customInstructions ?? state.customInstructions,
          },
        }),
      );
    } catch (reason) {
      setError(friendlyError(reason));
    } finally {
      setBusy(null);
    }
  }

  /** any → include → exclude → any, persisted immediately. */
  function cycleEvent(id: string) {
    if (!state) return;
    if (state.includeEvents.includes(id)) {
      void saveSettings({
        includeEvents: state.includeEvents.filter((item) => item !== id),
        excludeEvents: [...state.excludeEvents, id],
      });
    } else if (state.excludeEvents.includes(id)) {
      void saveSettings({
        excludeEvents: state.excludeEvents.filter((item) => item !== id),
      });
    } else {
      void saveSettings({ includeEvents: [...state.includeEvents, id] });
    }
  }

  async function startAnalysis() {
    if (!targetJobId || !state?.ready) return;
    setError(null);
    setRun({ ...idleRun, jobId: targetJobId, status: "running", message: "Starting AI analysis…" });
    try {
      await invoke("start_ai_analysis", { jobId: targetJobId });
      onChanged();
    } catch (reason) {
      const message = friendlyError(reason);
      setError(message);
      setRun({ ...idleRun, jobId: targetJobId, status: "failed", message });
    }
  }

  async function cancelAnalysis() {
    if (!targetJobId) return;
    try {
      await invoke("cancel_ai_analysis", { jobId: targetJobId });
    } catch (reason) {
      setError(friendlyError(reason));
    }
  }

  const runActive = run.status === "running" && run.jobId === targetJobId;
  const kindEntry = draft ? state?.catalog.kinds.find((item) => item.kind === draft.kind) : null;
  const catalogModels = kindEntry?.models ?? [];
  const savedProfile = draft?.id ? state?.profiles.find((profile) => profile.id === draft.id) ?? null : null;
  const sentKinds = state?.privacySends ?? [];

  if (!state) {
    return (
      <section className="ai-section" aria-labelledby="ai-title">
        <div className="section-heading">
          <div className="section-title-wrap">
            <span className="step-number">AI</span>
            <div><p className="eyebrow">AI PROVIDERS</p><h2 id="ai-title">Analysis providers</h2></div>
          </div>
        </div>
        <p className="ai-hint">Reading provider settings…</p>
        {error && <p className="error-message" role="alert">{error}</p>}
      </section>
    );
  }

  const activeStatus = active ? statusInfo(active.status) : { label: "NO PROVIDER", tone: "empty" };
  const activeNeedsKey = active ? needsKey(active) : true;

  return (
    <section className="ai-section" aria-labelledby="ai-title">
      <div className="section-heading">
        <div className="section-title-wrap">
          <span className="step-number">AI</span>
          <div><p className="eyebrow">AI PROVIDERS</p><h2 id="ai-title">Semantic analysis</h2></div>
        </div>
        <span className={`ai-status tone-${activeStatus.tone}`}>{activeStatus.label}</span>
      </div>
      <p className="ai-privacy">{state.privacyNote}</p>

      <div className="provider-list">
        {state.profiles.map((profile) => {
          const info = statusInfo(profile.status);
          const isActive = profile.id === state.activeId;
          const isEditing = draft?.id === profile.id;
          return (
            <article className={`provider-row ${isActive ? "is-active" : ""} ${isEditing ? "is-editing" : ""}`} key={profile.id}>
              <div className="provider-main">
                <div className="provider-name">
                  <strong>{profile.name}</strong>
                  {isActive && <span className="provider-active">ACTIVE</span>}
                  <span className="provider-kind">{KIND_LABELS[profile.kind] ?? profile.kind}</span>
                </div>
                <span className="provider-model">{profile.model || "No model selected"}</span>
                <span className="provider-endpoint">{profile.baseUrl}</span>
              </div>
              <div className="provider-side">
                <span className={`status-chip tone-${info.tone}`}>{info.label}</span>
                <div className="cap-list">
                  {profile.capabilities.map((capability) => (
                    <span
                      className={`cap-chip ${profile.verifiedCapabilities.includes(capability) ? "is-verified" : ""}`}
                      key={capability}
                      title={
                        profile.verifiedCapabilities.includes(capability)
                          ? "Verified by a successful capability test"
                          : "Declared by the provider, not yet verified by Bread"
                      }
                    >
                      {capabilityLabel(capability)}
                    </span>
                  ))}
                </div>
                <span className="provider-tested">{formatTestedAt(profile.lastTestedAt)}</span>
              </div>
              <div className="provider-actions">
                {!isActive && (
                  <button className="text-button" type="button" disabled={!!busy} onClick={() => void setActive(profile.id)}>
                    Use
                  </button>
                )}
                <button className="text-button" type="button" disabled={!!busy} onClick={() => startEdit(profile)}>
                  Edit
                </button>
                {confirmRemove === profile.id ? (
                  <>
                    <button className="text-button danger" type="button" disabled={!!busy} onClick={() => void removeProvider(profile.id)}>
                      Confirm remove
                    </button>
                    <button className="text-button" type="button" onClick={() => setConfirmRemove(null)}>Cancel</button>
                  </>
                ) : (
                  <button className="text-button" type="button" disabled={!!busy} onClick={() => setConfirmRemove(profile.id)}>
                    Remove
                  </button>
                )}
              </div>
              {profile.lastError && <p className="provider-error">{profile.lastError}</p>}
            </article>
          );
        })}
      </div>

      <div className="provider-toolbar">
        <button
          className="ghost-button"
          type="button"
          disabled={!!busy}
          onClick={() => {
            if (!state) return;
            const next = blankProfile("groq", state);
            setDraft(next);
            setDirty(true);
            setKeyDraft("");
            setModels(null);
            setError(null);
            setNotice(null);
          }}
        >
          Add provider
        </button>
        <span className="ai-hint">
          {state.readyReason ?? "Ready. Each provider keeps its own key in the Windows Credential Manager."}
        </span>
      </div>

      {draft && (
        <div className="provider-editor">
          <div className="editor-heading">
            <div>
              <p className="eyebrow">{draft.id ? "EDIT PROVIDER" : "NEW PROVIDER"}</p>
              <strong>{draft.name}</strong>
            </div>
            {draft.id && <span className={`status-chip tone-${statusInfo(draft.status).tone}`}>{statusInfo(draft.status).label}</span>}
          </div>

          <div className="editor-grid">
            <label className="editor-field">
              <span>Provider type</span>
              <select value={draft.kind} onChange={(event) => changeKind(event.target.value as AiProviderKind)}>
                {state.catalog.kinds.map((item) => (
                  <option key={item.kind} value={item.kind}>{item.label}</option>
                ))}
              </select>
            </label>

            <label className="editor-field">
              <span>Display name</span>
              <input
                value={draft.name}
                maxLength={64}
                onChange={(event) => updateDraft({ name: event.target.value })}
                aria-label="Provider display name"
              />
            </label>

            <label className="editor-field editor-wide">
              <span>Base URL</span>
              <input
                value={draft.baseUrl}
                spellCheck={false}
                onChange={(event) => updateDraft({ baseUrl: event.target.value })}
                aria-label="Provider base URL"
              />
              <small>
                {draft.kind === "custom"
                  ? "OpenAI-compatible endpoint, usually ending in /v1. http:// is accepted only for a local server."
                  : "Change only if the provider gives you a different regional endpoint."}
              </small>
            </label>

            {draft.kind !== "gemini" && (
              <label className="editor-field">
                <span>Request protocol</span>
                <select value={draft.protocol} onChange={(event) => updateDraft({ protocol: event.target.value })}>
                  {(kindEntry?.protocols ?? ["chat_completions"]).map((protocol) => (
                    <option key={protocol} value={protocol}>
                      {protocol === "responses" ? "Responses API (compatible)" : "Chat Completions"}
                    </option>
                  ))}
                </select>
              </label>
            )}

            <label className="editor-field editor-wide">
              <span>Model ID</span>
              <input
                value={draft.model}
                list="bread-model-options"
                spellCheck={false}
                onChange={(event) => changeModel(event.target.value)}
                aria-label="Model ID"
              />
              <datalist id="bread-model-options">
                {[...catalogModels.map((model) => model.id), ...(models ?? [])]
                  .filter((value, index, all) => all.indexOf(value) === index)
                  .map((model) => <option key={model} value={model} />)}
              </datalist>
              <small>
                {catalogModels.find((model) => model.id === draft.model)?.note
                  ?? "Enter the exact model ID. Capabilities stay unverified until a test passes."}
              </small>
            </label>

            {draft.capabilities.includes(IMAGE) && draft.kind !== "gemini" && (
              <label className="editor-field">
                <span>Images per request</span>
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={Math.max(1, draft.maxImages)}
                  onChange={(event) => updateDraft({ maxImages: Math.max(1, Math.min(8, Number(event.target.value) || 1)) })}
                />
                <small>Up to the provider's documented image limit.</small>
              </label>
            )}

            {draft.kind !== "gemini" && draft.capabilities.includes(IMAGE) && (
              <label className="editor-field">
                <span>Reasoning model (optional)</span>
                <input
                  value={draft.reasoningModel ?? ""}
                  spellCheck={false}
                  placeholder="e.g. openai/gpt-oss-120b"
                  onChange={(event) => updateDraft({ reasoningModel: event.target.value.trim() || null })}
                />
                <small>After the frame model reports, this text model judges the evidence again.</small>
              </label>
            )}

            <label className="editor-field">
              <span>Analysis mode</span>
              <select value={draft.inputMode} onChange={(event) => updateDraft({ inputMode: event.target.value })}>
                <option value="auto">Automatic (strongest verified input)</option>
                {Object.entries(state.catalog.inputModes).map(([mode, info]) => (
                  <option key={mode} value={mode} disabled={!draft.verifiedCapabilities.includes(info.requires)}>
                    {info.label}
                    {draft.verifiedCapabilities.includes(info.requires) ? "" : " — test required"}
                  </option>
                ))}
              </select>
              <small>Only a capability that passed its own test can be used for analysis.</small>
            </label>

            {draft.kind === "custom" && (
              <div className="editor-field editor-wide">
                <span>Declared input capabilities</span>
                <div className="cap-toggles">
                  {[TEXT, IMAGE].map((capability) => (
                    <label key={capability} className="cap-toggle">
                      <input
                        type="checkbox"
                        checked={draft.capabilities.includes(capability)}
                        onChange={() => toggleCapability(capability)}
                      />
                      <span>{capabilityLabel(capability)}</span>
                    </label>
                  ))}
                </div>
                <small>
                  Bread does not assume a compatible endpoint supports images. Declare it, then pass the image test.
                </small>
              </div>
            )}
          </div>

          <div className="editor-section">
            <div className="control-label">
              <span>API key</span>
              <span className={`status-chip ${draft.hasKey || !needsKey(draft) ? "tone-ok" : "tone-empty"}`}>
                {!needsKey(draft) ? "NOT REQUIRED" : draft.hasKey ? "STORED SECURELY" : "NO KEY"}
              </span>
            </div>
            {!needsKey(draft) ? (
              <p className="ai-hint">
                This endpoint is on this machine, so it needs no key. Bread sends no Authorization header to a
                local server and stores nothing for it.
              </p>
            ) : draft.id ? (
              <>
                <p className="ai-hint">
                  Stored in the Windows Credential Manager under this profile only. It is never written to the database,
                  the page, logs or the project.
                </p>
                <div className="ai-key-row">
                  <input
                    ref={keyRef}
                    type="password"
                    value={keyDraft}
                    placeholder={draft.hasKey ? "Replace the stored key" : `Paste your ${draft.name} API key`}
                    autoComplete="off"
                    spellCheck={false}
                    onChange={(event) => setKeyDraft(event.target.value)}
                    aria-label={`${draft.name} API key`}
                  />
                  <button className="ghost-button" type="button" disabled={busy === "key"} onClick={() => void saveKey()}>
                    Save key
                  </button>
                  <button className="text-button" type="button" disabled={busy === "key" || !draft.hasKey} onClick={() => void clearKey()}>
                    Clear
                  </button>
                </div>
              </>
            ) : (
              <p className="ai-hint">Save this provider first, then add its key.</p>
            )}
          </div>

          <div className="editor-section">
            <div className="control-label">
              <span>Capability tests</span>
              <span className="ai-hint">Actual requests to {draft.name}; nothing is uploaded except the test input.</span>
            </div>
            <div className="test-grid">
              {PROBES.filter((item) => draft.capabilities.includes(item.capability)).map((item) => {
                const result = probes[item.key];
                const verified = draft.verifiedCapabilities.includes(item.capability);
                return (
                  <div className="test-cell" key={item.key}>
                    <button
                      className="ghost-button"
                      type="button"
                      disabled={!draft.id || dirty || busy === `probe:${item.key}` || (needsKey(draft) && !draft.hasKey)}
                      onClick={() => void probe(item.key)}
                    >
                      {busy === `probe:${item.key}` ? "Testing…" : item.label}
                    </button>
                    <span className={`test-state ${verified ? "is-verified" : ""}`}>
                      {verified ? "VERIFIED" : "NOT VERIFIED"}
                    </span>
                    {result && (
                      <span className={`test-result ${result.ok ? "" : "is-bad"}`}>
                        {result.message}
                        {result.latencyMs ? ` (${result.latencyMs} ms)` : ""}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
            {dirty && <p className="ai-hint">Save your changes before testing this provider.</p>}
            {!dirty && draft.id && needsKey(draft) && !draft.hasKey && (
              <p className="ai-hint">Add a key to run capability tests.</p>
            )}
            {draft.id && (
              <div className="ai-actions">
                <button
                  className="text-button"
                  type="button"
                  disabled={busy === "models" || (needsKey(draft) && !draft.hasKey)}
                  onClick={() => void discoverModels()}
                >
                  {busy === "models" ? "Reading models…" : "Find available models"}
                </button>
                {models && <span className="ai-hint">{models.length} model(s) reported by the provider; type one above.</span>}
              </div>
            )}
          </div>

          {savedProfile?.lastError && <p className="provider-error">{savedProfile.lastError}</p>}

          <div className="editor-actions">
            <button className="start-button" type="button" disabled={busy === "save"} onClick={() => void saveProvider()}>
              {draft.id ? "Save provider" : "Create provider"}
              <span aria-hidden="true">↗</span>
            </button>
            <button className="text-button" type="button" onClick={() => { setDraft(null); setDirty(false); setError(null); }}>
              Cancel
            </button>
          </div>
        </div>
      )}

      <div className="ai-grid">
        <div className="ai-block">
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={state.enabled}
              disabled={!!busy || !state.consentAccepted || (activeNeedsKey && !active?.hasKey)}
              onChange={(event) => void saveSettings({ enabled: event.target.checked })}
            />
            <span>
              <strong>{activeNeedsKey ? "Allow cloud analysis" : "Allow local AI analysis"}</strong>
              <small>
                {activeNeedsKey
                  ? `Off by default. Only the windows Bread selects are reviewed by ${active?.name ?? "the selected provider"}.`
                  : `Runs on this machine with ${active?.model ?? "the local model"}; nothing is uploaded.`}
              </small>
            </span>
          </label>

          {!state.consentAccepted && (
            <div className="ai-consent">
              <p>
                Before any evidence leaves this device, confirm what {active?.name ?? "the provider"} receives:
              </p>
              <ul>
                {sentKinds.length ? sentKinds.map((line) => <li key={line}>{line}</li>) : (
                  <li>Prepare and test a provider first; its exact disclosure appears here.</li>
                )}
                {active?.kind === "gemini" && (
                  <li>
                    Google states that content submitted on the Gemini free tier may be used to improve
                    its products. Bread sends only the selected segment or evidence, never the full recording.
                  </li>
                )}
                <li>
                  {active?.name ?? "The provider"} processes it under its own terms and quota; cloud inference is not
                  guaranteed to be free.
                </li>
              </ul>
              <button
                className="ghost-button"
                type="button"
                disabled={!!busy || !active}
                onClick={() => void saveSettings({ consentAccepted: true, enabled: true })}
              >
                I understand — enable for {active?.name ?? "this provider"}
              </button>
            </div>
          )}
          {state.consentAccepted && activeNeedsKey && (
            <p className="ai-hint">
              Privacy notice accepted for {active?.name ?? "the selected provider"}. Switching providers requires accepting
              theirs; turning this off clears it.
            </p>
          )}
          {!activeNeedsKey && active && (
            <p className="ai-hint">
              Local provider: no consent step is needed because no evidence leaves this device. Bread talks only to{" "}
              {active.baseUrl}.
            </p>
          )}

          <div className="ai-field">
            <label htmlFor="ai-windows">Windows per run · {state.maxWindows}</label>
            <input
              id="ai-windows"
              type="range" min={1} max={12} step={1}
              value={state.maxWindows}
              disabled={!!busy || !state.consentAccepted}
              onChange={(event) => void saveSettings({ maxWindows: Number(event.target.value) })}
            />
            <small>Each window is one provider request. Higher values use more of your quota.</small>
          </div>

          {state.privacyMode === "sampled_frames" && (
            <div className="ai-field">
              <label htmlFor="ai-frames">Frames per window · {state.framesPerWindow}</label>
              <input
                id="ai-frames"
                type="range" min={1} max={8} step={1}
                value={state.framesPerWindow}
                disabled={!!busy || !state.consentAccepted}
                onChange={(event) => void saveSettings({ framesPerWindow: Number(event.target.value) })}
              />
              <small>Sampling frequency; bounded by the provider's documented image limit.</small>
            </div>
          )}

          <div className="ai-field">
            <label htmlFor="ai-clips">Maximum clips · {state.maxClips}</label>
            <input
              id="ai-clips"
              type="range" min={1} max={12} step={1}
              value={state.maxClips}
              disabled={!!busy}
              onChange={(event) => void saveSettings({ maxClips: Number(event.target.value) })}
            />
            <small>Cap on new AI candidates. The strongest windows are reviewed first, so the cap is deterministic.</small>
          </div>

          <div className="ai-field">
            <label htmlFor="ai-length">Clip length · {state.clipSeconds}s</label>
            <input
              id="ai-length"
              type="range" min={4} max={45} step={1}
              value={state.clipSeconds}
              disabled={!!busy}
              onChange={(event) => void saveSettings({ clipSeconds: Number(event.target.value) })}
            />
            <small>A longer clip from the model is rejected, not silently trimmed.</small>
          </div>

          <div className="ai-field">
            <label htmlFor="ai-sensitivity">Detection sensitivity</label>
            <select
              id="ai-sensitivity"
              value={state.sensitivity}
              disabled={!!busy}
              onChange={(event) => void saveSettings({ sensitivity: Number(event.target.value) })}
            >
              <option value={0}>Strict — only clear outcome changes</option>
              <option value={1}>Balanced</option>
              <option value={2}>Eager — include smaller deliberate moments</option>
            </select>
          </div>

          <div className="ai-field">
            <label htmlFor="ai-category">Game or genre (optional)</label>
            <input
              id="ai-category"
              value={state.gameCategory}
              maxLength={80}
              placeholder="e.g. Rocket League"
              disabled={!!busy}
              onBlur={(event) => {
                const value = event.target.value.trim();
                if (value !== state.gameCategory) void saveSettings({ gameCategory: value });
              }}
              onChange={(event) => {
                const value = event.target.value;
                setState((current) => (current ? { ...current, gameCategory: value } : current));
              }}
            />
            <small>Context for the model; it never overrides validation.</small>
          </div>

          <div className="ai-field">
            <label>Event types · click to allow, block, or leave open</label>
            <div className="cap-toggles">
              {state.eventTypes.map((event) => {
                const included = state.includeEvents.includes(event.id);
                const excluded = state.excludeEvents.includes(event.id);
                return (
                  <button
                    key={event.id}
                    type="button"
                    disabled={!!busy}
                    className={`text-button ${included ? "is-on" : excluded ? "is-off" : ""}`}
                    title={
                      included
                        ? "Only these types are wanted"
                        : excluded
                          ? "Never returned"
                          : "No filter"
                    }
                    onClick={() => cycleEvent(event.id)}
                  >
                    {included ? "+" : excluded ? "−" : "·"} {event.label}
                  </button>
                );
              })}
            </div>
            <small>
              A type marked “−” is recorded as evidence but can never promote a candidate.
            </small>
          </div>

          <div className="ai-field">
            <label htmlFor="ai-instructions">Custom instructions (optional)</label>
            <textarea
              id="ai-instructions"
              defaultValue={state.customInstructions}
              maxLength={400}
              rows={2}
              disabled={!!busy}
              placeholder="e.g. Ignore deaths unless they end a round"
              onBlur={(event) => {
                const value = event.target.value.trim();
                if (value !== state.customInstructions) void saveSettings({ customInstructions: value });
              }}
            />
          </div>
        </div>

        <div className="ai-block">
          <div className="control-label">
            <span>Active provider</span>
            <span className={`status-chip tone-${activeStatus.tone}`}>{activeStatus.label}</span>
          </div>
          <p className="ai-hint">
            {active ? `${active.name} · ${active.model}` : "No provider selected."}
          </p>
          <p className="ai-hint">
            Analysis mode:{" "}
            <strong className="ai-mode">
              {state.privacyMode ? MODE_LABELS[state.privacyMode] ?? state.privacyMode : "Test a capability first"}
            </strong>
          </p>
          <p className="ai-hint">
            {state.privacyProvider
              ? `Selected windows go to ${state.privacyProvider}. Local analysis is unchanged and no provider is ever substituted automatically.`
              : "Choose a provider and add your own key. Nothing is sent until you enable it."}
          </p>
          {state.privacyDocumentation && (
            <span className="ai-doc">Provider documentation: {state.privacyDocumentation}</span>
          )}
        </div>
      </div>

      <div className="ai-run">
        <button
          className="ghost-button ai-run-button"
          type="button"
          disabled={!state.ready || !targetReady || runActive || !!busy}
          onClick={() => void startAnalysis()}
        >
          {runActive
            ? `Reviewing with ${run.provider ?? active?.name ?? "provider"}…`
            : `Review with ${active?.name ?? "provider"}`}
        </button>
        {runActive && <button className="text-button" type="button" onClick={() => void cancelAnalysis()}>Stop</button>}
        <span className="ai-hint">
          {run.jobId === targetJobId && run.message
            ? run.message
            : state.readyReason ??
              (targetReady
                ? "The selected provider judges the prepared evidence; only validated results are marked AI-reviewed."
                : "Finish a local analysis first.")}
        </span>
      </div>
      {run.jobId === targetJobId && run.models.length > 0 && (
        <p className="ai-models">MODELS IN THIS RUN: {run.models.join("  ·  ")}</p>
      )}
      {run.jobId === targetJobId && run.status === "rate_limited" && (
        <p className="inline-warning">
          {run.provider ?? "The provider"} rate-limited this run. Wait for the quota to reset; local results are unchanged
          and nothing was marked AI-reviewed.
        </p>
      )}
      {run.jobId === targetJobId && run.status === "failed" && (
        <p className="inline-warning">
          AI analysis did not complete. No candidate was marked AI-reviewed and no provider was substituted.
        </p>
      )}
      {notice && <p className="ai-hint">{notice}</p>}
      {error && <p className="error-message" role="alert">{error}</p>}
    </section>
  );
}
