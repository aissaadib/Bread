export type MediaInfo = {
  path: string;
  name: string;
  durationSeconds: number;
  sizeBytes: number;
  width: number | null;
  height: number | null;
  displayWidth: number | null;
  displayHeight: number | null;
  rotation: number;
  frameRate: string | null;
  videoCodec: string | null;
  audioCodec: string | null;
  audioTracks: number;
};

export type Candidate = {
  id?: number | null;
  startMs: number;
  peakMs: number;
  endMs: number;
  score: number;
  signals: string[];
  explanation: string;
  title: string;
  titleSource: string;
  clipPath: string | null;
  origin?: string;
  aiTitle?: string | null;
  aiEventType?: string | null;
  aiReason?: string | null;
  aiScore?: number | null;
  aiPeakMs?: number | null;
  aiFocusX?: number | null;
  aiFocusY?: number | null;
  combinedScore?: number | null;
  aiProvider?: string | null;
  aiModel?: string | null;
  aiIsHighlight?: boolean | null;
};

export type HistoryEntry = {
  id: string;
  sourceName: string;
  path: string;
  status: string;
  stage: string;
  progress: number;
  createdAt: string;
  errorMessage: string | null;
  notices: string[];
  aiStatus?: string;
  aiError?: string | null;
  aiModel?: string | null;
  aiWindows?: number;
  aiMessage?: string | null;
  aiProvider?: string | null;
  aiInputMode?: string | null;
  candidates: Candidate[];
};

export type CaptionWord = {
  word: string;
  start_seconds: number;
  end_seconds: number;
};

export type CaptionSegment = {
  start_seconds: number;
  end_seconds: number;
  text: string;
  language?: string;
  words?: CaptionWord[];
};

export type CaptionData = {
  available: boolean;
  hasTranscript: boolean;
  segments: CaptionSegment[];
};

export type FramingAspect = "vertical" | "square" | "original";
export type FramingMode = "full_frame" | "crop" | "original";

export type StudioClip = {
  key: string;
  candidateId: number | null;
  title: string;
  peakMs: number;
  startMs: number;
  endMs: number;
  detectedStartMs: number;
  detectedEndMs: number;
  aiFocusX?: number | null;
  aiFocusY?: number | null;
  aiEventType?: string | null;
};

export type ExportRecord = {
  id: string;
  batchId: string;
  jobId: string;
  candidateId: number | null;
  sourcePath: string;
  title: string;
  startMs: number;
  endMs: number;
  peakMs: number;
  aspect: FramingAspect;
  mode: FramingMode;
  cropX: number;
  cropY: number;
  captions: boolean;
  crf: number;
  outputPath: string | null;
  status: string;
  stage: string;
  progress: number;
  errorMessage: string | null;
  createdAt: string;
  updatedAt: string;
};

export type ExportEvent = {
  type: string;
  batchId?: string;
  itemId?: string;
  outputPath?: string;
  stage?: string;
  progress?: number;
  overallProgress?: number | null;
  message?: string;
  cancelled?: boolean;
  completed?: number;
  failed?: number;
  total?: number;
};

export type StartExportResult = {
  batchId: string;
  exports: ExportRecord[];
};

export type AiProviderKind = "gemini" | "groq" | "ollama" | "custom";

export type AiProviderProfile = {
  id: string;
  name: string;
  kind: AiProviderKind;
  baseUrl: string;
  model: string;
  protocol: string;
  capabilities: string[];
  verifiedCapabilities: string[];
  maxImages: number;
  reasoningModel: string | null;
  inputMode: string;
  status: string;
  lastTestedAt: string | null;
  lastError: string | null;
  hasKey: boolean;
};

export type AiCatalogModel = {
  id: string;
  capabilities: string[];
  maxImages: number;
  note: string;
};

export type AiCatalogKind = {
  kind: AiProviderKind;
  label: string;
  protocols: string[];
  baseUrl: string;
  capabilities: string[];
  models: AiCatalogModel[];
  documentation: string | null;
  requiresKey?: boolean;
  note?: string;
};

export type DownloadRecord = {
  sourceId: number;
  canonicalUrl: string;
  webpageUrl: string | null;
  title: string | null;
  uploader: string | null;
  extractor: string | null;
  formatId: string | null;
  height: number | null;
  downloadedAt: string;
};

export type UrlFormat = {
  height: number;
  ext: string;
  fps: number | null;
  filesize: number | null;
  format_id: string | null;
};

export type UrlProbe = {
  url: string;
  title: string;
  uploader: string | null;
  extractor: string | null;
  durationSeconds: number | null;
  thumbnail: string | null;
  webpageUrl: string | null;
  formats: UrlFormat[];
  descriptionAvailable: boolean;
  alreadyImported: DownloadRecord | null;
};

export type DownloadEvent = {
  job_id: string;
  type: string;
  stage?: string;
  progress?: number;
  message?: string;
  media?: MediaInfo;
  sourceId?: number;
};

export type PostizChannel = {
  id: string;
  name: string;
  identifier: string;
  picture: string | null;
  disabled: boolean;
};

export type Publication = {
  id: string;
  exportId: string;
  provider: string;
  channelId: string;
  channelName: string | null;
  mode: string;
  scheduledFor: string | null;
  postId: string | null;
  groupId: string | null;
  status: string;
  releaseUrl: string | null;
  errorMessage: string | null;
  createdAt: string;
  updatedAt: string;
};

export type PostizState = {
  baseUrl: string;
  hasKey: boolean;
  configured: boolean;
  organization: string | null;
};

export type AiEventType = { id: string; label: string };

export type AiCatalog = {
  capabilities: Record<string, string>;
  kinds: AiCatalogKind[];
  inputModes: Record<string, { label: string; requires: string }>;
};

export type AiState = {
  profiles: AiProviderProfile[];
  activeId: string | null;
  enabled: boolean;
  maxWindows: number;
  framesPerWindow: number;
  maxClips: number;
  clipSeconds: number;
  sensitivity: number;
  gameCategory: string;
  includeEvents: string[];
  excludeEvents: string[];
  customInstructions: string;
  eventTypes: AiEventType[];
  consentAccepted: boolean;
  consentProvider: string | null;
  privacyNote: string;
  privacyProvider: string | null;
  privacyMode: string | null;
  privacySends: string[];
  privacyDocumentation: string | null;
  catalog: AiCatalog;
  ready: boolean;
  readyReason: string | null;
};

export type AiProbeResult = {
  ok: boolean;
  probe: string;
  provider: string;
  model: string;
  message: string;
  latencyMs: number | null;
  capabilities: string[];
  status: string;
  code: string | null;
};

export type AiAssessmentItem = {
  candidateId: number | null;
  windowStartMs: number;
  windowEndMs: number;
  origin: string;
  isHighlight: boolean;
  eventType: string;
  interestScore: number;
  confidence?: number;
  category?: string;
  peakMs: number | null;
  clipStartMs?: number;
  clipEndMs?: number;
  clipAllowed?: boolean;
  filtered?: string;
  provenance?: string;
  reason: string;
  aiTitle: string | null;
  focusX: number | null;
  focusY: number | null;
  mostlyMenu: boolean | null;
  combinedScore: number;
  model: string;
  provider?: string;
  inputMode?: string;
  models?: string[];
  peakOffsetSeconds?: number | null;
  visualFocus?: { x: number; y: number } | null;
  assessedAt?: string;
  rejected?: boolean;
  code?: string;
  message?: string;
};

export type AiEvent = {
  type: string;
  jobId?: string;
  total?: number;
  assessed?: number;
  failed?: number;
  rejected?: number;
  model?: string;
  message?: string | null;
  rateLimited?: boolean;
  cancelled?: boolean;
  stage?: string;
  progress?: number;
  item?: AiAssessmentItem;
  provider?: string;
  local?: boolean;
  maxClips?: number;
  inputMode?: string;
  inputModeLabel?: string;
  models?: string[];
};
