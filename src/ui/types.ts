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
  boundarySource?: string | null;
  segmentText?: string | null;
  sentenceCount?: number;
  speechCoverage?: number | null;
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
  analysisEngine: string;
  analysisModel: string | null;
  transcriptSegments: number;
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

export type TranscriptSentence = {
  text: string;
  start_ms: number;
  end_ms: number;
  start_char: number | null;
  end_char: number | null;
};

export type AnalysisSegmentation = {
  engine?: string;
  engine_version?: string;
  sentences?: TranscriptSentence[];
  sentence_count?: number;
  candidate_count?: number;
  text?: string;
  language?: string | null;
};

export type AnalysisDetail = {
  jobId: string;
  engine: string;
  model: string | null;
  status: string;
  transcript: CaptionSegment[];
  segmentation: AnalysisSegmentation;
  stats: {
    engine?: string;
    engine_version?: string;
    model?: string;
    embedding_model?: string;
    device?: string;
    compute_type?: string;
    embedding_device?: string;
    language?: string | null;
    word_count?: number;
    raw_clip_count?: number;
    total_seconds?: number;
  };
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
  smartReframe: boolean;
  captionStyle: string;
  framingMode: string | null;
  framingFaces: number;
  captionsRendered: boolean;
  finalDurationMs: number | null;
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

export type AutoClip = {
  exportId: string;
  candidateId: number | null;
  title: string;
  startMs: number;
  endMs: number;
  peakMs: number;
  outputPath: string | null;
  status: string;
  errorMessage: string | null;
  framingMode: string | null;
  framingFaces: number;
  captionsRendered: boolean;
  finalDurationMs: number | null;
  fallbackReason?: string | null;
  trimmedAtLimit?: boolean | null;
};

export type AutoResult = {
  pipelineId: string;
  title: string;
  url: string;
  sourcePath: string;
  jobId: string;
  outputDir: string | null;
  media: MediaInfo;
  clips: AutoClip[];
  created: number;
  failed: number;
  notes: string[];
  message: string;
};

export type AutoEvent = {
  pipelineId: string;
  type: string;
  stage?: string;
  progress?: number;
  message?: string;
  title?: string;
  candidates?: number;
  rendered?: number;
  failed?: number;
  cancelling?: boolean;
  result?: AutoResult;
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

export type YoutubePrivacy = "private" | "unlisted" | "public";

export type YoutubeSettings = {
  defaultPrivacy: YoutubePrivacy;
  autoQueue: boolean;
  requireReview: boolean;
  deleteClipAfterProcessing: boolean;
  deleteSourceAfterUploads: boolean;
};

export type YoutubeAccount = {
  channelId: string;
  channelTitle: string;
  channelHandle: string | null;
  avatarUrl: string | null;
  scopes: string;
  connectedAt: string;
  refreshedAt: string | null;
};

export type YoutubeState = {
  configured: boolean;
  connected: boolean;
  channel: YoutubeAccount | null;
  settings: YoutubeSettings;
  clientIdSetting: string | null;
  uploading: number;
  lastError: string | null;
};

export type YoutubeUpload = {
  id: string;
  exportId: string;
  sourceId: number | null;
  filePath: string;
  fileSizeBytes: number | null;
  channelId: string | null;
  title: string;
  description: string;
  tags: string[];
  categoryId: string;
  privacy: YoutubePrivacy;
  madeForKids: boolean | null;
  metadataSource: string;
  state: string;
  stage: string;
  progress: number;
  bytesSent: number;
  videoId: string | null;
  videoUrl: string | null;
  processingStatus: string | null;
  processingProgress: number | null;
  errorCode: string | null;
  errorMessage: string | null;
  attempts: number;
  uploadedAt: string | null;
  processedAt: string | null;
  localDeletedAt: string | null;
  localDeleteVerified: boolean;
  createdAt: string;
  updatedAt: string;
};

export type YoutubeQueueEntry = {
  exportId: string;
  jobId: string;
  sourceId: number;
  clipTitle: string;
  sourcePath: string;
  sourceName: string;
  sourceTitle: string | null;
  uploader: string | null;
  segmentText: string | null;
  startMs: number;
  endMs: number;
  outputPath: string | null;
  createdAt: string;
  aspect: string;
  upload: YoutubeUpload | null;
  filePresent: boolean;
  fileSizeBytes: number;
  shortsEligible: boolean;
  shortsNote: string | null;
};

export type YoutubeStorageReport = {
  totalClipBytes: number;
  recoveredBytes: number;
  removedClipCount: number;
  retainedSources: number;
  uploadedClips: number;
  pendingUploads: number;
};

export type YoutubeUploadOutcome = {
  items: YoutubeUpload[];
  errors: string[];
};

export type YoutubeEvent = {
  type: string;
  uploadId?: string;
  exportId?: string;
  progress?: number;
  bytesSent?: number;
  totalBytes?: number;
  videoId?: string;
  videoUrl?: string;
  code?: string;
  message?: string;
  channel?: { id: string; title: string; handle: string | null; avatar: string | null };
};
