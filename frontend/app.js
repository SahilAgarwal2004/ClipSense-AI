"use strict";

const SESSION_STORAGE_KEY = "clipsense_active_session_v1";
const POLL_INTERVAL_MS = 900;
const POLL_RETRY_BASE_MS = 1400;
const MAX_POLL_RETRIES = 3;
const STAGE5_SLOW_HINT_THRESHOLD_SEC = 25;
const METADATA_REFRESH_DELAYS_MS = [600, 1000, 1500, 2200];
const ALLOWED_THUMBNAIL_HOSTS = new Set(["i.ytimg.com", "i9.ytimg.com", "img.youtube.com"]);
const DEFAULT_FALLBACK_THUMB_PATH = "/static/assets/video-fallback.svg";
const SAMPLE_VIDEO_ID = "ZihywtixUYo";
const KNOWN_EXAMPLE_VIDEOS = {
  ZihywtixUYo: {
    title: "The Map of Physics",
    channel: "Domain of Science",
    category: "Science & Physics",
    durationLabel: "8:20",
    artPath: "/static/assets/example-physics.svg",
  },
  aircAruvnKk: {
    title: "But what is a neural network?",
    channel: "3Blue1Brown",
    category: "Technology & AI",
    durationLabel: "18:40",
    artPath: "/static/assets/example-neural.svg",
  },
};
const RAW_VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const ALLOWED_YOUTUBE_HOSTS = new Set([
  "youtu.be",
  "youtube.com",
  "www.youtube.com",
  "m.youtube.com",
  "music.youtube.com",
  "youtube-nocookie.com",
  "www.youtube-nocookie.com",
]);
const STAGE_HINTS = {
  queued: "Queued for preparation — starting shortly.",
  validating_video: "Checking the YouTube video link and configuration.",
  extracting_transcript: "Reading captions and preparing the transcript.",
  generating_embeddings: "Analyzing transcript sections for key themes.",
  building_index: "Organizing transcript moments for quick lookup.",
  preparing_assistant:
    "Writing the video summary and getting your assistant ready (longer videos can take over a minute).",
};
const STAGE_LABELS = {
  validating_video: "Checking video",
  extracting_transcript: "Reading transcript",
  generating_embeddings: "Understanding content",
  building_index: "Organizing information",
  preparing_assistant: "Getting ready",
};
const DEFAULT_SUMMARY_SUBTITLE = "";
const QUOTA_VISIBILITY_REFRESH_THROTTLE_MS = 15_000;
const BYOK_MIN_KEY_CHARS = 20;
const BYOK_MAX_KEY_CHARS = 256;
const BYOK_KEY_PLACEHOLDERS = new Set([
  "your_gemini_api_key_here",
  "your_api_key_here",
  "your_google_api_key_here",
  "your-gemini-api-key-here",
  "your-api-key-here",
  "replace_with_your_api_key",
]);
const BYOK_DISALLOWED_CHAR_RE = /[\s\u0000-\u001f\u007f-\u009f]/;
const QUOTA_INGEST_CODES = new Set(["session_ingest_exhausted", "ip_ingest_exhausted"]);
const QUOTA_QUESTION_CODES = new Set(["session_question_exhausted", "ip_question_exhausted"]);
const SUPADATA_QUOTA_CODES = new Set([
  "supadata_session_exhausted",
  "supadata_ip_exhausted",
  "supadata_global_exhausted",
]);

const ERROR_CODE_FALLBACK_DETAILS = {
  session_ingest_exhausted:
    "You've used your free video for this session.",
  session_question_exhausted:
    "You've used your free questions for this session.",
  ip_ingest_exhausted:
    "You've reached this network's video limit.",
  ip_question_exhausted:
    "You've reached this network's question limit.",
  supadata_session_exhausted:
    "Backup transcript retrieval is temporarily unavailable. Try another video or try again later.",
  supadata_ip_exhausted:
    "Backup transcript retrieval is temporarily unavailable. Try another video or try again later.",
  supadata_global_exhausted:
    "Backup transcript retrieval is temporarily unavailable. Try another video or try again later.",
  quota_capacity_exhausted:
    "Usage information is temporarily busy. Please try again shortly.",
  quota_reservation_unavailable:
    "Unable to start this request right now. Please try again.",
  quota_unavailable:
    "Usage information is temporarily unavailable.",
  byok_key_rejected:
    "Your Gemini API key was rejected by Google. Check or replace your key and try again.",
  byok_disabled:
    "Custom API keys are not enabled for this session mode.",
  provider_quota_exceeded:
    "Google Gemini reported a quota limit. This is separate from ClipSense's limits.",
  provider_unavailable:
    "The AI service is temporarily unavailable. Please try again shortly.",
  execution_authorization_stale:
    "Your API key settings changed before this request started. Please try again.",
  execution_authorization_unavailable:
    "Session access is temporarily unavailable. Please try again.",
  stream_capacity_exceeded:
    "Too many live answers are streaming right now. Please wait a moment and try again.",
  unauthenticated:
    "Your session expired. Please sign in or start a new demo session to continue.",
  login_throttled:
    "Too many failed login attempts. Please wait a moment before trying again.",
  rate_limit_exceeded:
    "Too many requests right now. Please wait a moment and try again.",
  chat_concurrency_exceeded:
    "Too many chat requests are active at the same time. Please wait for one to finish.",
  ingestion_capacity_exceeded:
    "The video processing queue is busy right now. Please wait a moment and try again.",
  payload_too_large:
    "The request is too large. Please shorten your input and try again.",
  chat_in_progress:
    "Another question is currently being answered for this session. Please wait a moment and try again.",
  history_invalidated:
    "Your question could not be saved because the session state changed. You can resend it or clear the chat.",
  job_not_ready:
    "The video is still processing. Please wait until it finishes before asking questions.",
  response_truncated:
    "The answer was truncated before completion and was not saved. Please try again.",
  response_blocked:
    "The answer was blocked by safety or policy filters and was not saved. Please rephrase your question.",
  empty_response: "The assistant returned an empty response. Please try again.",
  provider_error: "The AI provider encountered an error. Please try again.",
  gemini_timeout: "The AI provider timed out. Please try again.",
  gemini_error: "The AI provider encountered an error. Please try again.",
  internal_error: "An unexpected server error occurred. Please try again.",
};

class PollError extends Error {
  constructor(message, transient = false, retryAfterSeconds = null) {
    super(message);
    this.name = "PollError";
    this.transient = transient;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

const state = {
  jobId: null,
  videoId: null,
  lastSubmittedInput: "",
  summaryText: "",
  summaryCoverage: null,
  summaryStatus: null,
  summaryError: null,
  videoMetadata: null,
  metadataPollTimer: null,
  metadataFetchController: null,
  metadataFetchToken: 0,
  appliedThumbUrl: DEFAULT_FALLBACK_THUMB_PATH,
  failedThumbUrls: new Set(),
  pollTimer: null,
  elapsedTimer: null,
  processingStartedAtMs: null,
  hasServerCreatedAt: false,
  stageStartedAtMs: null,
  currentStage: null,
  pollRetryCount: 0,
  lastFailureKind: null,
  isResumingPollFromRetry: false,
  shouldFocusErrorRecovery: false,
  authMode: "passphrase",
  authKind: null,
  isAuthenticated: null,
  authConfigured: true,
  authRecoveryAttempts: 0,
  isBootstrappingAnonymous: false,
  isLoggingIn: false,
  isLoggingOut: false,
  byokHasKey: false,
  byokUpdatedAt: null,
  byokLoaded: false,
  byokMutating: false,
  byokDialogOpen: false,
  byokOpenerEl: null,
  quota: null,
  quotaStatus: "idle",
  quotaFetchToken: 0,
  quotaAbortController: null,
  quotaInFlightPromise: null,
  lastQuotaRefreshAtMs: 0,
  usageDetailsOpen: false,
  quotaRejectionOverrides: {
    ingest: null,
    question: null,
  },
  isSubmittingVideo: false,
  isSendingQuestion: false,
  isResettingChat: false,
  chatAbortController: null,
  chatStreamToken: 0,
  provisionalTurn: null,
  chatHistory: [],
  userDetachedScroll: false,
  hasUnreadBelow: false,
  programmaticScrollUntilMs: 0,
  activeView: "home",
  activeWorkspaceTab: "summary",
  activeLeftTab: "summary",
  summaryScrollTop: 0,
  transcriptScrollTop: 0,
  chatScrollTop: 0,
  hasCollapsedSuggestionsOnce: false,
  transcriptStatus: "idle",
  transcriptLoadingJobId: null,
  transcriptPayload: null,
  transcriptLowerTexts: [],
  transcriptRowRefs: [],
  transcriptTouchedSegments: new Set(),
  transcriptError: null,
  transcriptFetchController: null,
  transcriptFetchToken: 0,
  transcriptQuery: "",
  transcriptMatches: [],
  transcriptActiveMatchIndex: -1,
  transcriptActiveMarkEl: null,
  transcriptHasMatchFocus: false,
  transcriptProgrammaticScrollUntilMs: 0,
  transcriptLoadPromise: null,
  exportMenuOpen: false,
  exportType: "study-notes",
  exportFormat: "md",
  isExporting: false,
  exportToken: 0,
};

const els = {
  healthIndicator: document.getElementById("health-indicator"),
  healthText: document.getElementById("health-text"),
  healthTextTablet: document.getElementById("health-text-tablet"),
  healthTextMobile: document.getElementById("health-text-mobile"),
  brandHomeLink: document.getElementById("brand-home-link"),
  exportMenuAnchor: document.getElementById("export-menu-anchor"),
  exportWorkspaceBtn: document.getElementById("export-workspace-btn"),
  exportPopover: document.getElementById("export-popover"),
  exportCloseBtn: document.getElementById("export-close-btn"),
  exportTypeGroup: document.getElementById("export-type-group"),
  exportTypeOptions: Array.from(document.querySelectorAll(".export-type-option")),
  exportFormatGroup: document.getElementById("export-format-group"),
  exportFormatBtns: Array.from(document.querySelectorAll(".export-format-btn")),
  exportDownloadBtn: document.getElementById("export-download-btn"),
  exportFeedback: document.getElementById("export-feedback"),
  newSessionBtn: document.getElementById("new-session-btn"),
  logoutBtn: document.getElementById("logout-btn"),
  authSection: document.getElementById("auth-section"),
  authForm: document.getElementById("auth-form"),
  authPassphraseInput: document.getElementById("auth-passphrase-input"),
  authSubmitBtn: document.getElementById("auth-submit-btn"),
  authAlert: document.getElementById("auth-alert"),
  homeSection: document.getElementById("home-section"),
  videoForm: document.getElementById("video-form"),
  videoInput: document.getElementById("video-url-input"),
  clearUrlBtn: document.getElementById("clear-url-btn"),
  processBtn: document.getElementById("process-btn"),
  processSpinner: document.getElementById("process-spinner"),
  processBtnLabel: document.getElementById("process-btn-label"),
  sampleUrlBtn: document.getElementById("sample-url-btn"),
  sampleCards: Array.from(document.querySelectorAll(".sample-card")),
  inputAlert: document.getElementById("input-alert"),
  sessionNotice: document.getElementById("session-notice"),
  homeUsageBar: document.getElementById("home-usage-bar"),
  homeUsageBadge: document.getElementById("home-usage-badge"),
  homeUsageText: document.getElementById("home-usage-text"),
  homeUsageDetailsBtn: document.getElementById("home-usage-details-btn"),
  homeByokBtn: document.getElementById("home-byok-btn"),
  homeUsageHint: document.getElementById("home-usage-hint"),
  homeUsageDetails: document.getElementById("home-usage-details"),
  processingSection: document.getElementById("processing-section"),
  processingSubtitle: document.getElementById("processing-subtitle"),
  processingElapsed: document.getElementById("processing-elapsed"),
  activeVideoBadge: document.getElementById("active-video-badge"),
  activeVideoLink: document.getElementById("active-video-link"),
  stageList: document.getElementById("stage-list"),
  processingLiveHint: document.getElementById("processing-live-hint"),
  processingLiveHintText: document.getElementById("processing-live-hint-text"),
  processingError: document.getElementById("processing-error"),
  processingActions: document.getElementById("processing-actions"),
  retryVideoBtn: document.getElementById("retry-video-btn"),
  processingSampleBtn: document.getElementById("processing-sample-btn"),
  workspaceSection: document.getElementById("workspace-section"),
  workspaceThumb: document.getElementById("workspace-thumb"),
  workspaceVideoTitle: document.getElementById("workspace-video-title"),
  workspaceVideoMeta: document.getElementById("workspace-video-meta"),
  workspaceVideoLink: document.getElementById("workspace-video-link"),
  workspaceUsageBar: document.getElementById("workspace-usage-bar"),
  workspaceUsageText: document.getElementById("workspace-usage-text"),
  workspaceByokBtn: document.getElementById("workspace-byok-btn"),
  workspaceTabs: document.getElementById("workspace-tabs"),
  tabBtnSummary: document.getElementById("tab-btn-summary"),
  tabBtnTranscript: document.getElementById("tab-btn-transcript"),
  tabBtnChat: document.getElementById("tab-btn-chat"),
  leftPanelSwitcher: document.getElementById("left-panel-switcher"),
  desktopTabSummary: document.getElementById("desktop-tab-summary"),
  desktopTabTranscript: document.getElementById("desktop-tab-transcript"),
  summaryPanel: document.getElementById("summary-panel"),
  summarySubview: document.getElementById("summary-subview"),
  summaryCoverageBadge: document.getElementById("summary-coverage-badge"),
  summaryCoverageSubtitle: document.getElementById("summary-coverage-subtitle"),
  summaryBody: document.getElementById("summary-body"),
  copySummaryBtn: document.getElementById("copy-summary-btn"),
  copySummaryLabel: document.getElementById("copy-summary-label"),
  transcriptSubview: document.getElementById("transcript-subview"),
  transcriptMetaBadge: document.getElementById("transcript-meta-badge"),
  transcriptSearchInput: document.getElementById("transcript-search-input"),
  transcriptSearchCount: document.getElementById("transcript-search-count"),
  transcriptPrevBtn: document.getElementById("transcript-prev-btn"),
  transcriptNextBtn: document.getElementById("transcript-next-btn"),
  transcriptClearBtn: document.getElementById("transcript-clear-btn"),
  transcriptSearchStatus: document.getElementById("transcript-search-status"),
  transcriptBody: document.getElementById("transcript-body"),
  chatPanel: document.getElementById("chat-panel"),
  clearChatBtn: document.getElementById("clear-chat-btn"),
  chatModelBadge: document.getElementById("chat-model-badge"),
  chatLiveStatus: document.getElementById("chat-live-status"),
  chatMessages: document.getElementById("chat-messages"),
  jumpToLatestBar: document.getElementById("jump-to-latest-bar"),
  jumpToLatestBtn: document.getElementById("jump-to-latest-btn"),
  chatEmptyState: document.getElementById("chat-empty-state"),
  chatError: document.getElementById("chat-error"),
  chatQuotaHint: document.getElementById("chat-quota-hint"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  stopStreamBtn: document.getElementById("stop-stream-btn"),
  chatSendBtn: document.getElementById("chat-send-btn"),
  chatSpinner: document.getElementById("chat-spinner"),
  chatSendLabel: document.getElementById("chat-send-label"),
  starterPromptsDetails: document.getElementById("starter-prompts-details"),
  starterPromptsSummary: document.getElementById("starter-prompts-summary"),
  promptChips: Array.from(document.querySelectorAll(".prompt-chip")),
  byokModal: document.getElementById("byok-modal"),
  byokDialog: document.getElementById("byok-dialog"),
  byokDialogTitle: document.getElementById("byok-dialog-title"),
  byokDialogDesc: document.getElementById("byok-dialog-desc"),
  byokNotes: document.getElementById("byok-notes"),
  byokCloseBtn: document.getElementById("byok-close-btn"),
  byokStatusLine: document.getElementById("byok-status-line"),
  byokKeyInput: document.getElementById("byok-key-input"),
  byokToggleVisibilityBtn: document.getElementById("byok-toggle-visibility-btn"),
  byokForm: document.getElementById("byok-form"),
  byokAlert: document.getElementById("byok-alert"),
  byokFeedback: document.getElementById("byok-feedback"),
  byokBusyNote: document.getElementById("byok-busy-note"),
  byokRemoveBtn: document.getElementById("byok-remove-btn"),
  byokCancelBtn: document.getElementById("byok-cancel-btn"),
  byokSaveBtn: document.getElementById("byok-save-btn"),
};

let provisionalRefs = null;

function looksLikeValidVideoInput(rawValue) {
  const value = rawValue.trim();
  if (!value) {
    return false;
  }
  if (RAW_VIDEO_ID_RE.test(value)) {
    return true;
  }
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return false;
    }
    return ALLOWED_YOUTUBE_HOSTS.has(parsed.hostname.toLowerCase());
  } catch {
    return false;
  }
}

function sanitizeTechnicalErrorDetail(rawText) {
  if (typeof rawText !== "string") return "";
  let cleaned = rawText
    .replace(/AIza[A-Za-z0-9_-]{8,}/g, "[REDACTED]")
    .replace(/(?:\/[A-Za-z0-9._-]+){2,}/g, "[path]")
    .replace(/[A-Za-z]:\\[^\s]+/g, "[path]")
    .replace(/\s+/g, " ")
    .trim();
  if (cleaned.length > 220) {
    cleaned = `${cleaned.slice(0, 217)}...`;
  }
  return cleaned;
}

function parseRetryAfterSeconds(response) {
  if (!response || !response.headers || typeof response.headers.get !== "function") {
    return null;
  }
  const raw = response.headers.get("Retry-After");
  if (typeof raw !== "string" || !raw.trim()) {
    return null;
  }
  const parsed = Number.parseInt(raw.trim(), 10);
  if (!Number.isFinite(parsed) || parsed <= 0) {
    return null;
  }
  return parsed;
}

function formatRateLimitUserMessage(retryAfterSeconds, subject = "requests") {
  if (typeof retryAfterSeconds === "number" && Number.isFinite(retryAfterSeconds) && retryAfterSeconds > 0) {
    const unit = retryAfterSeconds === 1 ? "second" : "seconds";
    return `Too many ${subject} right now. Please wait ${retryAfterSeconds} ${unit} and try again.`;
  }
  return `Too many ${subject} right now. Please wait a moment and try again.`;
}

function formatRetryWait(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) {
    return "";
  }
  const total = Math.ceil(seconds);
  if (total < 60) {
    return `${total} ${total === 1 ? "second" : "seconds"}`;
  }
  if (total < 3600) {
    const mins = Math.ceil(total / 60);
    return `${mins} ${mins === 1 ? "minute" : "minutes"}`;
  }
  const hours = Math.floor(total / 3600);
  const remMins = Math.round((total % 3600) / 60);
  if (hours >= 24 && remMins === 0) {
    const days = Math.round(hours / 24);
    return `${days} ${days === 1 ? "day" : "days"}`;
  }
  if (remMins === 0) {
    return `${hours} ${hours === 1 ? "hour" : "hours"}`;
  }
  if (remMins === 60) {
    const nextHours = hours + 1;
    return `${nextHours} ${nextHours === 1 ? "hour" : "hours"}`;
  }
  return `${hours} ${hours === 1 ? "hour" : "hours"} ${remMins} ${remMins === 1 ? "minute" : "minutes"}`;
}

function formatPluralCount(count, singular, plural) {
  return `${count} ${count === 1 ? singular : plural}`;
}

function isByokEligible() {
  return (
    state.authMode === "public_demo" &&
    state.authKind === "anonymous" &&
    state.isAuthenticated === true
  );
}

function isLocalOperationActive() {
  return Boolean(state.isSubmittingVideo || state.isSendingQuestion || state.isResettingChat);
}

function findQuotaDimension(allowance, scope) {
  if (!allowance || !Array.isArray(allowance.dimensions)) {
    return null;
  }
  return allowance.dimensions.find((dim) => dim && dim.scope === scope) || null;
}

function isIpDimensionExhausted(opKey) {
  const allowance = state.quota && state.quota[opKey];
  const ipDim = findQuotaDimension(allowance, "ip");
  if (ipDim && ipDim.exhausted) {
    return true;
  }
  const override = state.quotaRejectionOverrides && state.quotaRejectionOverrides[opKey];
  return Boolean(
    override &&
      (override.code === "ip_ingest_exhausted" || override.code === "ip_question_exhausted")
  );
}

function shouldOfferByokAction(code) {
  if (!isByokEligible()) {
    return false;
  }
  if (code === "byok_key_rejected") {
    return true;
  }
  if (state.byokHasKey) {
    return false;
  }
  if (code === "session_ingest_exhausted") {
    return !isIpDimensionExhausted("ingest");
  }
  if (code === "session_question_exhausted") {
    return !isIpDimensionExhausted("question");
  }
  return false;
}

function normalizeQuotaDimension(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  const validDims = new Set(["session_ingest", "session_question", "ip_ingest", "ip_question"]);
  if (!validDims.has(raw.dimension)) {
    return null;
  }
  if (raw.scope !== "session" && raw.scope !== "ip") {
    return null;
  }
  if (raw.reset_policy !== "session" && raw.reset_policy !== "rolling_window") {
    return null;
  }
  if (
    !isValidPositiveInt(raw.limit) ||
    !isValidNonNegativeInt(raw.used) ||
    !isValidNonNegativeInt(raw.reserved) ||
    !isValidNonNegativeInt(raw.remaining)
  ) {
    return null;
  }
  const windowSeconds =
    typeof raw.window_seconds === "number" &&
    Number.isFinite(raw.window_seconds) &&
    raw.window_seconds > 0
      ? raw.window_seconds
      : null;
  const retryAfterSeconds = isValidPositiveInt(raw.retry_after_seconds)
    ? raw.retry_after_seconds
    : null;
  return {
    dimension: raw.dimension,
    scope: raw.scope,
    resetPolicy: raw.reset_policy,
    limit: raw.limit,
    used: raw.used,
    reserved: raw.reserved,
    remaining: raw.remaining,
    exhausted: Boolean(raw.exhausted) || raw.remaining === 0,
    windowSeconds,
    retryAfterSeconds,
  };
}

function normalizeQuotaAllowance(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  if (typeof raw.allowed !== "boolean" || !isValidNonNegativeInt(raw.remaining)) {
    return null;
  }
  const dimensions = Array.isArray(raw.dimensions)
    ? raw.dimensions.map(normalizeQuotaDimension).filter(Boolean)
    : [];
  const blockingReason =
    typeof raw.blocking_reason === "string" && raw.blocking_reason.trim()
      ? raw.blocking_reason.trim()
      : null;
  const retryAfterSeconds = isValidPositiveInt(raw.retry_after_seconds)
    ? raw.retry_after_seconds
    : null;
  return {
    allowed: raw.allowed,
    remaining: raw.remaining,
    blockingReason,
    retryAfterSeconds,
    dimensions,
  };
}

function normalizeQuotaResponse(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  if (raw.auth_kind !== "anonymous" && raw.auth_kind !== "passphrase") {
    return null;
  }
  if (raw.credential_source !== "server" && raw.credential_source !== "visitor") {
    return null;
  }
  const ingest = normalizeQuotaAllowance(raw.ingest);
  const question = normalizeQuotaAllowance(raw.question);
  if (!ingest || !question) {
    return null;
  }
  return {
    authKind: raw.auth_kind,
    credentialSource: raw.credential_source,
    tierAApplies: Boolean(raw.tier_a_applies),
    ingest,
    question,
  };
}

function getEffectiveOperationQuota(opKey) {
  const base = state.quota ? state.quota[opKey] : null;
  const override = state.quotaRejectionOverrides ? state.quotaRejectionOverrides[opKey] : null;
  if (override) {
    return {
      allowed: false,
      remaining: 0,
      blockingReason: override.code,
      retryAfterSeconds: override.retryAfterSeconds,
      dimensions: base ? base.dimensions : [],
    };
  }
  return base;
}

function isIngestQuotaBlocked() {
  if (state.isAuthenticated !== true) {
    return false;
  }
  const eff = getEffectiveOperationQuota("ingest");
  return Boolean(eff && !eff.allowed);
}

function isQuestionQuotaBlocked() {
  if (state.isAuthenticated !== true) {
    return false;
  }
  const eff = getEffectiveOperationQuota("question");
  return Boolean(eff && !eff.allowed);
}

function recordQuotaRejection(code, retryAfterSeconds = null) {
  if (QUOTA_INGEST_CODES.has(code)) {
    state.quotaRejectionOverrides.ingest = {
      code,
      retryAfterSeconds:
        typeof retryAfterSeconds === "number" && retryAfterSeconds > 0 ? retryAfterSeconds : null,
      tokenFloor: state.quotaFetchToken,
    };
    renderUsageUi();
  } else if (QUOTA_QUESTION_CODES.has(code)) {
    state.quotaRejectionOverrides.question = {
      code,
      retryAfterSeconds:
        typeof retryAfterSeconds === "number" && retryAfterSeconds > 0 ? retryAfterSeconds : null,
      tokenFloor: state.quotaFetchToken,
    };
    renderUsageUi();
  }
}

function clearQuotaRejectionOverrides() {
  state.quotaRejectionOverrides.ingest = null;
  state.quotaRejectionOverrides.question = null;
}

function mapUserFacingError(rawDetail, code = null, retryAfterSeconds = null) {
  const raw = typeof rawDetail === "string" ? rawDetail.trim() : "";
  const low = raw.toLowerCase();
  const sanitized = sanitizeTechnicalErrorDetail(raw);
  const waitText = formatRetryWait(retryAfterSeconds);

  if (code === "session_ingest_exhausted") {
    const canAddKey = shouldOfferByokAction(code);
    return {
      message: canAddKey
        ? "You've used your free video for this session. Add your own Gemini API key to continue within network limits."
        : "You've used your free video for this session.",
      technicalDetail: "",
      action: canAddKey ? { type: "open_byok", label: "Use your own Gemini API key" } : null,
    };
  }
  if (code === "session_question_exhausted") {
    const canAddKey = shouldOfferByokAction(code);
    return {
      message: canAddKey
        ? "You've used your free questions for this session. Add your own Gemini API key to continue within network limits."
        : "You've used your free questions for this session.",
      technicalDetail: "",
      action: canAddKey ? { type: "open_byok", label: "Use your own Gemini API key" } : null,
    };
  }
  if (code === "ip_ingest_exhausted") {
    const retryPart = waitText ? ` Try again in about ${waitText}.` : "";
    return {
      message: `You've reached this network's video limit.${retryPart} A custom API key cannot bypass this limit.`,
      technicalDetail: "",
      action: null,
    };
  }
  if (code === "ip_question_exhausted") {
    const retryPart = waitText ? ` Try again in about ${waitText}.` : "";
    return {
      message: `You've reached this network's question limit.${retryPart} A custom API key cannot bypass this limit.`,
      technicalDetail: "",
      action: null,
    };
  }
  if (SUPADATA_QUOTA_CODES.has(code)) {
    return {
      message:
        "Backup transcript retrieval is temporarily unavailable. Try another video or try again later.",
      technicalDetail: "",
      action: null,
    };
  }
  if (
    code === "quota_capacity_exhausted" ||
    code === "quota_reservation_unavailable" ||
    code === "quota_unavailable"
  ) {
    return {
      message: ERROR_CODE_FALLBACK_DETAILS[code],
      technicalDetail: "",
      action: null,
    };
  }
  if (code === "byok_key_rejected") {
    return {
      message:
        "Your Gemini API key was rejected by Google. Check or replace your key and try again.",
      technicalDetail: sanitized,
      action: isByokEligible() ? { type: "open_byok", label: "Replace API key" } : null,
    };
  }
  if (code === "provider_quota_exceeded") {
    const scopeHint =
      state.byokHasKey && isByokEligible()
        ? "Check your Google Gemini API key quota and billing, then try again."
        : "The server's AI provider quota is temporarily exhausted. Please try again later.";
    return {
      message: `Google Gemini reported a provider quota limit (separate from ClipSense's limits). ${scopeHint}`,
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (code === "provider_unavailable") {
    return {
      message: "The AI service is temporarily unavailable. Please try again shortly.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (code === "execution_authorization_stale") {
    return {
      message:
        "Your API key settings changed before this request could start. Please try again with your current settings.",
      technicalDetail: "",
      action: null,
    };
  }
  if (code === "execution_authorization_unavailable") {
    return {
      message: "Session authorization is temporarily unavailable. Please try again.",
      technicalDetail: "",
      action: null,
    };
  }
  if (code === "stream_capacity_exceeded") {
    const retryPart = waitText ? ` Please wait ${waitText} and try again.` : " Please wait a moment and try again.";
    return {
      message: `Too many live answers are streaming right now.${retryPart}`,
      technicalDetail: "",
      action: null,
    };
  }
  if (code === "byok_disabled") {
    return {
      message: "Custom API keys are not enabled for this session mode.",
      technicalDetail: "",
      action: null,
    };
  }
  if (code === "gemini_error") {
    const msg =
      state.byokHasKey && isByokEligible()
        ? "Google Gemini encountered an error while processing this request. Please try again."
        : "The AI service encountered an error while processing this request. Please try again.";
    return {
      message: msg,
      technicalDetail: sanitized,
      action: null,
    };
  }

  if (code === "payload_too_large") {
    return {
      message: "The submitted request is too large. Please shorten your input and try again.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (
    code === "login_throttled" ||
    code === "rate_limit_exceeded" ||
    code === "chat_concurrency_exceeded" ||
    code === "ingestion_capacity_exceeded"
  ) {
    const subject = code === "login_throttled" ? "login attempts" : "requests";
    return {
      message: formatRateLimitUserMessage(retryAfterSeconds, subject),
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (code === "gemini_timeout" || low.includes("timed out") || low.includes("timeout")) {
    return {
      message: "The request took too long to finish. Please try again.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (
    low.includes("503") ||
    low.includes("temporarily unavailable") ||
    low.includes("high demand") ||
    low.includes("service unavailable")
  ) {
    return {
      message: "The AI service is temporarily busy. Please try again shortly.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  const isTranscriptProviderFailure =
    low.includes("youtube blocked") ||
    low.includes("blocking requests from your ip") ||
    low.includes("supadata") ||
    low.includes("transcript fallback") ||
    low.includes("transcript retrieval");
  if (isTranscriptProviderFailure) {
    if (low.includes("not configured") && low.includes("supadata")) {
      return {
        message:
          "YouTube blocked automatic transcript retrieval and the fallback transcript service is not configured.",
        technicalDetail: sanitized,
        action: null,
      };
    }
    if (
      low.includes("could not find") ||
      low.includes("no captions available") ||
      low.includes("no native captions")
    ) {
      return {
        message: "This video does not have readable captions or a transcript available.",
        technicalDetail: sanitized,
        action: null,
      };
    }
    return {
      message:
        "Could not retrieve this video's transcript automatically right now. Please try another video or try again later.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (
    low.includes("429") ||
    low.includes("rate limit") ||
    low.includes("quota") ||
    low.includes("too many")
  ) {
    return {
      message: formatRateLimitUserMessage(retryAfterSeconds, "requests"),
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (
    low.includes("ended unexpectedly") ||
    low.includes("incomplete completion payload") ||
    low.includes("stream closed")
  ) {
    return {
      message:
        "The answer was interrupted before completion. Your question is preserved—please try again.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (low.includes("no english captions") || low.includes("no transcript") || low.includes("transcript available")) {
    return {
      message: "This video does not have readable captions or a transcript available.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  if (raw && (sanitized !== raw || low.includes("traceback") || low.includes("exception"))) {
    return {
      message: "Something went wrong while completing this request. Please try again.",
      technicalDetail: sanitized,
      action: null,
    };
  }
  return {
    message: raw,
    technicalDetail: "",
    action: null,
  };
}

function showAlert(el, message, technicalDetail = "", action = null) {
  if (!el) return;
  el.replaceChildren();
  if (!message) {
    el.textContent = "";
    el.classList.add("hidden");
    return;
  }
  const safeDetail = technicalDetail ? sanitizeTechnicalErrorDetail(technicalDetail) : "";
  const hasAction = Boolean(action && action.type === "open_byok" && action.label && isByokEligible());
  if ((!safeDetail || safeDetail === message) && !hasAction) {
    el.textContent = message;
  } else {
    const msgPara = document.createElement("p");
    msgPara.className = "alert-message";
    msgPara.textContent = message;
    el.appendChild(msgPara);

    if (hasAction) {
      const actionRow = document.createElement("div");
      actionRow.className = "alert-action-row";
      const actionBtn = document.createElement("button");
      actionBtn.type = "button";
      actionBtn.className = "alert-action-btn";
      actionBtn.textContent = action.label;
      actionBtn.addEventListener("click", () => {
        openByokDialog(actionBtn);
      });
      actionRow.appendChild(actionBtn);
      el.appendChild(actionRow);
    }

    if (safeDetail && safeDetail !== message) {
      const details = document.createElement("details");
      details.className = "alert-details";
      const summary = document.createElement("summary");
      summary.textContent = "Technical details";
      details.appendChild(summary);
      const detailPara = document.createElement("p");
      detailPara.className = "alert-detail-text";
      detailPara.textContent = safeDetail;
      details.appendChild(detailPara);
      el.appendChild(details);
    }
  }
  el.classList.remove("hidden");
}

function updateClearButtonVisibility() {
  if (!els.clearUrlBtn || !els.videoInput) return;
  const hasValue = Boolean(els.videoInput.value.trim()) && !els.videoInput.disabled;
  els.clearUrlBtn.classList.toggle("hidden", !hasValue);
}

function resizeChatInput() {
  if (!els.chatInput) return;
  const maxHeight = 140;
  const minHeight = 40;
  els.chatInput.style.height = "auto";
  const scrollH = Number(els.chatInput.scrollHeight) || minHeight;
  const nextHeight = Math.min(scrollH, maxHeight);
  els.chatInput.style.height = `${Math.max(minHeight, nextHeight)}px`;
  if (els.chatInput.style) {
    els.chatInput.style.overflowY = scrollH > maxHeight ? "auto" : "hidden";
  }
}

function announceChatStatus(message) {
  if (!els.chatLiveStatus) return;
  els.chatLiveStatus.textContent = message || "";
}

function showCopyFeedbackLabel(labelEl, statusText, resetDelayMs) {
  if (!labelEl) return;
  if (!labelEl.dataset.originalLabel) {
    labelEl.dataset.originalLabel = labelEl.textContent || "Copy";
  }
  if (labelEl._copyResetTimer !== undefined && labelEl._copyResetTimer !== null) {
    window.clearTimeout(labelEl._copyResetTimer);
  }
  labelEl.textContent = statusText;
  labelEl._copyResetTimer = window.setTimeout(() => {
    labelEl.textContent = labelEl.dataset.originalLabel || "Copy";
    labelEl._copyResetTimer = null;
  }, resetDelayMs);
}

async function copyTextWithFeedback(text, labelEl, resetDelayMs = 1600) {
  if (!text) return;
  if (labelEl && !labelEl.dataset.originalLabel) {
    labelEl.dataset.originalLabel = labelEl.textContent || "Copy";
  }
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const temp = document.createElement("textarea");
      temp.value = text;
      temp.setAttribute("readonly", "");
      temp.style.position = "fixed";
      temp.style.opacity = "0";
      document.body.appendChild(temp);
      temp.select();
      document.execCommand("copy");
      document.body.removeChild(temp);
    }
    showCopyFeedbackLabel(labelEl, "Copied", resetDelayMs);
  } catch {
    showCopyFeedbackLabel(labelEl, "Copy failed", resetDelayMs);
  }
}

function isValidNonNegativeNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function isValidNonNegativeInt(value) {
  return typeof value === "number" && Number.isInteger(value) && value >= 0;
}

function isValidPositiveInt(value) {
  return typeof value === "number" && Number.isInteger(value) && value >= 1;
}

function formatIntegerCount(value) {
  return value.toLocaleString("en-US");
}

function formatDurationClock(wholeSeconds) {
  const hours = Math.floor(wholeSeconds / 3600);
  const minutes = Math.floor((wholeSeconds % 3600) / 60);
  const seconds = wholeSeconds % 60;
  const paddedSec = String(seconds).padStart(2, "0");
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${paddedSec}`;
  }
  return `${minutes}:${paddedSec}`;
}

function formatTimestamp(seconds) {
  if (!isValidNonNegativeNumber(seconds)) {
    return "";
  }
  return formatDurationClock(Math.floor(seconds));
}

function buildTranscriptTimestampUrl(videoId, startSeconds) {
  if (typeof videoId !== "string" || !RAW_VIDEO_ID_RE.test(videoId.trim())) {
    return null;
  }
  if (!isValidNonNegativeNumber(startSeconds)) {
    return null;
  }
  const wholeSeconds = Math.floor(startSeconds);
  return `https://www.youtube.com/watch?v=${videoId.trim()}&t=${wholeSeconds}s`;
}

function sanitizeYouTubeSourceUrl(rawUrl) {
  if (typeof rawUrl !== "string") {
    return null;
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return null;
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (
    parsed.protocol !== "https:" ||
    parsed.username !== "" ||
    parsed.password !== "" ||
    parsed.hostname.toLowerCase() !== "www.youtube.com" ||
    parsed.port !== "" ||
    parsed.pathname !== "/watch" ||
    parsed.hash !== ""
  ) {
    return null;
  }
  const paramKeys = Array.from(parsed.searchParams.keys());
  if (paramKeys.length === 0 || !paramKeys.every((key) => key === "v" || key === "t")) {
    return null;
  }
  const videoIds = parsed.searchParams.getAll("v");
  const timestamps = parsed.searchParams.getAll("t");
  if (videoIds.length !== 1 || timestamps.length !== 1) {
    return null;
  }
  const videoId = videoIds[0];
  const timestampParam = timestamps[0];
  if (!RAW_VIDEO_ID_RE.test(videoId) || !/^\d+s$/.test(timestampParam)) {
    return null;
  }
  const seconds = Number(timestampParam.slice(0, -1));
  if (!Number.isSafeInteger(seconds) || seconds < 0) {
    return null;
  }
  return `https://www.youtube.com/watch?v=${videoId}&t=${seconds}s`;
}

function normalizeSummaryCoverage(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  const isSampledRaw = raw.is_sampled ?? raw.isSampled;
  if (typeof isSampledRaw !== "boolean") {
    return null;
  }
  const totalCharsRaw = raw.total_chars ?? raw.totalChars;
  const representedCharsRaw = raw.represented_chars ?? raw.representedChars;
  const windowCountRaw = raw.window_count ?? raw.windowCount;
  const coverageRatioRaw = raw.coverage_ratio ?? raw.coverageRatio;
  const coverageNoticeRaw = raw.coverage_notice ?? raw.coverageNotice;

  const totalChars = isValidNonNegativeInt(totalCharsRaw) ? totalCharsRaw : null;
  const representedChars = isValidNonNegativeInt(representedCharsRaw) ? representedCharsRaw : null;
  const windowCount = isValidNonNegativeInt(windowCountRaw) ? windowCountRaw : null;
  const coverageRatio =
    typeof coverageRatioRaw === "number" &&
      Number.isFinite(coverageRatioRaw) &&
      coverageRatioRaw >= 0 &&
      coverageRatioRaw <= 1
      ? coverageRatioRaw
      : null;
  const coverageNotice = typeof coverageNoticeRaw === "string" ? coverageNoticeRaw.trim() : "";

  return {
    totalChars,
    representedChars,
    isSampled: isSampledRaw,
    windowCount,
    coverageRatio,
    coverageNotice,
  };
}

function normalizeSourceRecord(raw, fallbackRank = 1) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  const rank = isValidPositiveInt(raw.rank) ? raw.rank : fallbackRank;
  const chunkIdRaw = raw.chunk_id ?? raw.chunkId;
  const chunkId = isValidNonNegativeInt(chunkIdRaw) ? chunkIdRaw : null;

  const videoIdRaw = raw.video_id ?? raw.videoId;
  const videoIdTrimmed = typeof videoIdRaw === "string" ? videoIdRaw.trim() : "";
  const videoId = RAW_VIDEO_ID_RE.test(videoIdTrimmed) ? videoIdTrimmed : null;

  const startRaw = raw.start_seconds ?? raw.startSeconds;
  const endRaw = raw.end_seconds ?? raw.endSeconds;
  let startSeconds = isValidNonNegativeNumber(startRaw) ? startRaw : null;
  let endSeconds = isValidNonNegativeNumber(endRaw) ? endRaw : null;

  const statusRaw = raw.timestamp_status ?? raw.timestampStatus;
  let timestampStatus =
    statusRaw === "available" && startSeconds !== null ? "available" : "unavailable";
  if (startSeconds !== null && endSeconds !== null && endSeconds < startSeconds) {
    timestampStatus = "unavailable";
    startSeconds = null;
    endSeconds = null;
  }

  const url = timestampStatus === "available" ? sanitizeYouTubeSourceUrl(raw.url) : null;
  const snippet = typeof raw.snippet === "string" ? raw.snippet : "";

  const charStartRaw = raw.char_start ?? raw.charStart;
  const charEndRaw = raw.char_end ?? raw.charEnd;
  let charStart = isValidNonNegativeInt(charStartRaw) ? charStartRaw : null;
  let charEnd = isValidNonNegativeInt(charEndRaw) ? charEndRaw : null;
  if (charStart !== null && charEnd !== null && charEnd < charStart) {
    charStart = null;
    charEnd = null;
  }

  const noteRaw = raw.alignment_note ?? raw.alignmentNote;
  const alignmentNote = typeof noteRaw === "string" && noteRaw.trim() ? noteRaw.trim() : null;

  return {
    rank,
    chunkId,
    videoId,
    startSeconds,
    endSeconds,
    timestampStatus,
    url,
    snippet,
    charStart,
    charEnd,
    alignmentNote,
  };
}

function normalizeSummaryStatus(rawStatus, summaryText = "") {
  if (rawStatus === "pending" || rawStatus === "completed" || rawStatus === "failed") {
    return rawStatus;
  }
  return typeof summaryText === "string" && summaryText.trim().length > 0
    ? "completed"
    : "failed";
}

function normalizeSummaryError(rawError) {
  return typeof rawError === "string" && rawError.trim() ? rawError.trim() : null;
}

function normalizeChatEntry(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  const role = raw.role === "user" ? "user" : raw.role === "ai" ? "ai" : null;
  if (!role) {
    return null;
  }
  const text = typeof raw.text === "string" ? raw.text : "";
  if (role === "user") {
    return { role: "user", text };
  }
  const sources = Array.isArray(raw.sources)
    ? raw.sources.map((item, idx) => normalizeSourceRecord(item, idx + 1)).filter(Boolean)
    : [];
  const basisRaw = raw.source_basis ?? raw.sourceBasis;
  const sourceBasis =
    typeof basisRaw === "string" && basisRaw.trim() ? basisRaw.trim() : "retrieved_context";
  const isAbstention = raw.isAbstention === true || raw.is_abstention === true;
  const historyTurnsRaw = raw.historyTurnsUsed ?? raw.history_turns_used;
  const historyTurnsUsed = isValidNonNegativeInt(historyTurnsRaw) ? historyTurnsRaw : null;
  const historyStatusRaw = raw.historyStatus ?? raw.history_status;
  const historyStatus =
    historyStatusRaw === "committed" || historyStatusRaw === "not_requested"
      ? historyStatusRaw
      : null;
  return {
    role: "ai",
    text,
    sources,
    sourceBasis,
    isAbstention,
    historyTurnsUsed,
    historyStatus,
  };
}

function saveSession() {
  if (!state.jobId) {
    window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
    return;
  }
  try {
    window.sessionStorage.setItem(
      SESSION_STORAGE_KEY,
      JSON.stringify({
        jobId: state.jobId,
        videoId: state.videoId,
        summaryCoverage: state.summaryCoverage,
        summaryStatus: state.summaryStatus,
        summaryError: state.summaryError,
        chatHistory: state.chatHistory,
      })
    );
  } catch {
    // Ignore storage quota restrictions cleanly.
  }
}

function loadSavedSession() {
  try {
    const raw = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.jobId !== "string") return null;
    const chatHistory = Array.isArray(parsed.chatHistory)
      ? parsed.chatHistory.map(normalizeChatEntry).filter(Boolean)
      : [];
    const savedStatus = parsed.summaryStatus;
    const summaryStatus =
      savedStatus === "pending" || savedStatus === "completed" || savedStatus === "failed"
        ? savedStatus
        : null;
    return {
      jobId: parsed.jobId,
      videoId: typeof parsed.videoId === "string" ? parsed.videoId : null,
      summaryCoverage: normalizeSummaryCoverage(parsed.summaryCoverage),
      summaryStatus,
      summaryError: normalizeSummaryError(parsed.summaryError),
      chatHistory,
    };
  } catch {
    return null;
  }
}

function stopPolling() {
  if (state.pollTimer !== null) {
    window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function setProcessingBusy(isBusy) {
  const busyValue = isBusy ? "true" : "false";
  if (els.processingSection) {
    els.processingSection.setAttribute("aria-busy", busyValue);
  }
  if (els.summaryPanel) {
    els.summaryPanel.setAttribute("aria-busy", busyValue);
  }
}

function formatElapsed(totalSeconds) {
  const safeSeconds = Math.max(0, Math.floor(totalSeconds));
  return formatDurationClock(safeSeconds);
}

function parseServerStartMs(createdAtIso) {
  if (typeof createdAtIso !== "string" || !createdAtIso.trim()) {
    return null;
  }
  const parsed = Date.parse(createdAtIso);
  if (Number.isNaN(parsed)) {
    return null;
  }
  const now = Date.now();
  if (parsed > now + 5000 || now - parsed > 24 * 60 * 60 * 1000) {
    return null;
  }
  return Math.min(parsed, now);
}

function setProcessingLiveHint(message) {
  if (!els.processingLiveHint || !els.processingLiveHintText) return;
  const text = (message || "").trim();
  if (!text) {
    if (els.processingLiveHintText.textContent !== "") {
      els.processingLiveHintText.textContent = "";
    }
    els.processingLiveHint.classList.add("hidden");
    return;
  }
  if (els.processingLiveHintText.textContent !== text) {
    els.processingLiveHintText.textContent = text;
  }
  els.processingLiveHint.classList.remove("hidden");
}

function updateStageLiveHint(status, stage) {
  if (stage === "preparing_assistant" && state.stageStartedAtMs !== null) {
    const stageElapsedSec = Math.floor((Date.now() - state.stageStartedAtMs) / 1000);
    if (stageElapsedSec >= STAGE5_SLOW_HINT_THRESHOLD_SEC) {
      setProcessingLiveHint(
        "Still generating the video summary — larger transcripts near the summary budget can take over a minute."
      );
      return;
    }
  }
  const hintKey = status === "queued" && stage === "validating_video" ? "queued" : stage;
  setProcessingLiveHint(STAGE_HINTS[hintKey] || "Processing video transcript pipeline...");
}

function renderElapsedTick() {
  if (state.processingStartedAtMs === null || !els.processingElapsed) {
    return;
  }
  const elapsedSec = Math.max(0, Math.floor((Date.now() - state.processingStartedAtMs) / 1000));
  els.processingElapsed.textContent = `Elapsed ${formatElapsed(elapsedSec)}`;
  els.processingElapsed.classList.remove("hidden");

  if (state.pollRetryCount === 0 && state.currentStage === "preparing_assistant") {
    updateStageLiveHint("processing", state.currentStage);
  }
}

function startElapsedTimer(createdAtIso = null) {
  const serverStartMs = parseServerStartMs(createdAtIso);
  if (state.processingStartedAtMs === null) {
    state.processingStartedAtMs = serverStartMs ?? Date.now();
    state.hasServerCreatedAt = serverStartMs !== null;
  } else if (serverStartMs !== null && !state.hasServerCreatedAt) {
    if (Math.abs(state.processingStartedAtMs - serverStartMs) > 2000) {
      state.processingStartedAtMs = serverStartMs;
    }
    state.hasServerCreatedAt = true;
  }

  if (state.stageStartedAtMs === null) {
    state.stageStartedAtMs = Date.now();
  }

  renderElapsedTick();
  if (state.elapsedTimer === null) {
    state.elapsedTimer = window.setInterval(renderElapsedTick, 1000);
  }
}

function stopElapsedTimer() {
  if (state.elapsedTimer !== null) {
    window.clearInterval(state.elapsedTimer);
    state.elapsedTimer = null;
  }
  state.processingStartedAtMs = null;
  state.hasServerCreatedAt = false;
  state.stageStartedAtMs = null;
  state.currentStage = null;
  if (els.processingElapsed) {
    els.processingElapsed.textContent = "";
    els.processingElapsed.classList.add("hidden");
  }
}

function getRetryTargetVideoInput() {
  const inputVal = els.videoInput ? els.videoInput.value.trim() : "";
  if (inputVal) {
    return inputVal;
  }
  return state.videoId || "";
}

function showProcessingRecoveryActions() {
  if (!els.processingActions) return;
  const target = getRetryTargetVideoInput();
  const hasRetryTarget = Boolean(target);
  const showSample = target !== SAMPLE_VIDEO_ID && state.videoId !== SAMPLE_VIDEO_ID;

  if (els.retryVideoBtn) {
    els.retryVideoBtn.classList.toggle("hidden", !hasRetryTarget);
    els.retryVideoBtn.disabled = !hasRetryTarget || state.isSubmittingVideo;
  }
  if (els.processingSampleBtn) {
    els.processingSampleBtn.classList.toggle("hidden", !showSample);
    els.processingSampleBtn.disabled = state.isSubmittingVideo;
  }
  els.processingActions.classList.toggle("hidden", !hasRetryTarget && !showSample);
}

function hideProcessingRecoveryActions() {
  if (!els.processingActions) return;
  els.processingActions.classList.add("hidden");
  if (els.retryVideoBtn) {
    els.retryVideoBtn.classList.add("hidden");
  }
  if (els.processingSampleBtn) {
    els.processingSampleBtn.classList.add("hidden");
  }
}

function focusErrorRecovery() {
  if (!state.shouldFocusErrorRecovery) return;
  state.shouldFocusErrorRecovery = false;
  if (els.retryVideoBtn && !els.retryVideoBtn.classList.contains("hidden")) {
    els.retryVideoBtn.focus();
  } else if (els.processingError && !els.processingError.classList.contains("hidden")) {
    els.processingError.focus();
  }
}

function setVideoSubmitting(isSubmitting) {
  state.isSubmittingVideo = isSubmitting;
  const ingestBlocked = isIngestQuotaBlocked();
  els.processBtn.disabled = isSubmitting || ingestBlocked;
  els.videoInput.disabled = isSubmitting;
  els.processSpinner.classList.toggle("hidden", !isSubmitting);
  els.processBtnLabel.textContent = isSubmitting ? "Preparing..." : "Analyze Video \u00A0\u2192";
  if (els.retryVideoBtn) {
    els.retryVideoBtn.disabled = isSubmitting || ingestBlocked || !getRetryTargetVideoInput();
  }
  if (els.processingSampleBtn) {
    els.processingSampleBtn.disabled = isSubmitting || ingestBlocked;
  }
  updateClearButtonVisibility();
  syncByokDialogState();
}

function setActiveView(viewName) {
  state.activeView = viewName;
  const isAuth = viewName === "auth";
  const isHome = viewName === "home";
  const isProcessing = viewName === "processing";
  const isWorkspace = viewName === "workspace";

  if (els.authSection) {
    els.authSection.classList.toggle("hidden", !isAuth);
  }
  if (els.homeSection) {
    els.homeSection.classList.toggle("hidden", !isHome);
  }
  if (els.processingSection) {
    els.processingSection.classList.toggle("hidden", !isProcessing);
  }
  if (els.workspaceSection) {
    els.workspaceSection.classList.toggle("hidden", !isWorkspace);
  }
  if (els.newSessionBtn) {
    els.newSessionBtn.classList.toggle("hidden", isAuth || isHome);
  }
  if (els.logoutBtn) {
    els.logoutBtn.classList.toggle(
      "hidden",
      state.authMode !== "passphrase" || state.isAuthenticated !== true
    );
  }
  if (els.exportMenuAnchor) {
    els.exportMenuAnchor.classList.toggle("hidden", !isWorkspace || !state.jobId);
  }
  if (!isWorkspace) {
    closeExportPopover({ restoreFocus: false });
  }
  if (document.body && document.body.classList) {
    document.body.classList.toggle("is-workspace-active", isWorkspace);
  }
  renderUsageUi();
}

function clearByokInputField() {
  if (els.byokKeyInput) {
    els.byokKeyInput.value = "";
    els.byokKeyInput.type = "password";
    if (typeof els.byokKeyInput.removeAttribute === "function") {
      els.byokKeyInput.removeAttribute("aria-invalid");
    }
  }
  if (els.byokToggleVisibilityBtn) {
    els.byokToggleVisibilityBtn.setAttribute("aria-pressed", "false");
    els.byokToggleVisibilityBtn.setAttribute("aria-label", "Show API key");
    els.byokToggleVisibilityBtn.textContent = "Show";
  }
}

function resetQuotaAndByokState() {
  state.quotaFetchToken += 1;
  if (state.quotaAbortController) {
    const controller = state.quotaAbortController;
    state.quotaAbortController = null;
    try {
      controller.abort();
    } catch {
      // Ignore abort errors during state reset.
    }
  }
  state.quotaInFlightPromise = null;
  state.quota = null;
  state.quotaStatus = "idle";
  state.lastQuotaRefreshAtMs = 0;
  state.usageDetailsOpen = false;
  state.byokHasKey = false;
  state.byokUpdatedAt = null;
  state.byokLoaded = false;
  state.byokMutating = false;
  clearQuotaRejectionOverrides();
  closeByokDialog({ restoreFocus: false });
  renderUsageUi();
}

function formatUsageSummaryParts(ingestEff, questionEff, isVisitorMode, isPassphraseMode) {
  const videoCount = formatPluralCount(ingestEff.remaining, "video", "videos");
  const questionCount = formatPluralCount(questionEff.remaining, "question", "questions");
  if (isVisitorMode || isPassphraseMode) {
    return `${videoCount} · ${questionCount} remaining`;
  }
  return `${videoCount} remaining · ${questionCount} remaining`;
}

function renderUsageDetailsRows(container, quota) {
  if (!container) return;
  container.replaceChildren();
  if (!quota) {
    const row = document.createElement("p");
    row.className = "usage-hint";
    row.textContent =
      state.quotaStatus === "unavailable"
        ? "Usage details are temporarily unavailable. The server still enforces limits per request."
        : "Loading usage details…";
    container.appendChild(row);
    return;
  }

  const addRow = (label, value) => {
    const row = document.createElement("div");
    row.className = "usage-detail-row";
    const labelEl = document.createElement("span");
    labelEl.className = "usage-detail-label";
    labelEl.textContent = label;
    const valueEl = document.createElement("span");
    valueEl.className = "usage-detail-value";
    valueEl.textContent = value;
    row.appendChild(labelEl);
    row.appendChild(valueEl);
    container.appendChild(row);
  };

  const modeText =
    quota.authKind === "passphrase"
      ? "Passphrase session (server key)"
      : quota.credentialSource === "visitor"
        ? "Your Gemini API key (session)"
        : "Free demo (server key)";
  addRow("Gemini key mode", modeText);

  if (quota.tierAApplies) {
    const sIngest = findQuotaDimension(quota.ingest, "session");
    const sQuestion = findQuotaDimension(quota.question, "session");
    if (sIngest && sQuestion) {
      addRow(
        "Demo session allowance",
        `${sIngest.remaining}/${sIngest.limit} ${sIngest.limit === 1 ? "video" : "videos"} · ${sQuestion.remaining}/${sQuestion.limit} questions left`
      );
    }
  }

  const ipIngest = findQuotaDimension(quota.ingest, "ip");
  const ipQuestion = findQuotaDimension(quota.question, "ip");
  if (ipIngest) {
    const wait = ipIngest.exhausted ? formatRetryWait(ipIngest.retryAfterSeconds) : "";
    const extra = wait ? ` (resets in ~${wait})` : "";
    addRow(
      "Network videos (rolling 24h)",
      `${ipIngest.remaining}/${ipIngest.limit} left${extra}`
    );
  }
  if (ipQuestion) {
    const wait = ipQuestion.exhausted ? formatRetryWait(ipQuestion.retryAfterSeconds) : "";
    const extra = wait ? ` (resets in ~${wait})` : "";
    addRow(
      "Network questions (rolling 24h)",
      `${ipQuestion.remaining}/${ipQuestion.limit} left${extra}`
    );
  }
}

function renderHintWithOptionalByok(el, message, showByokAction, actionLabel, isWarn = false) {
  if (!el) return;
  el.replaceChildren();
  if (!message) {
    el.classList.add("hidden");
    el.classList.remove("usage-hint--warn");
    return;
  }
  const textSpan = document.createElement("span");
  textSpan.textContent = message;
  el.appendChild(textSpan);
  if (showByokAction && isByokEligible()) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "usage-link-btn usage-link-btn--accent usage-hint-action";
    btn.textContent = actionLabel;
    btn.addEventListener("click", () => openByokDialog(btn));
    el.appendChild(btn);
  }
  el.classList.toggle("usage-hint--warn", Boolean(isWarn));
  el.classList.remove("hidden");
}

function buildExhaustionHint(opKey, eff) {
  if (!eff || eff.allowed) {
    return { message: "", offerByok: false, isWarn: false };
  }
  const code = eff.blockingReason;
  const waitText = formatRetryWait(eff.retryAfterSeconds);
  if (code === "session_ingest_exhausted") {
    const offerByok = shouldOfferByokAction(code);
    return {
      message: offerByok
        ? "You've used your free video for this session. Add your own Gemini API key to continue within network limits."
        : "You've used your free video for this session.",
      offerByok,
      isWarn: true,
    };
  }
  if (code === "session_question_exhausted") {
    const offerByok = shouldOfferByokAction(code);
    return {
      message: offerByok
        ? "You've used your free questions for this session. Add your own Gemini API key to continue within network limits."
        : "You've used your free questions for this session.",
      offerByok,
      isWarn: true,
    };
  }
  if (code === "ip_ingest_exhausted") {
    const retryPart = waitText ? ` Try again in about ${waitText}.` : "";
    return {
      message: `You've reached this network's video limit.${retryPart} A custom API key cannot bypass this limit.`,
      offerByok: false,
      isWarn: true,
    };
  }
  if (code === "ip_question_exhausted") {
    const retryPart = waitText ? ` Try again in about ${waitText}.` : "";
    return {
      message: `You've reached this network's question limit.${retryPart} A custom API key cannot bypass this limit.`,
      offerByok: false,
      isWarn: true,
    };
  }
  const label = opKey === "ingest" ? "Video processing" : "Questions";
  return {
    message: `${label} limit reached.`,
    offerByok: false,
    isWarn: true,
  };
}

function syncQuotaAwareControls() {
  const ingestBlocked = isIngestQuotaBlocked();
  if (els.processBtn) {
    els.processBtn.disabled = state.isSubmittingVideo || ingestBlocked;
  }
  if (els.retryVideoBtn) {
    els.retryVideoBtn.disabled =
      state.isSubmittingVideo || ingestBlocked || !getRetryTargetVideoInput();
  }
  if (els.processingSampleBtn) {
    els.processingSampleBtn.disabled = state.isSubmittingVideo || ingestBlocked;
  }

  const questionBlocked = isQuestionQuotaBlocked();
  const chatBaseDisabled = !state.jobId || state.isSendingQuestion || state.isResettingChat;
  if (els.chatInput) {
    els.chatInput.disabled = chatBaseDisabled;
  }
  if (els.chatSendBtn) {
    els.chatSendBtn.disabled = chatBaseDisabled || questionBlocked;
  }
  els.promptChips.forEach((chip) => {
    chip.disabled = chatBaseDisabled || questionBlocked;
  });
}

function renderUsageUi() {
  const isAuthed = state.isAuthenticated === true;
  const isPassphrase = state.authMode === "passphrase" || state.authKind === "passphrase";
  const byokEligible = isByokEligible();
  const isVisitorMode = byokEligible && state.byokHasKey;
  const ingestEff = getEffectiveOperationQuota("ingest");
  const questionEff = getEffectiveOperationQuota("question");
  const hasAnyExhaustion = Boolean((ingestEff && !ingestEff.allowed) || (questionEff && !questionEff.allowed));

  if (els.homeUsageBar) {
    const showHomeBar = isAuthed && state.activeView === "home";
    els.homeUsageBar.classList.toggle("hidden", !showHomeBar);
  }
  if (els.homeUsageBadge) {
    const badgeLabel = isVisitorMode
      ? "Your API key"
      : isPassphrase
        ? "Signed in"
        : "Free demo";
    els.homeUsageBadge.textContent = badgeLabel;
    els.homeUsageBadge.classList.toggle("usage-mode-label--byok", isVisitorMode);
    els.homeUsageBadge.classList.toggle(
      "usage-mode-label--limited",
      !isVisitorMode && hasAnyExhaustion
    );
  }
  if (els.homeUsageText) {
    if (ingestEff && questionEff) {
      let summary = formatUsageSummaryParts(ingestEff, questionEff, isVisitorMode, isPassphrase);
      const ipIngest = findQuotaDimension(state.quota && state.quota.ingest, "ip");
      const ipQuestion = findQuotaDimension(state.quota && state.quota.question, "ip");
      const ipConstrains =
        !isVisitorMode &&
        !isPassphrase &&
        ((ipIngest && ipIngest.exhausted && !ingestEff.allowed && ingestEff.blockingReason === "ip_ingest_exhausted") ||
          (ipQuestion && ipQuestion.exhausted && !questionEff.allowed && questionEff.blockingReason === "ip_question_exhausted"));
      if (ipConstrains) {
        summary += " · network limit active";
      }
      els.homeUsageText.textContent = summary;
    } else if (state.quotaStatus === "unavailable") {
      els.homeUsageText.textContent = "Usage information is temporarily unavailable.";
    } else {
      els.homeUsageText.textContent = "Checking usage…";
    }
  }
  if (els.homeUsageDetailsBtn) {
    els.homeUsageDetailsBtn.setAttribute("aria-expanded", state.usageDetailsOpen ? "true" : "false");
  }
  if (els.homeUsageDetails) {
    els.homeUsageDetails.classList.toggle("hidden", !state.usageDetailsOpen);
    if (state.usageDetailsOpen) {
      renderUsageDetailsRows(els.homeUsageDetails, state.quota);
    }
  }
  const ipIngestExhausted = isIpDimensionExhausted("ingest");
  const ipQuestionExhausted = isIpDimensionExhausted("question");
  const canShowHomeByok =
    byokEligible &&
    (state.byokHasKey || !(ipIngestExhausted && ipQuestionExhausted));
  const canShowWorkspaceByok =
    byokEligible &&
    (state.byokHasKey || !ipQuestionExhausted);
  const byokBtnText = state.byokHasKey ? "Manage API key" : "Use your own Gemini API key";
  if (els.homeByokBtn) {
    els.homeByokBtn.classList.toggle("hidden", !canShowHomeByok);
    els.homeByokBtn.textContent = byokBtnText;
  }

  const ingestHint = buildExhaustionHint("ingest", ingestEff);
  renderHintWithOptionalByok(
    els.homeUsageHint,
    isAuthed && state.activeView === "home" ? ingestHint.message : "",
    false,
    "Use your own Gemini API key",
    ingestHint.isWarn
  );

  if (els.workspaceUsageBar) {
    const showWorkspaceBar = isAuthed && state.activeView === "workspace";
    els.workspaceUsageBar.classList.toggle("hidden", !showWorkspaceBar);
  }
  if (els.workspaceUsageText) {
    if (questionEff) {
      const prefix = isVisitorMode ? "Your API key · " : isPassphrase ? "" : "Free demo · ";
      const qLabel = `${formatPluralCount(questionEff.remaining, "question", "questions")} remaining`;
      els.workspaceUsageText.textContent = `${prefix}${qLabel}`;
    } else if (state.quotaStatus === "unavailable") {
      els.workspaceUsageText.textContent = isVisitorMode
        ? "Your API key · usage unavailable"
        : "Usage unavailable";
    } else {
      els.workspaceUsageText.textContent = isVisitorMode ? "Your API key" : "Checking usage…";
    }
  }
  if (els.workspaceByokBtn) {
    els.workspaceByokBtn.classList.toggle("hidden", !canShowWorkspaceByok);
    els.workspaceByokBtn.textContent = byokBtnText;
  }

  const questionHint = buildExhaustionHint("question", questionEff);
  renderHintWithOptionalByok(
    els.chatQuotaHint,
    isAuthed && state.activeView === "workspace" ? questionHint.message : "",
    questionHint.offerByok,
    "Use your own Gemini API key",
    questionHint.isWarn
  );

  syncQuotaAwareControls();
  syncByokDialogState();
}

function getByokFocusableElements() {
  if (!els.byokDialog || typeof els.byokDialog.querySelectorAll !== "function") {
    return [];
  }
  return Array.from(
    els.byokDialog.querySelectorAll("button, a[href], input, select, textarea, [tabindex]")
  ).filter((node) => {
    if (!node || node.disabled) return false;
    if (node.classList && node.classList.contains("hidden")) return false;
    if (node.getAttribute && node.getAttribute("tabindex") === "-1") return false;
    if (node.parentNode && node.parentNode.classList && node.parentNode.classList.contains("hidden")) {
      return false;
    }
    return true;
  });
}

function syncByokDialogState() {
  if (!els.byokDialog) return;
  const localBusy = isLocalOperationActive();
  const controlsDisabled = state.byokMutating || localBusy || !isByokEligible();

  if (els.byokDialogTitle) {
    els.byokDialogTitle.textContent = state.byokHasKey
      ? "Manage API key"
      : "Use your own Gemini API key";
  }
  if (els.byokStatusLine) {
    els.byokStatusLine.classList.toggle("hidden", !state.byokHasKey);
    els.byokStatusLine.classList.toggle("byok-status-line--active", state.byokHasKey);
    els.byokStatusLine.textContent = state.byokHasKey
      ? "API key added for this session."
      : "";
  }
  if (els.byokDialogDesc) {
    els.byokDialogDesc.textContent = state.byokHasKey
      ? "Replace or remove the Gemini API key saved for this session."
      : "Continue analyzing videos and asking questions beyond your free session allowance.";
  }
  if (els.byokNotes) {
    const noteItems = state.byokHasKey
      ? [
          "Removing your key returns you to any remaining free demo allowance.",
          "Replacing your key does not reset existing usage.",
          "Google API charges may apply depending on your plan. Network limits still apply.",
        ]
      : [
          "Your key is held temporarily in server memory for this session.",
          "Google API charges may apply depending on your plan.",
          "Network limits still apply.",
        ];
    els.byokNotes.replaceChildren();
    for (const text of noteItems) {
      const li = document.createElement("li");
      li.textContent = text;
      els.byokNotes.appendChild(li);
    }
  }
  if (els.byokKeyInput) {
    els.byokKeyInput.disabled = controlsDisabled;
  }
  if (els.byokToggleVisibilityBtn) {
    els.byokToggleVisibilityBtn.disabled = controlsDisabled;
  }
  if (els.byokSaveBtn) {
    els.byokSaveBtn.disabled = controlsDisabled;
    els.byokSaveBtn.textContent = state.byokMutating
      ? "Saving…"
      : state.byokHasKey
        ? "Replace API key"
        : "Save API key";
  }
  if (els.byokRemoveBtn) {
    els.byokRemoveBtn.classList.toggle("hidden", !state.byokHasKey);
    els.byokRemoveBtn.disabled = controlsDisabled;
  }
  if (els.byokCancelBtn) {
    els.byokCancelBtn.disabled = state.byokMutating;
  }
  if (els.byokCloseBtn) {
    els.byokCloseBtn.disabled = state.byokMutating;
  }
  if (els.byokBusyNote) {
    if (localBusy) {
      els.byokBusyNote.textContent =
        "Finish or stop the current request before changing your API key.";
      els.byokBusyNote.classList.remove("hidden");
    } else {
      els.byokBusyNote.textContent = "";
      els.byokBusyNote.classList.add("hidden");
    }
  }
}

function openByokDialog(openerEl = null) {
  if (!els.byokModal || !isByokEligible()) {
    return;
  }
  state.byokOpenerEl =
    openerEl || (typeof document !== "undefined" ? document.activeElement : null);
  state.byokDialogOpen = true;
  clearByokInputField();
  showAlert(els.byokAlert, "");
  showAlert(els.byokFeedback, "");
  syncByokDialogState();
  els.byokModal.classList.remove("hidden");
  const focusTarget =
    els.byokKeyInput && !els.byokKeyInput.disabled
      ? els.byokKeyInput
      : els.byokCloseBtn || els.byokCancelBtn;
  if (focusTarget && typeof focusTarget.focus === "function") {
    focusTarget.focus();
  }
}

function closeByokDialog({ restoreFocus = true } = {}) {
  const wasOpen = state.byokDialogOpen;
  const opener = state.byokOpenerEl;
  state.byokDialogOpen = false;
  state.byokOpenerEl = null;
  clearByokInputField();
  showAlert(els.byokAlert, "");
  showAlert(els.byokFeedback, "");
  if (els.byokModal) {
    els.byokModal.classList.add("hidden");
  }
  if (
    wasOpen &&
    restoreFocus &&
    opener &&
    typeof opener.focus === "function" &&
    (!opener.classList || !opener.classList.contains("hidden"))
  ) {
    opener.focus();
  }
}

function trapByokDialogFocus(event) {
  if (!state.byokDialogOpen || event.key !== "Tab") {
    return;
  }
  const focusables = getByokFocusableElements();
  if (focusables.length === 0) {
    return;
  }
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  const active = typeof document !== "undefined" ? document.activeElement : null;
  if (event.shiftKey) {
    if (active === first || !focusables.includes(active)) {
      event.preventDefault();
      if (typeof last.focus === "function") last.focus();
    }
  } else if (active === last || !focusables.includes(active)) {
    event.preventDefault();
    if (typeof first.focus === "function") first.focus();
  }
}

function validateByokKeyFormat(candidate) {
  if (typeof candidate !== "string" || !candidate) {
    return "Please enter a Gemini API key.";
  }
  if (candidate.length < BYOK_MIN_KEY_CHARS || candidate.length > BYOK_MAX_KEY_CHARS) {
    return "Please enter a valid Gemini API key (20–256 characters, no spaces).";
  }
  if (BYOK_DISALLOWED_CHAR_RE.test(candidate)) {
    return "API keys cannot contain spaces or control characters.";
  }
  if (BYOK_KEY_PLACEHOLDERS.has(candidate.toLowerCase())) {
    return "Please enter your actual Gemini API key, not a placeholder.";
  }
  return null;
}

async function refreshByokStatus() {
  if (!isByokEligible()) {
    return false;
  }
  try {
    const response = await fetch("/api/auth/byok", { cache: "no-store" });
    if (response.status === 401) {
      handleUnauthenticatedSession("Your demo session expired. A fresh demo session is ready.");
      return false;
    }
    if (response.status === 403) {
      state.byokHasKey = false;
      state.byokUpdatedAt = null;
      state.byokLoaded = true;
      renderUsageUi();
      return false;
    }
    if (!response.ok) {
      return false;
    }
    const data = await response.json();
    if (data && typeof data.has_key === "boolean" && isByokEligible()) {
      state.byokHasKey = data.has_key;
      state.byokUpdatedAt = typeof data.updated_at === "string" ? data.updated_at : null;
      state.byokLoaded = true;
      renderUsageUi();
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

async function refreshQuota({ force = false } = {}) {
  if (state.isAuthenticated !== true) {
    return null;
  }
  if (state.quotaInFlightPromise && !force) {
    return state.quotaInFlightPromise;
  }
  if (state.quotaAbortController) {
    const prev = state.quotaAbortController;
    state.quotaAbortController = null;
    try {
      prev.abort();
    } catch {
      // Ignore abort errors when superseding a stale quota fetch.
    }
  }
  const token = ++state.quotaFetchToken;
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  state.quotaAbortController = controller;
  if (state.quotaStatus === "idle") {
    state.quotaStatus = "loading";
    renderUsageUi();
  }

  const runPromise = (async () => {
    try {
      const response = await fetch("/api/quota", {
        cache: "no-store",
        signal: controller ? controller.signal : undefined,
      });
      if (state.quotaFetchToken !== token || state.isAuthenticated !== true) {
        return null;
      }
      if (response.status === 401) {
        handleUnauthenticatedSession("Your session expired. Sign in to continue.");
        return null;
      }
      if (!response.ok) {
        state.quotaStatus = "unavailable";
        renderUsageUi();
        return null;
      }
      const raw = await response.json();
      if (state.quotaFetchToken !== token || state.isAuthenticated !== true) {
        return null;
      }
      const normalized = normalizeQuotaResponse(raw);
      if (!normalized) {
        state.quotaStatus = "unavailable";
        renderUsageUi();
        return null;
      }
      state.quota = normalized;
      state.quotaStatus = "ready";
      state.lastQuotaRefreshAtMs = Date.now();
      state.authRecoveryAttempts = 0;
      state.authKind = normalized.authKind;
      if (normalized.authKind === "anonymous") {
        state.byokHasKey = normalized.credentialSource === "visitor";
        state.byokLoaded = true;
      } else {
        state.byokHasKey = false;
        state.byokUpdatedAt = null;
      }
      const ingestOv = state.quotaRejectionOverrides.ingest;
      if (ingestOv && ingestOv.tokenFloor < token) {
        state.quotaRejectionOverrides.ingest = null;
      }
      const questionOv = state.quotaRejectionOverrides.question;
      if (questionOv && questionOv.tokenFloor < token) {
        state.quotaRejectionOverrides.question = null;
      }
      renderUsageUi();
      return normalized;
    } catch (err) {
      const isAborted =
        (err && err.name === "AbortError") ||
        (controller && controller.signal && controller.signal.aborted);
      if (isAborted || state.quotaFetchToken !== token || state.isAuthenticated !== true) {
        return null;
      }
      state.quotaStatus = "unavailable";
      renderUsageUi();
      return null;
    } finally {
      if (state.quotaAbortController === controller) {
        state.quotaAbortController = null;
      }
      if (state.quotaInFlightPromise === runPromise) {
        state.quotaInFlightPromise = null;
      }
    }
  })();

  state.quotaInFlightPromise = runPromise;
  return runPromise;
}

async function handleByokSubmit(event) {
  event.preventDefault();
  if (!isByokEligible() || state.byokMutating || isLocalOperationActive() || !els.byokKeyInput) {
    return;
  }
  const wasReplacing = state.byokHasKey;
  let candidateKey = els.byokKeyInput.value;
  clearByokInputField();
  showAlert(els.byokAlert, "");
  showAlert(els.byokFeedback, "");

  const validationError = validateByokKeyFormat(candidateKey);
  if (validationError) {
    candidateKey = "";
    if (els.byokKeyInput && typeof els.byokKeyInput.setAttribute === "function") {
      els.byokKeyInput.setAttribute("aria-invalid", "true");
    }
    showAlert(els.byokAlert, validationError);
    if (els.byokKeyInput && !els.byokKeyInput.disabled && typeof els.byokKeyInput.focus === "function") {
      els.byokKeyInput.focus();
    }
    return;
  }

  state.byokMutating = true;
  syncByokDialogState();

  try {
    const response = await fetch("/api/auth/byok", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: candidateKey }),
    });
    candidateKey = "";

    if (response.status === 401) {
      handleUnauthenticatedSession("Your demo session expired. Please try adding your key again if needed.");
      return;
    }
    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        "Could not save your API key. Please check the format and try again."
      );
      if (code === "invalid_request" || response.status === 422) {
        if (els.byokKeyInput && typeof els.byokKeyInput.setAttribute === "function") {
          els.byokKeyInput.setAttribute("aria-invalid", "true");
        }
        showAlert(
          els.byokAlert,
          "Please enter a valid Gemini API key (20–256 characters, no spaces or placeholders)."
        );
        return;
      }
      if (code === "byok_disabled" || response.status === 403) {
        state.byokHasKey = false;
        state.byokUpdatedAt = null;
        renderUsageUi();
      }
      const mapped = mapUserFacingError(detail, code, retryAfterSeconds);
      showAlert(els.byokAlert, mapped.message);
      return;
    }

    const data = await response.json();
    state.byokHasKey = Boolean(data && data.has_key === true);
    state.byokUpdatedAt = data && typeof data.updated_at === "string" ? data.updated_at : null;
    state.byokLoaded = true;
    state.authRecoveryAttempts = 0;
    clearQuotaRejectionOverrides();
    showAlert(els.inputAlert, "");
    showAlert(els.chatError, "");
    showAlert(
      els.byokFeedback,
      wasReplacing
        ? "API key replaced for this session."
        : "API key added for this session."
    );
    renderUsageUi();
    await refreshQuota({ force: true });
  } catch {
    showAlert(els.byokAlert, "Could not reach the server to save your API key. Please try again.");
  } finally {
    candidateKey = "";
    clearByokInputField();
    state.byokMutating = false;
    syncByokDialogState();
  }
}

async function handleByokRemoveClick() {
  if (!isByokEligible() || state.byokMutating || isLocalOperationActive() || !state.byokHasKey) {
    return;
  }
  clearByokInputField();
  showAlert(els.byokAlert, "");
  showAlert(els.byokFeedback, "");
  state.byokMutating = true;
  syncByokDialogState();

  try {
    const response = await fetch("/api/auth/byok", {
      method: "DELETE",
    });
    if (response.status === 401) {
      handleUnauthenticatedSession("Your demo session expired. A fresh demo session is ready.");
      return;
    }
    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        "Could not remove your API key right now. Please try again."
      );
      if (code === "byok_disabled" || response.status === 403) {
        state.byokHasKey = false;
        state.byokUpdatedAt = null;
        renderUsageUi();
      }
      const mapped = mapUserFacingError(detail, code, retryAfterSeconds);
      showAlert(els.byokAlert, mapped.message);
      return;
    }
    state.byokHasKey = false;
    state.byokUpdatedAt = null;
    state.byokLoaded = true;
    state.authRecoveryAttempts = 0;
    clearQuotaRejectionOverrides();
    showAlert(els.byokFeedback, "API key removed. Using your remaining free demo allowance.");
    renderUsageUi();
    await refreshQuota({ force: true });
  } catch {
    showAlert(els.byokAlert, "Could not reach the server to remove your API key. Please try again.");
  } finally {
    clearByokInputField();
    state.byokMutating = false;
    syncByokDialogState();
  }
}

function setAuthControlsBusy(busy) {
  state.isLoggingIn = Boolean(busy);
  if (els.authPassphraseInput) {
    els.authPassphraseInput.disabled = Boolean(busy) || !state.authConfigured;
  }
  if (els.authSubmitBtn) {
    els.authSubmitBtn.disabled = Boolean(busy) || !state.authConfigured;
  }
}

async function bootstrapAnonymousDemoSession(noticeMessage = "") {
  if (state.isBootstrappingAnonymous) {
    return false;
  }
  state.isBootstrappingAnonymous = true;
  try {
    const response = await fetch("/api/auth/anonymous", { method: "POST" });
    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        "Unable to start a demo session right now."
      );
      const mapped = mapUserFacingError(
        detail,
        response.status === 429 ? code || "rate_limit_exceeded" : code,
        retryAfterSeconds
      );
      state.isAuthenticated = false;
      setActiveView("home");
      showAlert(els.inputAlert, mapped.message, mapped.technicalDetail);
      return false;
    }
    const data = await response.json();
    if (data && data.authenticated === true) {
      state.isAuthenticated = true;
      state.authKind = data.auth_kind === "passphrase" ? "passphrase" : "anonymous";
      state.authConfigured = data.configured !== false;
      showAlert(els.authAlert, "");
      showAlert(els.inputAlert, "");
      setActiveView("home");
      if (noticeMessage) {
        showAlert(els.sessionNotice, noticeMessage);
      }
      if (els.videoInput && typeof els.videoInput.focus === "function") {
        els.videoInput.focus();
      }
      refreshQuota({ force: true });
      return true;
    }
    setActiveView("home");
    showAlert(els.inputAlert, "Unable to verify demo session. Please refresh and try again.");
    return false;
  } catch {
    setActiveView("home");
    showAlert(els.inputAlert, "Could not reach the server to initialize your demo session.");
    return false;
  } finally {
    state.isBootstrappingAnonymous = false;
  }
}

function handleUnauthenticatedSession(noticeMessage = "") {
  state.isAuthenticated = false;
  state.authKind = null;
  resetQuotaAndByokState();
  resetWorkspace(true);
  if (els.videoInput) {
    els.videoInput.value = "";
    updateClearButtonVisibility();
  }
  if (state.authMode === "public_demo") {
    if (state.authRecoveryAttempts >= 1) {
      setActiveView("home");
      showAlert(
        els.inputAlert,
        "Your demo session could not be restored automatically. Please refresh the page to try again."
      );
      return;
    }
    state.authRecoveryAttempts += 1;
    bootstrapAnonymousDemoSession(
      noticeMessage || "Your demo session expired. A fresh demo session is ready."
    );
    return;
  }
  if (els.authPassphraseInput) {
    els.authPassphraseInput.value = "";
  }
  if (els.logoutBtn) {
    els.logoutBtn.classList.add("hidden");
    els.logoutBtn.disabled = false;
  }
  setAuthControlsBusy(false);
  showAlert(els.authAlert, noticeMessage || "");
  setActiveView("auth");
  if (state.authConfigured && els.authPassphraseInput && typeof els.authPassphraseInput.focus === "function") {
    els.authPassphraseInput.focus();
  }
}

function isCompactWorkspaceViewport() {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(max-width: 850px)").matches
  );
}

function syncResponsiveTabSemantics() {
  const isCompactTabs = isCompactWorkspaceViewport();
  if (els.summarySubview) {
    els.summarySubview.setAttribute("role", "tabpanel");
    els.summarySubview.setAttribute(
      "aria-labelledby",
      isCompactTabs ? "tab-btn-summary" : "desktop-tab-summary"
    );
  }
  if (els.transcriptSubview) {
    els.transcriptSubview.setAttribute("role", "tabpanel");
    els.transcriptSubview.setAttribute(
      "aria-labelledby",
      isCompactTabs ? "tab-btn-transcript" : "desktop-tab-transcript"
    );
  }
  if (els.leftPanelSwitcher) {
    els.leftPanelSwitcher.setAttribute("aria-hidden", isCompactTabs ? "true" : "false");
  }
  if (els.chatPanel) {
    if (isCompactTabs) {
      els.chatPanel.setAttribute("role", "tabpanel");
      els.chatPanel.setAttribute("aria-labelledby", "tab-btn-chat");
    } else if (els.chatPanel.removeAttribute) {
      els.chatPanel.removeAttribute("role");
      els.chatPanel.removeAttribute("aria-labelledby");
    }
  }
}

function syncVisualViewportHeight() {
  if (typeof document === "undefined" || !document.documentElement || !document.documentElement.style) {
    return;
  }
  const vv = typeof window !== "undefined" ? window.visualViewport : null;
  if (vv && Number.isFinite(vv.height) && vv.height > 0) {
    document.documentElement.style.setProperty("--app-dvh", `${Math.round(vv.height)}px`);
  }
}

function syncStarterPromptsState(autoCollapseOnFirstTurn = false) {
  if (!els.starterPromptsDetails) return;
  const hasCompletedTurn = state.chatHistory.some((entry) => entry && entry.role === "ai");
  els.starterPromptsDetails.classList.toggle("is-collapsible", hasCompletedTurn);

  if (!hasCompletedTurn) {
    state.hasCollapsedSuggestionsOnce = false;
    els.starterPromptsDetails.open = true;
    els.starterPromptsDetails.setAttribute("open", "");
    if (els.starterPromptsSummary) {
      els.starterPromptsSummary.setAttribute("aria-expanded", "true");
    }
    return;
  }

  if (autoCollapseOnFirstTurn && !state.hasCollapsedSuggestionsOnce) {
    state.hasCollapsedSuggestionsOnce = true;
    els.starterPromptsDetails.open = false;
    if (typeof els.starterPromptsDetails.removeAttribute === "function") {
      els.starterPromptsDetails.removeAttribute("open");
    }
    if (els.starterPromptsSummary) {
      els.starterPromptsSummary.setAttribute("aria-expanded", "false");
    }
    return;
  }

  if (els.starterPromptsSummary) {
    const isOpen =
      Boolean(els.starterPromptsDetails.open) ||
      els.starterPromptsDetails.hasAttribute("open");
    els.starterPromptsSummary.setAttribute("aria-expanded", isOpen ? "true" : "false");
  }
}

function syncLeftPanelHeaderControls() {
  const showTranscript = state.activeLeftTab === "transcript";
  if (els.summaryCoverageBadge) {
    els.summaryCoverageBadge.classList.toggle("hidden", showTranscript);
  }
  if (els.copySummaryBtn) {
    const canCopySummary =
      !showTranscript && state.summaryStatus !== "failed" && state.summaryText.trim().length > 0;
    els.copySummaryBtn.classList.toggle("hidden", !canCopySummary);
  }
  if (els.transcriptMetaBadge) {
    const hasMeta = showTranscript && els.transcriptMetaBadge.textContent.trim().length > 0;
    els.transcriptMetaBadge.classList.toggle("hidden", !hasMeta);
  }
}

function setWorkspaceTab(tabName) {
  const nextTab =
    tabName === "chat" ? "chat" : tabName === "transcript" ? "transcript" : "summary";
  const prevTab = state.activeWorkspaceTab;
  const prevLeftTab = state.activeLeftTab;

  if (prevTab !== nextTab) {
    if (prevTab === "summary" && els.summaryBody) {
      state.summaryScrollTop = Number(els.summaryBody.scrollTop) || 0;
    } else if (prevTab === "transcript" && els.transcriptBody) {
      state.transcriptScrollTop = Number(els.transcriptBody.scrollTop) || 0;
    } else if (prevTab === "chat" && els.chatMessages) {
      state.chatScrollTop = Number(els.chatMessages.scrollTop) || 0;
    }
  }

  state.activeWorkspaceTab = nextTab;
  if (nextTab === "summary" || nextTab === "transcript") {
    if (prevLeftTab === "summary" && nextTab !== "summary" && els.summaryBody) {
      state.summaryScrollTop = Number(els.summaryBody.scrollTop) || 0;
    } else if (prevLeftTab === "transcript" && nextTab !== "transcript" && els.transcriptBody) {
      state.transcriptScrollTop = Number(els.transcriptBody.scrollTop) || 0;
    }
    state.activeLeftTab = nextTab;
  }

  const showMobileSummary = nextTab === "summary";
  const showMobileTranscript = nextTab === "transcript";
  const showMobileChat = nextTab === "chat";
  const showLeftSummary = state.activeLeftTab === "summary";
  const showLeftTranscript = state.activeLeftTab === "transcript";

  if (els.tabBtnSummary) {
    els.tabBtnSummary.classList.toggle("is-active", showMobileSummary);
    els.tabBtnSummary.setAttribute("aria-selected", showMobileSummary ? "true" : "false");
    els.tabBtnSummary.setAttribute("tabindex", showMobileSummary ? "0" : "-1");
  }
  if (els.tabBtnTranscript) {
    els.tabBtnTranscript.classList.toggle("is-active", showMobileTranscript);
    els.tabBtnTranscript.setAttribute("aria-selected", showMobileTranscript ? "true" : "false");
    els.tabBtnTranscript.setAttribute("tabindex", showMobileTranscript ? "0" : "-1");
  }
  if (els.tabBtnChat) {
    els.tabBtnChat.classList.toggle("is-active", showMobileChat);
    els.tabBtnChat.setAttribute("aria-selected", showMobileChat ? "true" : "false");
    els.tabBtnChat.setAttribute("tabindex", showMobileChat ? "0" : "-1");
  }
  if (els.desktopTabSummary) {
    els.desktopTabSummary.classList.toggle("is-active", showLeftSummary);
    els.desktopTabSummary.setAttribute("aria-selected", showLeftSummary ? "true" : "false");
    els.desktopTabSummary.setAttribute("tabindex", showLeftSummary ? "0" : "-1");
  }
  if (els.desktopTabTranscript) {
    els.desktopTabTranscript.classList.toggle("is-active", showLeftTranscript);
    els.desktopTabTranscript.setAttribute("aria-selected", showLeftTranscript ? "true" : "false");
    els.desktopTabTranscript.setAttribute("tabindex", showLeftTranscript ? "0" : "-1");
  }
  if (els.summaryPanel) {
    els.summaryPanel.classList.toggle("is-tab-active", !showMobileChat);
  }
  if (els.summarySubview) {
    els.summarySubview.classList.toggle("hidden", !showLeftSummary);
  }
  if (els.transcriptSubview) {
    els.transcriptSubview.classList.toggle("hidden", !showLeftTranscript);
  }
  if (els.chatPanel) {
    els.chatPanel.classList.toggle("is-tab-active", showMobileChat);
  }

  syncLeftPanelHeaderControls();
  syncResponsiveTabSemantics();

  if (showLeftSummary && els.summaryBody) {
    if ((Number(els.summaryBody.scrollTop) || 0) === 0 && state.summaryScrollTop > 0) {
      els.summaryBody.scrollTop = state.summaryScrollTop;
    } else {
      state.summaryScrollTop = Number(els.summaryBody.scrollTop) || 0;
    }
  } else if (showLeftTranscript) {
    if (els.transcriptBody) {
      if ((Number(els.transcriptBody.scrollTop) || 0) === 0 && state.transcriptScrollTop > 0) {
        els.transcriptBody.scrollTop = state.transcriptScrollTop;
      } else {
        state.transcriptScrollTop = Number(els.transcriptBody.scrollTop) || 0;
      }
    }
    if (state.jobId) {
      ensureTranscriptLoaded();
    }
    if (state.transcriptHasMatchFocus && state.transcriptActiveMarkEl) {
      reconcileActiveTranscriptMatchPosition();
    }
  }

  if (showMobileChat && els.chatMessages) {
    if ((Number(els.chatMessages.scrollTop) || 0) === 0 && state.chatScrollTop > 0) {
      els.chatMessages.scrollTop = state.chatScrollTop;
    } else {
      state.chatScrollTop = Number(els.chatMessages.scrollTop) || 0;
    }
    updateJumpToLatestButton();
  }
}

function sanitizeWorkspaceThumbnailUrl(rawUrl) {
  if (typeof rawUrl !== "string") {
    return null;
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return null;
  }
  if (
    (trimmed.startsWith("/static/") || trimmed.startsWith("/__qa/")) &&
    !trimmed.startsWith("//") &&
    !/[\s<>"'`\\]/.test(trimmed)
  ) {
    return trimmed;
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (
    parsed.protocol !== "https:" ||
    parsed.username !== "" ||
    parsed.password !== "" ||
    parsed.port !== ""
  ) {
    return null;
  }
  const host = parsed.hostname.toLowerCase();
  if (!ALLOWED_THUMBNAIL_HOSTS.has(host)) {
    return null;
  }
  return `https://${host}${parsed.pathname}${parsed.search}`;
}

function normalizeVideoMetadata(rawMeta) {
  if (!rawMeta || typeof rawMeta !== "object" || Array.isArray(rawMeta)) {
    return null;
  }
  const rawStatus = rawMeta.metadata_status ?? rawMeta.metadataStatus;
  const metadataStatus =
    rawStatus === "pending" ||
      rawStatus === "available" ||
      rawStatus === "partial" ||
      rawStatus === "unavailable"
      ? rawStatus
      : "unavailable";
  const title =
    typeof rawMeta.title === "string" && rawMeta.title.trim() ? rawMeta.title.trim() : null;
  const rawChannel = rawMeta.channel_name ?? rawMeta.channelName ?? rawMeta.channel;
  const channelName =
    typeof rawChannel === "string" && rawChannel.trim() ? rawChannel.trim() : null;
  const rawThumb = rawMeta.thumbnail_url ?? rawMeta.thumbnailUrl;
  const thumbnailUrl = sanitizeWorkspaceThumbnailUrl(rawThumb);
  return {
    metadataStatus,
    title,
    channelName,
    thumbnailUrl,
  };
}

function applyWorkspaceThumbnailUrl(candidateUrl) {
  if (!els.workspaceThumb) return;
  const targetUrl = candidateUrl || DEFAULT_FALLBACK_THUMB_PATH;
  if (state.appliedThumbUrl === targetUrl) {
    return;
  }
  state.appliedThumbUrl = targetUrl;
  els.workspaceThumb.src = targetUrl;
}

function renderWorkspaceIdentity(videoId, statusPayload = null) {
  const known = videoId && KNOWN_EXAMPLE_VIDEOS[videoId] ? KNOWN_EXAMPLE_VIDEOS[videoId] : null;
  const payloadMeta =
    statusPayload && statusPayload.metadata
      ? normalizeVideoMetadata(statusPayload.metadata)
      : state.videoMetadata;
  const legacyTitle =
    statusPayload && typeof statusPayload.title === "string" && statusPayload.title.trim()
      ? statusPayload.title.trim()
      : "";
  const legacyChannel =
    statusPayload && typeof statusPayload.channel === "string" && statusPayload.channel.trim()
      ? statusPayload.channel.trim()
      : "";

  const resolvedTitle =
    (payloadMeta && payloadMeta.title) || legacyTitle || (known ? known.title : "YouTube video");
  const resolvedChannel =
    (payloadMeta && payloadMeta.channelName) || legacyChannel || (known ? known.channel : "");

  const hasMeaningfulTitle = Boolean(resolvedTitle && resolvedTitle !== "YouTube video");
  const metaParts = [];
  if (known && known.category) {
    metaParts.push(known.category);
  }
  if (resolvedChannel) {
    metaParts.push(resolvedChannel);
  }
  if (known && known.durationLabel) {
    metaParts.push(known.durationLabel);
  } else if (videoId && (!hasMeaningfulTitle || !resolvedChannel)) {
    metaParts.push(`Video ID: ${videoId}`);
  }

  if (els.workspaceVideoTitle) {
    els.workspaceVideoTitle.textContent = resolvedTitle;
    els.workspaceVideoTitle.title = videoId ? resolvedTitle : "";
  }
  if (els.workspaceVideoMeta) {
    els.workspaceVideoMeta.textContent = metaParts.join(" · ");
  }

  const fallbackThumb = known ? known.artPath : DEFAULT_FALLBACK_THUMB_PATH;
  const metaThumb = payloadMeta ? payloadMeta.thumbnailUrl : null;
  const chosenThumb =
    metaThumb && !state.failedThumbUrls.has(metaThumb) ? metaThumb : fallbackThumb;
  applyWorkspaceThumbnailUrl(chosenThumb);

  if (els.workspaceVideoLink) {
    if (videoId) {
      els.workspaceVideoLink.href = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;
      els.workspaceVideoLink.classList.remove("hidden");
    } else {
      els.workspaceVideoLink.href = "#";
      els.workspaceVideoLink.classList.add("hidden");
    }
  }
}

function stopMetadataRefresh() {
  if (state.metadataPollTimer !== null) {
    window.clearTimeout(state.metadataPollTimer);
    state.metadataPollTimer = null;
  }
  if (state.metadataFetchController) {
    const controller = state.metadataFetchController;
    state.metadataFetchController = null;
    controller.abort();
  }
}

function scheduleBoundedMetadataRefresh(jobId, attempt = 0) {
  if (!jobId || state.jobId !== jobId || attempt >= METADATA_REFRESH_DELAYS_MS.length) {
    return;
  }
  if (state.metadataPollTimer !== null) {
    window.clearTimeout(state.metadataPollTimer);
    state.metadataPollTimer = null;
  }
  const token = ++state.metadataFetchToken;
  const delayMs = METADATA_REFRESH_DELAYS_MS[attempt];
  state.metadataPollTimer = window.setTimeout(async () => {
    state.metadataPollTimer = null;
    if (state.jobId !== jobId || state.metadataFetchToken !== token) {
      return;
    }
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    state.metadataFetchController = controller;
    try {
      const response = await fetch(`/api/videos/${encodeURIComponent(jobId)}/metadata`, {
        cache: "no-store",
        signal: controller ? controller.signal : undefined,
      });
      if (state.jobId !== jobId || state.metadataFetchToken !== token) {
        return;
      }
      if (response.status === 401) {
        handleUnauthenticatedSession("Your session expired. Sign in to continue.");
        return;
      }
      if (!response.ok) {
        if (response.status === 404 || response.status === 429) {
          return;
        }
        scheduleBoundedMetadataRefresh(jobId, attempt + 1);
        return;
      }
      const rawMeta = await response.json();
      if (state.jobId !== jobId || state.metadataFetchToken !== token) {
        return;
      }
      const normalized = normalizeVideoMetadata(rawMeta);
      if (normalized) {
        state.videoMetadata = normalized;
        renderWorkspaceIdentity(state.videoId, { metadata: normalized });
        saveSession();
        if (normalized.metadataStatus === "pending") {
          scheduleBoundedMetadataRefresh(jobId, attempt + 1);
        }
      }
    } catch (err) {
      const isAborted =
        (err && err.name === "AbortError") ||
        (controller && controller.signal && controller.signal.aborted);
      if (isAborted || state.jobId !== jobId || state.metadataFetchToken !== token) {
        return;
      }
      scheduleBoundedMetadataRefresh(jobId, attempt + 1);
    } finally {
      if (state.metadataFetchController === controller) {
        state.metadataFetchController = null;
      }
    }
  }, delayMs);
}

function abortActiveChatStream() {
  if (!state.chatAbortController) {
    return;
  }
  const controller = state.chatAbortController;
  state.chatAbortController = null;
  controller.abort();
}

function updateClearChatButton() {
  if (!els.clearChatBtn) return;
  const hasHistory = Boolean(state.jobId) && state.chatHistory.length > 0;
  els.clearChatBtn.classList.toggle("hidden", !hasHistory);
  els.clearChatBtn.disabled = !hasHistory || state.isResettingChat;
}

function setChatEnabled(enabled) {
  const baseDisabled = !enabled || state.isSendingQuestion || state.isResettingChat;
  const questionBlocked = isQuestionQuotaBlocked();
  els.chatInput.disabled = baseDisabled;
  els.chatSendBtn.disabled = baseDisabled || questionBlocked;
  els.promptChips.forEach((chip) => {
    chip.disabled = baseDisabled || questionBlocked;
  });
  updateClearChatButton();
  syncByokDialogState();
}

function setChatSending(sending) {
  state.isSendingQuestion = sending;
  els.chatSpinner.classList.toggle("hidden", !sending);
  els.chatSendLabel.textContent = sending ? "Thinking..." : "Send \u2191";
  if (els.stopStreamBtn) {
    const canStop = sending && Boolean(state.chatAbortController);
    els.stopStreamBtn.classList.toggle("hidden", !canStop);
    els.stopStreamBtn.disabled = !canStop;
  }
  if (els.chatMessages) {
    els.chatMessages.setAttribute("aria-busy", sending ? "true" : "false");
  }
  setChatEnabled(Boolean(state.jobId));
}

function abortTranscriptFetch() {
  if (state.transcriptFetchController) {
    const controller = state.transcriptFetchController;
    state.transcriptFetchController = null;
    controller.abort();
  }
}

function normalizeTranscriptPayload(raw, fallbackJobId, fallbackVideoId) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("Received an invalid transcript response.");
  }
  const jobId = typeof raw.job_id === "string" && raw.job_id.trim() ? raw.job_id.trim() : fallbackJobId;
  const videoIdRaw =
    typeof raw.video_id === "string" && RAW_VIDEO_ID_RE.test(raw.video_id.trim())
      ? raw.video_id.trim()
      : fallbackVideoId;
  const statusRaw = raw.transcript_status;
  const transcriptStatus =
    statusRaw === "timestamped" || statusRaw === "text_only" || statusRaw === "unavailable"
      ? statusRaw
      : "unavailable";
  const language =
    typeof raw.language === "string" && raw.language.trim() ? raw.language.trim() : null;
  const languageCode =
    typeof raw.language_code === "string" && raw.language_code.trim()
      ? raw.language_code.trim()
      : null;
  const isGenerated = typeof raw.is_generated === "boolean" ? raw.is_generated : null;
  const transcriptEndSeconds = isValidNonNegativeNumber(raw.transcript_end_seconds)
    ? raw.transcript_end_seconds
    : null;
  const rawSegments = Array.isArray(raw.segments) ? raw.segments : [];
  const segments = [];
  for (let i = 0; i < rawSegments.length; i += 1) {
    const item = rawSegments[i];
    if (!item || typeof item !== "object") continue;
    const text = typeof item.text === "string" ? item.text : "";
    if (!text.trim()) continue;
    const index = isValidNonNegativeInt(item.index) ? item.index : i;
    const startSeconds =
      transcriptStatus === "timestamped" && isValidNonNegativeNumber(item.start_seconds)
        ? item.start_seconds
        : null;
    const endSeconds =
      startSeconds !== null &&
        isValidNonNegativeNumber(item.end_seconds) &&
        item.end_seconds >= startSeconds
        ? item.end_seconds
        : null;
    segments.push({ index, text, startSeconds, endSeconds });
  }
  return {
    jobId,
    videoId: videoIdRaw,
    transcriptStatus: segments.length === 0 ? "unavailable" : transcriptStatus,
    language,
    languageCode,
    isGenerated,
    totalSegments: segments.length,
    transcriptEndSeconds,
    segments,
  };
}

function updateTranscriptMetaBadge(payload) {
  if (!els.transcriptMetaBadge) return;
  if (!payload) {
    els.transcriptMetaBadge.textContent = "";
    els.transcriptMetaBadge.title = "";
    syncLeftPanelHeaderControls();
    return;
  }
  const parts = [];
  const languageLabel =
    typeof ClipSenseExport !== "undefined" &&
      typeof ClipSenseExport.formatTranscriptLanguageLabel === "function"
      ? ClipSenseExport.formatTranscriptLanguageLabel(payload.language, payload.languageCode)
      : payload.language || payload.languageCode || "";
  if (languageLabel) {
    parts.push(languageLabel);
  }
  if (payload.isGenerated === true) {
    parts.push("Auto-generated");
  }
  if (payload.transcriptStatus === "text_only") {
    parts.push("Text only");
  } else if (payload.totalSegments > 0) {
    const segLabel = payload.totalSegments === 1 ? "segment" : "segments";
    parts.push(`${formatIntegerCount(payload.totalSegments)} ${segLabel}`);
  }
  els.transcriptMetaBadge.textContent = parts.join(" · ");
  els.transcriptMetaBadge.title =
    payload.transcriptStatus === "text_only"
      ? "Plain-text transcript without segment timestamps."
      : "Original caption track metadata retained from ingestion.";
  syncLeftPanelHeaderControls();
}

function updateTranscriptSearchControls() {
  const isReady =
    state.transcriptStatus === "ready" &&
    Boolean(state.transcriptPayload) &&
    state.transcriptPayload.segments.length > 0;
  const query = state.transcriptQuery;
  const hasQuery = query.trim().length > 0;
  const totalMatches = state.transcriptMatches.length;

  if (els.transcriptSearchInput) {
    els.transcriptSearchInput.disabled = !isReady;
  }
  if (els.transcriptClearBtn) {
    els.transcriptClearBtn.classList.toggle("hidden", !query.length);
    els.transcriptClearBtn.disabled = !isReady || !query.length;
  }
  if (els.transcriptPrevBtn) {
    els.transcriptPrevBtn.disabled = !isReady || totalMatches === 0;
  }
  if (els.transcriptNextBtn) {
    els.transcriptNextBtn.disabled = !isReady || totalMatches === 0;
  }
  if (els.transcriptSearchCount) {
    if (!hasQuery) {
      els.transcriptSearchCount.textContent = "";
    } else if (totalMatches === 0) {
      els.transcriptSearchCount.textContent = "0 matches";
    } else {
      const displayPos =
        state.transcriptActiveMatchIndex >= 0 ? state.transcriptActiveMatchIndex + 1 : 1;
      els.transcriptSearchCount.textContent = `${displayPos} of ${formatIntegerCount(totalMatches)}`;
    }
  }
  if (els.transcriptSearchStatus) {
    if (isReady && hasQuery && totalMatches === 0) {
      els.transcriptSearchStatus.textContent = `No matches for "${query.trim()}".`;
      els.transcriptSearchStatus.classList.remove("hidden");
    } else if (isReady && state.transcriptPayload.transcriptStatus === "text_only") {
      els.transcriptSearchStatus.textContent =
        "Plain-text transcript loaded (timestamps are unavailable for this source).";
      els.transcriptSearchStatus.classList.remove("hidden");
    } else {
      els.transcriptSearchStatus.textContent = "";
      els.transcriptSearchStatus.classList.add("hidden");
    }
  }
}

function findSubstringMatchRanges(rawText, lowerText, rawQuery, lowerQuery) {
  if (!lowerQuery) return [];
  const ranges = [];
  if (rawText.length === lowerText.length) {
    let from = 0;
    const step = lowerQuery.length;
    while (from <= lowerText.length - step) {
      const hit = lowerText.indexOf(lowerQuery, from);
      if (hit === -1) break;
      ranges.push([hit, hit + step]);
      from = hit + step;
    }
    return ranges;
  }
  // Fallback preserving exact UTF-16 code unit slices if locale case folding alters length.
  const chars = Array.from(rawText);
  let fold = "";
  const charStarts = [];
  const unitEnds = [];
  let unitCursor = 0;
  for (const ch of chars) {
    const foldedCh = ch.toLocaleLowerCase();
    const startFoldIdx = fold.length;
    fold += foldedCh;
    for (let k = startFoldIdx; k < fold.length; k += 1) {
      charStarts[k] = unitCursor;
      unitEnds[k] = unitCursor + ch.length;
    }
    unitCursor += ch.length;
  }
  let from = 0;
  const qLen = lowerQuery.length;
  while (from <= fold.length - qLen) {
    const hit = fold.indexOf(lowerQuery, from);
    if (hit === -1) break;
    const rawStart = charStarts[hit];
    const rawEnd = unitEnds[hit + qLen - 1];
    if (typeof rawStart === "number" && typeof rawEnd === "number" && rawEnd > rawStart) {
      ranges.push([rawStart, rawEnd]);
    }
    from = hit + qLen;
  }
  return ranges;
}

function renderTranscriptSegmentTextNodes(rowRef, segRanges, activeMatchOffset, queryMatchOffsetBase) {
  const textEl = rowRef.textEl;
  const rawText = rowRef.rawText;
  if (!segRanges || segRanges.length === 0) {
    textEl.textContent = rawText;
    rowRef.markEls = [];
    return;
  }
  textEl.replaceChildren();
  const markEls = [];
  let cursor = 0;
  for (let i = 0; i < segRanges.length; i += 1) {
    const [start, end] = segRanges[i];
    if (start > cursor) {
      textEl.appendChild(document.createTextNode(rawText.slice(cursor, start)));
    }
    const mark = document.createElement("mark");
    const isActive = queryMatchOffsetBase + i === activeMatchOffset;
    mark.className = isActive ? "transcript-mark is-active" : "transcript-mark";
    mark.textContent = rawText.slice(start, end);
    textEl.appendChild(mark);
    markEls.push(mark);
    if (isActive) {
      state.transcriptActiveMarkEl = mark;
    }
    cursor = end;
  }
  if (cursor < rawText.length) {
    textEl.appendChild(document.createTextNode(rawText.slice(cursor)));
  }
  rowRef.markEls = markEls;
}

function scrollTranscriptElementToMiddle(targetEl) {
  const container = els.transcriptBody;
  if (!container || !targetEl) return;
  state.transcriptProgrammaticScrollUntilMs = Date.now() + 220;
  if (
    typeof container.getBoundingClientRect === "function" &&
    typeof targetEl.getBoundingClientRect === "function"
  ) {
    const cRect = container.getBoundingClientRect();
    const tRect = targetEl.getBoundingClientRect();
    if (cRect.height > 0) {
      const currentTop = Number(container.scrollTop) || 0;
      const relativeTop = tRect.top - cRect.top + currentTop;
      const desiredTop = Math.max(0, relativeTop - (cRect.height * 0.42 - tRect.height * 0.5));
      container.scrollTop = desiredTop;
      state.transcriptScrollTop = Number(container.scrollTop) || 0;
      return;
    }
  }
  if (typeof targetEl.scrollIntoView === "function") {
    targetEl.scrollIntoView({ block: "center" });
  }
}

function reconcileActiveTranscriptMatchPosition() {
  const container = els.transcriptBody;
  const markEl = state.transcriptActiveMarkEl;
  if (!container || !markEl || !state.transcriptHasMatchFocus) {
    return;
  }
  if (
    typeof container.getBoundingClientRect !== "function" ||
    typeof markEl.getBoundingClientRect !== "function"
  ) {
    return;
  }
  const cRect = container.getBoundingClientRect();
  const mRect = markEl.getBoundingClientRect();
  if (cRect.height <= 0) return;
  const margin = Math.min(32, cRect.height * 0.15);
  const clippedTop = mRect.top < cRect.top + margin;
  const clippedBottom = mRect.bottom > cRect.bottom - margin;
  if (clippedTop || clippedBottom) {
    scrollTranscriptElementToMiddle(markEl);
  }
}

function focusActiveTranscriptMatch(scrollToMatch = true) {
  if (state.transcriptActiveMarkEl && state.transcriptActiveMarkEl.classList) {
    state.transcriptActiveMarkEl.classList.remove("is-active");
    state.transcriptActiveMarkEl = null;
  }
  if (
    state.transcriptActiveMatchIndex < 0 ||
    state.transcriptActiveMatchIndex >= state.transcriptMatches.length
  ) {
    state.transcriptHasMatchFocus = false;
    updateTranscriptSearchControls();
    return;
  }
  const match = state.transcriptMatches[state.transcriptActiveMatchIndex];
  const rowRef = state.transcriptRowRefs[match.segIdx];
  const markEl = rowRef && Array.isArray(rowRef.markEls) ? rowRef.markEls[match.occIdx] : null;
  if (markEl) {
    markEl.classList.add("is-active");
    state.transcriptActiveMarkEl = markEl;
    if (scrollToMatch) {
      state.transcriptHasMatchFocus = true;
      scrollTranscriptElementToMiddle(markEl);
    }
  } else if (scrollToMatch && rowRef && rowRef.rowEl) {
    state.transcriptHasMatchFocus = true;
    scrollTranscriptElementToMiddle(rowRef.rowEl);
  }
  updateTranscriptSearchControls();
}

function applyTranscriptSearch(rawQuery) {
  state.transcriptQuery = typeof rawQuery === "string" ? rawQuery : "";
  const trimmed = state.transcriptQuery.trim();
  const prevTouched = state.transcriptTouchedSegments;
  const nextTouched = new Set();
  state.transcriptActiveMarkEl = null;

  if (!trimmed || state.transcriptStatus !== "ready" || !state.transcriptPayload) {
    for (const segIdx of prevTouched) {
      const rowRef = state.transcriptRowRefs[segIdx];
      if (rowRef) {
        rowRef.textEl.textContent = rowRef.rawText;
        rowRef.markEls = [];
      }
    }
    state.transcriptTouchedSegments = nextTouched;
    state.transcriptMatches = [];
    state.transcriptActiveMatchIndex = -1;
    state.transcriptHasMatchFocus = false;
    updateTranscriptSearchControls();
    return;
  }

  const lowerQuery = trimmed.toLocaleLowerCase();
  const matches = [];
  const rangesBySegment = new Map();

  for (let segIdx = 0; segIdx < state.transcriptRowRefs.length; segIdx += 1) {
    const rowRef = state.transcriptRowRefs[segIdx];
    const lowerText = state.transcriptLowerTexts[segIdx] || "";
    const segRanges = findSubstringMatchRanges(rowRef.rawText, lowerText, trimmed, lowerQuery);
    if (segRanges.length > 0) {
      const baseIndex = matches.length;
      for (let occIdx = 0; occIdx < segRanges.length; occIdx += 1) {
        matches.push({ segIdx, occIdx });
      }
      rangesBySegment.set(segIdx, { segRanges, baseIndex });
      nextTouched.add(segIdx);
    }
  }

  state.transcriptMatches = matches;
  state.transcriptActiveMatchIndex = matches.length > 0 ? 0 : -1;

  for (const segIdx of prevTouched) {
    if (!nextTouched.has(segIdx)) {
      const rowRef = state.transcriptRowRefs[segIdx];
      if (rowRef) {
        rowRef.textEl.textContent = rowRef.rawText;
        rowRef.markEls = [];
      }
    }
  }
  for (const [segIdx, info] of rangesBySegment.entries()) {
    const rowRef = state.transcriptRowRefs[segIdx];
    if (rowRef) {
      renderTranscriptSegmentTextNodes(
        rowRef,
        info.segRanges,
        state.transcriptActiveMatchIndex,
        info.baseIndex
      );
    }
  }

  state.transcriptTouchedSegments = nextTouched;
  if (matches.length > 0) {
    focusActiveTranscriptMatch(true);
  } else {
    updateTranscriptSearchControls();
  }
}

function stepTranscriptMatch(delta) {
  const total = state.transcriptMatches.length;
  if (total === 0) return;
  const current = state.transcriptActiveMatchIndex < 0 ? 0 : state.transcriptActiveMatchIndex;
  state.transcriptActiveMatchIndex = ((current + delta) % total + total) % total;
  focusActiveTranscriptMatch(true);
}

function clearTranscriptSearch(restoreFocus = false) {
  if (els.transcriptSearchInput) {
    els.transcriptSearchInput.value = "";
    if (restoreFocus && typeof els.transcriptSearchInput.focus === "function") {
      els.transcriptSearchInput.focus();
    }
  }
  applyTranscriptSearch("");
}

function renderTranscriptBodyState() {
  if (!els.transcriptBody) return;
  els.transcriptBody.replaceChildren();
  state.transcriptRowRefs = [];
  state.transcriptLowerTexts = [];
  state.transcriptTouchedSegments = new Set();
  state.transcriptActiveMarkEl = null;

  if (state.transcriptStatus === "loading") {
    const wrap = document.createElement("div");
    wrap.className = "transcript-state transcript-state--loading";
    wrap.setAttribute("role", "status");
    const spinner = document.createElement("span");
    spinner.className = "btn-spinner";
    spinner.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.textContent = "Loading timestamped transcript...";
    wrap.appendChild(spinner);
    wrap.appendChild(label);
    els.transcriptBody.appendChild(wrap);
    updateTranscriptMetaBadge(null);
    updateTranscriptSearchControls();
    return;
  }

  if (state.transcriptStatus === "error") {
    const wrap = document.createElement("div");
    wrap.className = "transcript-state";
    wrap.setAttribute("role", "alert");

    const title = document.createElement("p");
    title.className = "transcript-state-title";
    title.textContent = "Could not load transcript";
    wrap.appendChild(title);

    const detail = document.createElement("p");
    detail.className = "transcript-state-text";
    detail.textContent = state.transcriptError || "Unable to retrieve the transcript right now.";
    wrap.appendChild(detail);

    const retryBtn = document.createElement("button");
    retryBtn.id = "transcript-retry-btn";
    retryBtn.type = "button";
    retryBtn.className = "btn btn-outline btn-xs transcript-retry-btn";
    retryBtn.textContent = "Retry loading transcript";
    retryBtn.addEventListener("click", () => {
      ensureTranscriptLoaded(true);
    });
    wrap.appendChild(retryBtn);

    els.transcriptBody.appendChild(wrap);
    updateTranscriptMetaBadge(null);
    updateTranscriptSearchControls();
    return;
  }

  const payload = state.transcriptPayload;
  if (!payload || payload.transcriptStatus === "unavailable" || payload.segments.length === 0) {
    const wrap = document.createElement("div");
    wrap.className = "transcript-state";
    const title = document.createElement("p");
    title.className = "transcript-state-title";
    title.textContent = "Transcript unavailable";
    wrap.appendChild(title);
    const text = document.createElement("p");
    text.className = "transcript-state-text";
    text.textContent = "No readable transcript segments are retained for this session.";
    wrap.appendChild(text);
    els.transcriptBody.appendChild(wrap);
    updateTranscriptMetaBadge(payload);
    updateTranscriptSearchControls();
    return;
  }

  const list = document.createElement("div");
  list.className = "transcript-list";
  const containerTarget =
    typeof document.createDocumentFragment === "function"
      ? document.createDocumentFragment()
      : list;
  const rowRefs = [];
  const lowerTexts = [];
  const isTimestamped = payload.transcriptStatus === "timestamped";

  for (let i = 0; i < payload.segments.length; i += 1) {
    const seg = payload.segments[i];
    const row = document.createElement("div");
    row.className = isTimestamped ? "transcript-row" : "transcript-row transcript-row--text-only";

    if (isTimestamped) {
      const timeCol = document.createElement("div");
      timeCol.className = "transcript-time-col";
      const safeHref = buildTranscriptTimestampUrl(payload.videoId, seg.startSeconds);
      const timeLabel = formatTimestamp(seg.startSeconds);
      if (safeHref && timeLabel) {
        const link = document.createElement("a");
        link.className = "transcript-time-link";
        link.href = safeHref;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.setAttribute("aria-label", `Watch video at ${timeLabel} (opens in a new tab)`);
        link.textContent = timeLabel;
        timeCol.appendChild(link);
      } else {
        const blankTime = document.createElement("span");
        blankTime.className = "source-timestamp-unavailable";
        blankTime.textContent = "--:--";
        timeCol.appendChild(blankTime);
      }
      row.appendChild(timeCol);
    }

    const textEl = document.createElement("span");
    textEl.className = "transcript-text";
    textEl.textContent = seg.text;
    row.appendChild(textEl);

    containerTarget.appendChild(row);
    rowRefs.push({
      rowEl: row,
      textEl,
      rawText: seg.text,
      markEls: [],
    });
    lowerTexts.push(seg.text.toLocaleLowerCase());
  }

  if (containerTarget !== list) {
    list.appendChild(containerTarget);
  }
  els.transcriptBody.appendChild(list);
  state.transcriptRowRefs = rowRefs;
  state.transcriptLowerTexts = lowerTexts;
  updateTranscriptMetaBadge(payload);
  updateTranscriptSearchControls();
  if (state.transcriptQuery.trim()) {
    applyTranscriptSearch(state.transcriptQuery);
  }
}

async function ensureTranscriptLoaded(forceRetry = false) {
  const activeJobId = state.jobId;
  if (!activeJobId) {
    return;
  }
  if (
    !forceRetry &&
    state.transcriptStatus === "ready" &&
    state.transcriptPayload &&
    state.transcriptPayload.jobId === activeJobId
  ) {
    return;
  }
  if (state.transcriptStatus === "loading" && state.transcriptLoadingJobId === activeJobId) {
    if (state.transcriptLoadPromise) {
      return state.transcriptLoadPromise;
    }
    return;
  }

  abortTranscriptFetch();
  const controller = new AbortController();
  const fetchToken = ++state.transcriptFetchToken;
  state.transcriptFetchController = controller;
  state.transcriptLoadingJobId = activeJobId;
  state.transcriptStatus = "loading";
  state.transcriptError = null;
  renderTranscriptBodyState();

  const loadPromise = (async () => {
    try {
      const response = await fetch(`/api/videos/${encodeURIComponent(activeJobId)}/transcript`, {
        cache: "no-store",
        signal: controller.signal,
      });
      if (state.jobId !== activeJobId || state.transcriptFetchToken !== fetchToken) {
        return;
      }
      if (response.status === 401) {
        handleUnauthenticatedSession("Your session expired. Sign in to continue.");
        return;
      }
      if (!response.ok) {
        const { detail, code, retryAfterSeconds } = await parseErrorInfo(
          response,
          `Failed to load transcript (HTTP ${response.status}).`
        );
        if (state.jobId !== activeJobId || state.transcriptFetchToken !== fetchToken) {
          return;
        }
        if (response.status === 429) {
          throw new Error(formatRateLimitUserMessage(retryAfterSeconds, "requests"));
        }
        throw new Error(
          code === "payload_too_large"
            ? "Unable to load transcript due to request size limits."
            : detail
        );
      }
      const rawPayload = await response.json();
      if (state.jobId !== activeJobId || state.transcriptFetchToken !== fetchToken) {
        return;
      }
      state.transcriptPayload = normalizeTranscriptPayload(rawPayload, activeJobId, state.videoId);
      state.transcriptStatus = "ready";
      state.transcriptError = null;
      state.transcriptLoadingJobId = null;
      renderTranscriptBodyState();
    } catch (err) {
      const isAborted =
        (err && err.name === "AbortError") ||
        (controller && controller.signal && controller.signal.aborted);
      if (isAborted || state.jobId !== activeJobId || state.transcriptFetchToken !== fetchToken) {
        return;
      }
      state.transcriptStatus = "error";
      state.transcriptLoadingJobId = null;
      state.transcriptError =
        sanitizeTechnicalErrorDetail(
          err instanceof Error && err.message ? err.message : "Failed to load transcript."
        ) || "Failed to load transcript.";
      renderTranscriptBodyState();
    } finally {
      if (state.transcriptFetchController === controller) {
        state.transcriptFetchController = null;
      }
      if (state.transcriptLoadingJobId === activeJobId && state.transcriptStatus !== "loading") {
        state.transcriptLoadingJobId = null;
      }
      if (state.transcriptLoadPromise === loadPromise) {
        state.transcriptLoadPromise = null;
      }
    }
  })();

  state.transcriptLoadPromise = loadPromise;
  return loadPromise;
}

function setActiveVideoBadge(videoId) {
  if (!videoId) {
    els.activeVideoBadge.classList.add("hidden");
    return;
  }
  els.activeVideoLink.textContent = videoId;
  els.activeVideoLink.href = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;
  els.activeVideoBadge.classList.remove("hidden");
}

function createCheckmarkIcon() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", "12");
  svg.setAttribute("height", "12");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");

  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M3.5 8.5L6.5 11.5L12.5 5");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "2");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function renderStages(statusPayload) {
  const completed = new Set(statusPayload.completed_stages || []);
  const activeStage = statusPayload.stage;
  const jobStatus = statusPayload.status;
  const items = Array.from(els.stageList.querySelectorAll(".stage-item"));

  items.forEach((item, index) => {
    const stageKey = item.dataset.stage;
    const markerEl = item.querySelector(".stage-marker");
    const stateEl = item.querySelector(".stage-state");

    item.classList.remove("stage-item--active", "stage-item--done", "stage-item--failed");
    markerEl.replaceChildren();

    if (completed.has(stageKey) || jobStatus === "completed") {
      item.classList.add("stage-item--done");
      markerEl.appendChild(createCheckmarkIcon());
      stateEl.textContent = "Complete";
    } else if (jobStatus === "failed" && stageKey === activeStage) {
      item.classList.add("stage-item--failed");
      markerEl.textContent = "!";
      stateEl.textContent = "Failed";
    } else if ((jobStatus === "processing" || jobStatus === "queued") && stageKey === activeStage) {
      item.classList.add("stage-item--active");
      markerEl.textContent = String(index + 1);
      stateEl.textContent = "Running";
    } else {
      markerEl.textContent = String(index + 1);
      stateEl.textContent = "Pending";
    }
  });
}

function appendInlinePlainFormattedNodes(parent, text) {
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)/g;
  let lastIndex = 0;
  let match;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      const em = document.createElement("em");
      em.textContent = token.slice(1, -1);
      parent.appendChild(em);
    }
    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function appendInlineFormattedNodes(parent, text) {
  if (
    typeof ClipSenseMath === "undefined" ||
    typeof ClipSenseMath.tokenizeInlineSegments !== "function"
  ) {
    appendInlinePlainFormattedNodes(parent, text);
    return;
  }
  const segments = ClipSenseMath.tokenizeInlineSegments(text);
  for (const seg of segments) {
    if (seg.type === "code") {
      const code = document.createElement("code");
      code.textContent = seg.text;
      parent.appendChild(code);
    } else if (seg.type === "math") {
      parent.appendChild(ClipSenseMath.renderMathNode(document, seg));
    } else if (seg.text) {
      appendInlinePlainFormattedNodes(parent, seg.text);
    }
  }
}

function prepareStreamingMarkdownForDisplay(rawText) {
  let text = (rawText || "").replace(/\r\n/g, "\n");
  if (!text) return "";

  const fenceMatches = text.match(/```/g);
  const inOpenFence = Boolean(fenceMatches && fenceMatches.length % 2 === 1);
  if (inOpenFence) {
    return `${text}\n\`\`\``;
  }

  const lines = text.split("\n");
  let lastLine = lines[lines.length - 1];

  // Balance incomplete inline code backtick on the active line without mutating source state.
  const backticks = (lastLine.match(/`/g) || []).length;
  if (backticks % 2 === 1) {
    if (lastLine.endsWith("`")) {
      lastLine = lastLine.slice(0, -1);
    } else {
      lastLine = `${lastLine}\``;
    }
  } else {
    // Balance incomplete **bold** on the active line.
    const withoutEscaped = lastLine.replace(/`[^`]*`/g, "");
    const boldPairs = (withoutEscaped.match(/\*\*/g) || []).length;
    if (boldPairs % 2 === 1) {
      if (lastLine.endsWith("**")) {
        lastLine = lastLine.slice(0, -2);
      } else {
        const lastOpenIdx = lastLine.lastIndexOf("**");
        const tail = lastLine.slice(lastOpenIdx + 2);
        if (tail.trim()) {
          lastLine = `${lastLine}**`;
        } else {
          lastLine = lastLine.slice(0, lastOpenIdx);
        }
      }
    }
  }

  lines[lines.length - 1] = lastLine;
  return lines.join("\n");
}

function appendStreamingCaret(container) {
  if (!container) return;
  const caret = document.createElement("span");
  caret.className = "streaming-inline-caret";
  caret.setAttribute("aria-hidden", "true");
  const kids = container.children || [];
  const lastChild = container.lastElementChild || (kids.length > 0 ? kids[kids.length - 1] : null);
  if (lastChild && lastChild.nodeType === 1 && lastChild.tagName !== "PRE") {
    if (lastChild.tagName === "UL" || lastChild.tagName === "OL") {
      const listKids = lastChild.children || [];
      const lastLi = lastChild.lastElementChild || (listKids.length > 0 ? listKids[listKids.length - 1] : null);
      if (lastLi) {
        lastLi.appendChild(caret);
        return;
      }
    }
    lastChild.appendChild(caret);
    return;
  }
  container.appendChild(caret);
}

function renderFormattedText(container, rawText, options = {}) {
  const { isStreaming = false } = options;
  container.replaceChildren();
  const preparedText = isStreaming
    ? prepareStreamingMarkdownForDisplay(rawText)
    : rawText || "";
  const normalized = preparedText.replace(/\r\n/g, "\n").trim();
  if (!normalized) {
    return;
  }

  const lines = normalized.split("\n");
  let currentList = null;
  let currentListType = null;
  let paragraphLines = [];
  let inCodeBlock = false;
  let codeLines = [];
  let inDisplayMath = false;
  let displayMathClose = "";
  let displayMathRawLines = [];

  const flushParagraph = () => {
    if (paragraphLines.length === 0) return;
    const p = document.createElement("p");
    appendInlineFormattedNodes(p, paragraphLines.join(" "));
    container.appendChild(p);
    paragraphLines = [];
  };

  const flushList = () => {
    if (!currentList) return;
    container.appendChild(currentList);
    currentList = null;
    currentListType = null;
  };

  const flushCodeBlock = () => {
    if (!inCodeBlock) return;
    const pre = document.createElement("pre");
    pre.className = "fmt-code-block";
    const code = document.createElement("code");
    code.textContent = codeLines.join("\n");
    pre.appendChild(code);
    container.appendChild(pre);
    inCodeBlock = false;
    codeLines = [];
  };

  const flushDisplayMathBlock = (closed = true) => {
    if (!inDisplayMath) return;
    const combinedRaw = displayMathRawLines.join("\n");
    if (
      closed &&
      typeof ClipSenseMath !== "undefined" &&
      typeof ClipSenseMath.renderMathNode === "function"
    ) {
      const openDelim = displayMathClose === "$$" ? "$$" : "\\[";
      const withoutOpen = combinedRaw.trimStart().slice(openDelim.length);
      const closeIdx = withoutOpen.lastIndexOf(displayMathClose);
      const innerTex = (closeIdx >= 0 ? withoutOpen.slice(0, closeIdx) : withoutOpen).trim();
      container.appendChild(
        ClipSenseMath.renderMathNode(document, {
          tex: innerTex,
          displayMode: true,
          raw: combinedRaw,
        })
      );
    } else {
      // Unclosed display math (e.g. incomplete streaming chunk) stays readable plain text
      for (const fallbackLine of displayMathRawLines) {
        if (fallbackLine.trim()) {
          paragraphLines.push(fallbackLine.trim());
        }
      }
      flushParagraph();
    }
    inDisplayMath = false;
    displayMathClose = "";
    displayMathRawLines = [];
  };

  for (const rawLine of lines) {
    const trimmedStart = rawLine.trimStart();
    if (!inDisplayMath && trimmedStart.startsWith("```")) {
      flushParagraph();
      flushList();
      if (inCodeBlock) {
        flushCodeBlock();
      } else {
        inCodeBlock = true;
        codeLines = [];
      }
      continue;
    }

    if (inCodeBlock) {
      codeLines.push(rawLine);
      continue;
    }

    if (inDisplayMath) {
      displayMathRawLines.push(rawLine);
      const trimmedEnd = rawLine.trimEnd();
      if (trimmedEnd.endsWith(displayMathClose)) {
        flushDisplayMathBlock(true);
      }
      continue;
    }

    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      flushList();
      continue;
    }

    const singleLineDisplayDollar = /^\$\$(.+)\$\$$/.exec(line);
    const singleLineDisplayBracket = /^\\\[(.+)\\\]$/.exec(line);
    if (
      (singleLineDisplayDollar || singleLineDisplayBracket) &&
      typeof ClipSenseMath !== "undefined" &&
      typeof ClipSenseMath.renderMathNode === "function"
    ) {
      flushParagraph();
      flushList();
      const innerTex = (singleLineDisplayDollar ? singleLineDisplayDollar[1] : singleLineDisplayBracket[1]).trim();
      container.appendChild(
        ClipSenseMath.renderMathNode(document, {
          tex: innerTex,
          displayMode: true,
          raw: line,
        })
      );
      continue;
    }

    if (
      (line.startsWith("$$") && !line.slice(2).includes("$$")) ||
      (line.startsWith("\\[") && !line.slice(2).includes("\\]"))
    ) {
      flushParagraph();
      flushList();
      inDisplayMath = true;
      displayMathClose = line.startsWith("$$") ? "$$" : "\\]";
      displayMathRawLines = [rawLine];
      continue;
    }

    const headingMatch = /^#{1,3}\s+(.+)$/.exec(line);
    const bulletMatch = /^[-*•]\s+(.+)$/.exec(line);
    const orderedMatch = /^\d+[.)]\s+(.+)$/.exec(line);

    if (headingMatch) {
      flushParagraph();
      flushList();
      const heading = document.createElement("h3");
      heading.className = "fmt-heading";
      const cleanHeadingText = headingMatch[1].replace(/^\*\*(.+)\*\*$/, "$1");
      appendInlineFormattedNodes(heading, cleanHeadingText);
      container.appendChild(heading);
      continue;
    }

    if (bulletMatch) {
      flushParagraph();
      if (currentListType !== "ul") {
        flushList();
        currentList = document.createElement("ul");
        currentListType = "ul";
      }
      const li = document.createElement("li");
      appendInlineFormattedNodes(li, bulletMatch[1]);
      currentList.appendChild(li);
      continue;
    }

    if (orderedMatch) {
      flushParagraph();
      if (currentListType !== "ol") {
        flushList();
        currentList = document.createElement("ol");
        currentListType = "ol";
      }
      const li = document.createElement("li");
      appendInlineFormattedNodes(li, orderedMatch[1]);
      currentList.appendChild(li);
      continue;
    }

    flushList();
    paragraphLines.push(line);
  }

  flushCodeBlock();
  flushDisplayMathBlock(false);
  flushParagraph();
  flushList();

  if (isStreaming && container.childNodes.length > 0) {
    appendStreamingCaret(container);
  }
}

function renderSummaryCoverage(coverage) {
  const badgeEl = els.summaryCoverageBadge;
  const subtitleEl = els.summaryCoverageSubtitle;
  if (!badgeEl || !subtitleEl) return;

  const normalized = normalizeSummaryCoverage(coverage);
  if (!normalized) {
    badgeEl.textContent = "Summary";
    badgeEl.className = "meta-badge meta-badge--accent";
    badgeEl.title = "";
    subtitleEl.textContent = DEFAULT_SUMMARY_SUBTITLE;
    subtitleEl.className = "summary-coverage-note";
    return;
  }

  if (!normalized.isSampled) {
    badgeEl.textContent = "Complete";
    badgeEl.className = "meta-badge meta-badge--success";
    const fullDetail =
      normalized.totalChars !== null
        ? `Full transcript covered (${formatIntegerCount(normalized.totalChars)} characters, 100%).`
        : normalized.coverageNotice || "Full transcript covered.";
    badgeEl.title = fullDetail;
    subtitleEl.className = "summary-coverage-note";
    subtitleEl.textContent = "";
    return;
  }

  const ratio =
    normalized.coverageRatio !== null
      ? normalized.coverageRatio
      : normalized.totalChars && normalized.representedChars !== null && normalized.totalChars > 0
        ? normalized.representedChars / normalized.totalChars
        : null;
  const pct = ratio !== null ? Math.round(ratio * 100) : null;
  badgeEl.textContent = pct !== null ? `Sampled (${pct}%)` : "Sampled";
  badgeEl.className = "meta-badge meta-badge--warning";
  badgeEl.title =
    normalized.coverageNotice ||
    "Generated from evenly spaced excerpts because the transcript exceeds the single-pass budget.";
  subtitleEl.className = "summary-coverage-note summary-coverage-note--warning";
  subtitleEl.textContent = "Generated from evenly spaced transcript excerpts for this longer video.";
}

function renderSummaryUnavailable(summaryError = null) {
  if (els.summaryCoverageBadge) {
    els.summaryCoverageBadge.textContent = "Unavailable";
    els.summaryCoverageBadge.className = "meta-badge meta-badge--warning";
    els.summaryCoverageBadge.title = "";
  }
  if (els.summaryCoverageSubtitle) {
    els.summaryCoverageSubtitle.textContent =
      "The video is ready for questions even though the automatic summary did not complete.";
    els.summaryCoverageSubtitle.className = "summary-coverage-note";
  }
  if (els.copySummaryBtn) {
    els.copySummaryBtn.classList.add("hidden");
  }
  if (!els.summaryBody) return;

  els.summaryBody.replaceChildren();
  const notice = document.createElement("div");
  notice.className = "summary-unavailable-notice";
  notice.setAttribute("role", "status");

  const title = document.createElement("p");
  title.className = "summary-unavailable-title";
  title.textContent = "Automatic summary unavailable";
  notice.appendChild(title);

  const guidance = document.createElement("p");
  guidance.className = "summary-unavailable-text";
  guidance.textContent =
    'The automatic summary could not be generated, but the transcript is indexed. Ask questions directly in "Ask ClipSense".';
  notice.appendChild(guidance);

  const errorDetail = normalizeSummaryError(summaryError);
  if (errorDetail) {
    const detail = document.createElement("p");
    detail.className = "summary-unavailable-detail";
    detail.textContent = `Reason: ${errorDetail}`;
    notice.appendChild(detail);
  }

  els.summaryBody.appendChild(notice);
}

function createAiBrandMark() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 32 32");
  svg.setAttribute("width", "19");
  svg.setAttribute("height", "19");
  svg.setAttribute("class", "chat-ai-mark");
  svg.setAttribute("aria-hidden", "true");

  const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  bar.setAttribute("x", "1");
  bar.setAttribute("y", "4");
  bar.setAttribute("width", "5");
  bar.setAttribute("height", "17");
  bar.setAttribute("rx", "2.5");
  bar.setAttribute("fill", "#d83130");
  svg.appendChild(bar);

  const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
  dot.setAttribute("cx", "3.5");
  dot.setAttribute("cy", "26");
  dot.setAttribute("r", "2.6");
  dot.setAttribute("fill", "#d83130");
  svg.appendChild(dot);

  const play = document.createElementNS("http://www.w3.org/2000/svg", "path");
  play.setAttribute("d", "M10 5Q10 1 14 3L30 14Q33 16 30 18L14 29Q10 31 10 27Z");
  play.setAttribute("fill", "#d83130");
  svg.appendChild(play);

  const star = document.createElementNS("http://www.w3.org/2000/svg", "path");
  star.setAttribute("d", "M18 10l1.6 4.5L24 16l-4.4 1.5L18 22l-1.5-4.5L12 16l4.5-1.5Z");
  star.setAttribute("fill", "#ffffff");
  svg.appendChild(star);
  return svg;
}

function createTimestampPlayIcon() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 12 12");
  svg.setAttribute("width", "10");
  svg.setAttribute("height", "10");
  svg.setAttribute("fill", "currentColor");
  svg.setAttribute("aria-hidden", "true");

  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M3 2.25L9.75 6L3 9.75V2.25Z");
  svg.appendChild(path);
  return svg;
}

function createChevronRightIcon() {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("width", "13");
  svg.setAttribute("height", "13");
  svg.setAttribute("fill", "none");
  svg.setAttribute("class", "sources-summary-chevron");
  svg.setAttribute("aria-hidden", "true");

  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", "M6 3.5L10.5 8L6 12.5");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.7");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.appendChild(path);
  return svg;
}

function formatSourceTimestampDisplay(startSeconds, endSeconds) {
  const startLabel = formatTimestamp(startSeconds);
  if (!startLabel) {
    return null;
  }
  const hasRangeEnd = isValidNonNegativeNumber(endSeconds) && endSeconds > startSeconds;
  const endLabel = hasRangeEnd ? formatTimestamp(endSeconds) : "";
  if (endLabel && endLabel !== startLabel) {
    return {
      text: `${startLabel} – ${endLabel}`,
      ariaLabel: `Watch video from ${startLabel} to ${endLabel} (opens in a new tab)`,
    };
  }
  return {
    text: `Watch at ${startLabel}`,
    ariaLabel: `Watch video at ${startLabel} (opens in a new tab)`,
  };
}

function renderSourceItem(rawSource, index) {
  const source = normalizeSourceRecord(rawSource, index + 1);
  if (!source) {
    return null;
  }

  const item = document.createElement("li");
  item.className = "source-item";

  const meta = document.createElement("div");
  meta.className = "source-item-meta";

  const badges = document.createElement("div");
  badges.className = "source-badges";

  const rankBadge = document.createElement("span");
  rankBadge.className = "source-rank";
  rankBadge.textContent = `#${source.rank}`;
  badges.appendChild(rankBadge);

  meta.appendChild(badges);

  const safeUrl =
    source.timestampStatus === "available" ? sanitizeYouTubeSourceUrl(source.url) : null;
  const timeDisplay =
    safeUrl !== null
      ? formatSourceTimestampDisplay(source.startSeconds, source.endSeconds)
      : null;

  if (safeUrl && timeDisplay) {
    const link = document.createElement("a");
    link.className = "source-timestamp-chip";
    link.href = safeUrl;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", timeDisplay.ariaLabel);
    link.appendChild(createTimestampPlayIcon());

    const labelSpan = document.createElement("span");
    labelSpan.textContent = timeDisplay.text;
    link.appendChild(labelSpan);
    meta.appendChild(link);
  } else {
    const unavailable = document.createElement("span");
    unavailable.className = "source-timestamp-unavailable";
    unavailable.textContent = "Timestamp unavailable";
    meta.appendChild(unavailable);
  }

  item.appendChild(meta);

  const snippet = document.createElement("p");
  snippet.className = "source-snippet";
  snippet.textContent = source.snippet.trim() ? source.snippet : "(Excerpt text unavailable)";
  item.appendChild(snippet);

  if (source.alignmentNote) {
    const note = document.createElement("p");
    note.className = "source-note";
    note.textContent = source.alignmentNote;
    item.appendChild(note);
  }

  return item;
}

function renderRetrievedSourcesSection(entry) {
  if (!entry || !Array.isArray(entry.sources) || entry.sources.length === 0) {
    return null;
  }

  const normalizedSources = entry.sources
    .map((source, idx) => normalizeSourceRecord(source, idx + 1))
    .filter(Boolean);
  const renderedItems = normalizedSources
    .map((source, idx) => renderSourceItem(source, idx))
    .filter(Boolean);
  if (renderedItems.length === 0) {
    return null;
  }

  const section = document.createElement("section");
  const isAbstention = entry.isAbstention === true;
  section.className = isAbstention
    ? "sources-section sources-section--abstention"
    : "sources-section";
  section.setAttribute(
    "aria-label",
    isAbstention ? "Checked transcript excerpts" : "Transcript excerpts"
  );

  // Provide compact timestamp shortcuts directly when safe timestamps exist on non-abstention answers.
  if (!isAbstention) {
    const shortcutLinks = [];
    const seenUrls = new Set();
    for (const source of normalizedSources) {
      const safeUrl =
        source.timestampStatus === "available" ? sanitizeYouTubeSourceUrl(source.url) : null;
      const startLabel = formatTimestamp(source.startSeconds);
      if (!safeUrl || !startLabel || seenUrls.has(safeUrl)) {
        continue;
      }
      seenUrls.add(safeUrl);
      const chip = document.createElement("a");
      chip.className = "source-timestamp-chip";
      chip.href = safeUrl;
      chip.target = "_blank";
      chip.rel = "noopener noreferrer";
      chip.setAttribute("aria-label", `Open transcript excerpt at ${startLabel} in a new tab`);
      chip.appendChild(createTimestampPlayIcon());
      const lbl = document.createElement("span");
      lbl.textContent = startLabel;
      chip.appendChild(lbl);
      shortcutLinks.push(chip);
      if (shortcutLinks.length >= 3) break;
    }
    if (shortcutLinks.length > 0) {
      const shortcutsRow = document.createElement("div");
      shortcutsRow.className = "sources-shortcuts";
      const label = document.createElement("span");
      label.className = "sources-shortcuts-label";
      label.textContent = "Moments:";
      shortcutsRow.appendChild(label);
      shortcutLinks.forEach((chip) => shortcutsRow.appendChild(chip));
      section.appendChild(shortcutsRow);
    }
  }

  const list = document.createElement("ol");
  list.className = "sources-list";
  renderedItems.forEach((li) => list.appendChild(li));

  const details = document.createElement("details");
  details.className = "sources-details";

  const summary = document.createElement("summary");
  summary.className = "sources-summary";
  summary.setAttribute("aria-expanded", "false");
  summary.appendChild(createChevronRightIcon());

  const excerptNoun = renderedItems.length === 1 ? "excerpt" : "excerpts";
  const summaryTitle = document.createElement("span");
  summaryTitle.className = "sources-summary-title";
  summaryTitle.textContent = isAbstention
    ? `View ${renderedItems.length} retrieved ${excerptNoun}`
    : `View ${renderedItems.length} transcript ${excerptNoun}`;
  summary.appendChild(summaryTitle);
  details.appendChild(summary);

  details.addEventListener("toggle", () => {
    summary.setAttribute("aria-expanded", details.open ? "true" : "false");
  });

  const detailsBody = document.createElement("div");
  detailsBody.className = "sources-details-body";

  const note = document.createElement("p");
  note.className = "sources-disclaimer";
  note.textContent = isAbstention
    ? "Retrieved transcript excerpts reviewed for this question; the response noted insufficient evidence to answer directly."
    : "Related transcript excerpts retrieved for context; timestamps open that moment in the video.";
  detailsBody.appendChild(note);
  detailsBody.appendChild(list);

  details.appendChild(detailsBody);
  section.appendChild(details);
  return section;
}

function getChatDistanceFromBottom() {
  if (!els.chatMessages) return 0;
  const scrollHeight = Number(els.chatMessages.scrollHeight) || 0;
  const clientHeight = Number(els.chatMessages.clientHeight) || 0;
  const scrollTop = Number(els.chatMessages.scrollTop) || 0;
  return scrollHeight - scrollTop - clientHeight;
}

function isChatNearBottom(thresholdPx = 48) {
  return getChatDistanceFromBottom() <= thresholdPx;
}

function updateJumpToLatestButton() {
  if (!els.jumpToLatestBtn) return;
  const shouldShow =
    Boolean(state.userDetachedScroll) &&
    Boolean(state.hasUnreadBelow) &&
    (state.chatHistory.length > 0 || Boolean(state.provisionalTurn));
  els.jumpToLatestBtn.classList.toggle("hidden", !shouldShow);
  if (els.jumpToLatestBar) {
    els.jumpToLatestBar.classList.toggle("hidden", !shouldShow);
  }
}

function applyProgrammaticChatScroll(targetTop, smooth = false) {
  if (!els.chatMessages) return;
  const maxTop = Math.max(0, (Number(els.chatMessages.scrollHeight) || 0) - (Number(els.chatMessages.clientHeight) || 0));
  const clampedTop = Math.max(0, Math.min(targetTop, maxTop));
  const prefersReducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const useSmooth = Boolean(smooth && !prefersReducedMotion && typeof els.chatMessages.scrollTo === "function");
  state.programmaticScrollUntilMs = Date.now() + (useSmooth ? 750 : 180);
  if (useSmooth) {
    els.chatMessages.scrollTo({ top: clampedTop, behavior: "smooth" });
  } else {
    els.chatMessages.scrollTop = clampedTop;
  }
  state.chatScrollTop = clampedTop;
}

function scrollChatToBottom(smooth = false) {
  if (!els.chatMessages) return;
  state.userDetachedScroll = false;
  state.hasUnreadBelow = false;
  applyProgrammaticChatScroll(Number(els.chatMessages.scrollHeight) || 0, smooth);
  updateJumpToLatestButton();
}

function scrollChatToBottomIfNearBottom() {
  if (!els.chatMessages) return;
  if (state.userDetachedScroll) {
    state.hasUnreadBelow = true;
    updateJumpToLatestButton();
    return;
  }
  if (!isChatNearBottom(100)) {
    state.userDetachedScroll = true;
    state.hasUnreadBelow = true;
    updateJumpToLatestButton();
    return;
  }
  applyProgrammaticChatScroll(Number(els.chatMessages.scrollHeight) || 0, false);
  state.hasUnreadBelow = false;
  updateJumpToLatestButton();
}

function handleChatMessagesScroll() {
  if (!els.chatMessages) return;
  if (Date.now() < state.programmaticScrollUntilMs) {
    return;
  }
  state.chatScrollTop = Number(els.chatMessages.scrollTop) || 0;
  if (isChatNearBottom(48)) {
    state.userDetachedScroll = false;
    state.hasUnreadBelow = false;
  } else {
    state.userDetachedScroll = true;
  }
  updateJumpToLatestButton();
}

function revealLastAssistantTurn() {
  if (!els.chatMessages) return;
  if (state.userDetachedScroll) {
    state.hasUnreadBelow = true;
    updateJumpToLatestButton();
    return;
  }
  const aiBubbles = els.chatMessages.querySelectorAll(".chat-msg--ai");
  const lastBubble = aiBubbles.length > 0 ? aiBubbles[aiBubbles.length - 1] : null;
  const clientHeight = Number(els.chatMessages.clientHeight) || 0;
  const bubbleHeight = lastBubble ? Number(lastBubble.offsetHeight) || 0 : 0;
  const bubbleTop = lastBubble ? Number(lastBubble.offsetTop) || 0 : 0;
  if (lastBubble && clientHeight > 0 && bubbleHeight > clientHeight - 48) {
    applyProgrammaticChatScroll(Math.max(0, bubbleTop - 12), false);
  } else {
    applyProgrammaticChatScroll(Number(els.chatMessages.scrollHeight) || 0, false);
  }
  state.hasUnreadBelow = false;
  updateJumpToLatestButton();
}

function createChatMessageBubble(entry) {
  const isUser = entry.role === "user";
  const bubble = document.createElement("div");
  bubble.className = `chat-msg ${isUser ? "chat-msg--user" : "chat-msg--ai"}`;

  const header = document.createElement("div");
  header.className = "chat-msg-header";

  const meta = document.createElement("div");
  meta.className = "chat-msg-meta";

  if (!isUser) {
    meta.appendChild(createAiBrandMark());
  }

  const roleLabel = document.createElement("span");
  roleLabel.className = "chat-msg-role";
  roleLabel.textContent = isUser ? "You" : "ClipSense";
  meta.appendChild(roleLabel);

  header.appendChild(meta);

  if (!isUser) {
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "msg-copy-btn";
    copyBtn.textContent = "Copy";
    copyBtn.setAttribute("aria-label", "Copy assistant answer");
    copyBtn.addEventListener("click", () => {
      copyTextWithFeedback(entry.text, copyBtn);
    });
    header.appendChild(copyBtn);
  }

  bubble.appendChild(header);

  const body = document.createElement("div");
  body.className = "formatted-content";
  if (isUser) {
    body.textContent = entry.text;
  } else {
    renderFormattedText(body, entry.text);
  }
  bubble.appendChild(body);

  if (!isUser) {
    const sourcesSection = renderRetrievedSourcesSection(entry);
    if (sourcesSection) {
      bubble.appendChild(sourcesSection);
    }
  }

  return bubble;
}

function createProvisionalTurnNodes(provisional) {
  const userBubble = document.createElement("div");
  userBubble.id = "chat-provisional-user";
  userBubble.className = "chat-msg chat-msg--user chat-msg--provisional";

  const userHeader = document.createElement("div");
  userHeader.className = "chat-msg-header";
  const userMeta = document.createElement("div");
  userMeta.className = "chat-msg-meta";
  const userRole = document.createElement("span");
  userRole.className = "chat-msg-role";
  userRole.textContent = "You";
  userMeta.appendChild(userRole);
  userHeader.appendChild(userMeta);
  userBubble.appendChild(userHeader);

  const userBody = document.createElement("div");
  userBody.className = "formatted-content";
  userBody.textContent = provisional.question;
  userBubble.appendChild(userBody);

  const aiBubble = document.createElement("div");
  aiBubble.id = "chat-streaming-bubble";
  aiBubble.className = "chat-msg chat-msg--ai chat-msg--streaming";

  const aiHeader = document.createElement("div");
  aiHeader.className = "chat-msg-header";

  const aiMeta = document.createElement("div");
  aiMeta.className = "chat-msg-meta";
  aiMeta.appendChild(createAiBrandMark());

  const aiRole = document.createElement("span");
  aiRole.className = "chat-msg-role";
  aiRole.textContent = "ClipSense";
  aiMeta.appendChild(aiRole);

  const streamBadge = document.createElement("span");
  streamBadge.className = "msg-streaming-badge";
  const streamDot = document.createElement("span");
  streamDot.className = "msg-streaming-dot";
  streamDot.setAttribute("aria-hidden", "true");
  const badgeLabelEl = document.createElement("span");
  badgeLabelEl.textContent = provisional.answerText ? "Streaming" : "Thinking";
  streamBadge.appendChild(streamDot);
  streamBadge.appendChild(badgeLabelEl);
  aiMeta.appendChild(streamBadge);

  aiHeader.appendChild(aiMeta);
  aiBubble.appendChild(aiHeader);

  const statusEl = document.createElement("div");
  statusEl.className = "chat-streaming-status";
  const spinner = document.createElement("span");
  spinner.className = "btn-spinner";
  spinner.setAttribute("aria-hidden", "true");
  const statusLabel = document.createElement("span");
  statusLabel.textContent = "Generating grounded answer...";
  statusEl.appendChild(spinner);
  statusEl.appendChild(statusLabel);
  if (provisional.answerText.length > 0) {
    statusEl.classList.add("hidden");
  }
  aiBubble.appendChild(statusEl);

  const textEl = document.createElement("div");
  textEl.className = "formatted-content chat-streaming-text chat-streaming-text--active";
  if (provisional.answerText.length > 0) {
    renderFormattedText(textEl, provisional.answerText, { isStreaming: true });
  } else {
    textEl.classList.add("hidden");
  }
  aiBubble.appendChild(textEl);

  const sourcesEl = document.createElement("div");
  sourcesEl.className = "chat-streaming-sources";
  if (Array.isArray(provisional.sources) && provisional.sources.length > 0) {
    const sourcesSection = renderRetrievedSourcesSection({
      sources: provisional.sources,
      sourceBasis: provisional.sourceBasis,
      isAbstention: false,
    });
    if (sourcesSection) {
      sourcesEl.appendChild(sourcesSection);
    }
  }
  aiBubble.appendChild(sourcesEl);

  return {
    userBubble,
    aiBubble,
    refs: { badgeLabelEl, statusEl, textEl, sourcesEl },
  };
}

function updateProvisionalSources(sources, sourceBasis) {
  if (!state.provisionalTurn) return;
  state.provisionalTurn.sources = sources;
  state.provisionalTurn.sourceBasis = sourceBasis;
  if (!provisionalRefs || !provisionalRefs.sourcesEl) return;

  provisionalRefs.sourcesEl.replaceChildren();
  const sourcesSection = renderRetrievedSourcesSection({
    sources,
    sourceBasis,
    isAbstention: false,
  });
  if (sourcesSection) {
    provisionalRefs.sourcesEl.appendChild(sourcesSection);
  }
  scrollChatToBottomIfNearBottom();
}

function appendProvisionalToken(delta) {
  if (!state.provisionalTurn) return;
  state.provisionalTurn.answerText += delta;
  if (!provisionalRefs || state.provisionalTurn.answerText.length === 0) {
    return;
  }
  provisionalRefs.statusEl.classList.add("hidden");
  provisionalRefs.textEl.classList.remove("hidden");
  renderFormattedText(provisionalRefs.textEl, state.provisionalTurn.answerText, {
    isStreaming: true,
  });
  provisionalRefs.badgeLabelEl.textContent = "Streaming";
  scrollChatToBottomIfNearBottom();
}

function renderChatHistory(options = {}) {
  const { scrollMode = "auto" } = options;
  const previousScrollTop = els.chatMessages ? Number(els.chatMessages.scrollTop) || 0 : 0;
  provisionalRefs = null;
  const existingMsgs = Array.from(els.chatMessages.querySelectorAll(".chat-msg"));
  existingMsgs.forEach((node) => node.remove());

  const hasVisibleMessages = state.chatHistory.length > 0 || Boolean(state.provisionalTurn);
  els.chatEmptyState.classList.toggle("hidden", hasVisibleMessages);

  for (const entry of state.chatHistory) {
    els.chatMessages.appendChild(createChatMessageBubble(entry));
  }

  if (state.provisionalTurn) {
    const provisionalNodes = createProvisionalTurnNodes(state.provisionalTurn);
    provisionalRefs = provisionalNodes.refs;
    els.chatMessages.appendChild(provisionalNodes.userBubble);
    els.chatMessages.appendChild(provisionalNodes.aiBubble);
  }

  updateClearChatButton();
  syncStarterPromptsState(false);

  if (!hasVisibleMessages) {
    state.userDetachedScroll = false;
    state.hasUnreadBelow = false;
    if (els.chatMessages) {
      els.chatMessages.scrollTop = 0;
    }
    updateJumpToLatestButton();
    return;
  }

  if (scrollMode === "preserve") {
    if (els.chatMessages) {
      els.chatMessages.scrollTop = previousScrollTop;
    }
    updateJumpToLatestButton();
  } else if (scrollMode === "bottom") {
    scrollChatToBottom(false);
  } else if (scrollMode === "reveal-last-ai") {
    revealLastAssistantTurn();
  } else {
    scrollChatToBottomIfNearBottom();
  }
}

function resetWorkspace(clearSaved = true) {
  state.chatStreamToken += 1;
  abortActiveChatStream();
  state.transcriptFetchToken += 1;
  abortTranscriptFetch();
  state.metadataFetchToken += 1;
  stopMetadataRefresh();
  state.provisionalTurn = null;
  stopPolling();
  stopElapsedTimer();
  state.jobId = null;
  state.videoId = null;
  state.lastSubmittedInput = "";
  state.summaryText = "";
  state.summaryCoverage = null;
  state.summaryStatus = null;
  state.summaryError = null;
  state.videoMetadata = null;
  state.failedThumbUrls = new Set();
  state.appliedThumbUrl = "";
  state.pollRetryCount = 0;
  state.lastFailureKind = null;
  state.isResumingPollFromRetry = false;
  state.shouldFocusErrorRecovery = false;
  state.isSendingQuestion = false;
  state.isResettingChat = false;
  state.chatHistory = [];
  state.userDetachedScroll = false;
  state.hasUnreadBelow = false;
  state.programmaticScrollUntilMs = 0;
  state.activeLeftTab = "summary";
  state.summaryScrollTop = 0;
  state.transcriptScrollTop = 0;
  state.chatScrollTop = 0;
  state.hasCollapsedSuggestionsOnce = false;
  state.transcriptStatus = "idle";
  state.transcriptLoadingJobId = null;
  state.transcriptPayload = null;
  state.transcriptLowerTexts = [];
  state.transcriptRowRefs = [];
  state.transcriptTouchedSegments = new Set();
  state.transcriptError = null;
  state.transcriptQuery = "";
  state.transcriptMatches = [];
  state.transcriptActiveMatchIndex = -1;
  state.transcriptActiveMarkEl = null;
  state.transcriptHasMatchFocus = false;
  state.transcriptProgrammaticScrollUntilMs = 0;
  state.transcriptLoadPromise = null;
  state.isExporting = false;
  state.exportToken += 1;
  closeExportPopover({ restoreFocus: false });
  setExportFeedback("");
  if (typeof ClipSenseMath !== "undefined" && typeof ClipSenseMath.clearRenderCache === "function") {
    ClipSenseMath.clearRenderCache();
  }
  announceChatStatus("");
  if (clearSaved) {
    saveSession();
  }
  setVideoSubmitting(false);
  setProcessingBusy(false);
  setProcessingLiveHint("");
  hideProcessingRecoveryActions();
  setChatSending(false);
  showAlert(els.inputAlert, "");
  showAlert(els.processingError, "");
  showAlert(els.chatError, "");
  setActiveView(state.isAuthenticated === false ? "auth" : "home");
  setWorkspaceTab("summary");
  renderWorkspaceIdentity(null, null);
  els.copySummaryBtn.classList.add("hidden");
  if (els.copySummaryLabel) {
    if (
      els.copySummaryLabel._copyResetTimer !== undefined &&
      els.copySummaryLabel._copyResetTimer !== null
    ) {
      window.clearTimeout(els.copySummaryLabel._copyResetTimer);
      els.copySummaryLabel._copyResetTimer = null;
    }
    els.copySummaryLabel.textContent = els.copySummaryLabel.dataset.originalLabel || "Copy summary";
  }
  setActiveVideoBadge(null);
  renderSummaryCoverage(null);
  els.summaryBody.replaceChildren();
  if (els.transcriptSearchInput) {
    els.transcriptSearchInput.value = "";
  }
  if (els.transcriptBody) {
    els.transcriptBody.replaceChildren();
  }
  updateTranscriptMetaBadge(null);
  updateTranscriptSearchControls();
  if (els.chatInput) {
    els.chatInput.value = "";
  }
  setSelectedSampleCard(null);
  resizeChatInput();
  renderChatHistory();
}

async function parseErrorInfo(response, fallback) {
  let detail = "";
  let code = null;
  const retryAfterSeconds = parseRetryAfterSeconds(response);
  try {
    const body = await response.json();
    if (body && typeof body === "object" && !Array.isArray(body)) {
      if (typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail.trim();
      }
      if (typeof body.code === "string" && body.code.trim()) {
        code = body.code.trim();
      }
    }
  } catch {
    // Fallback to HTTP status description when response body is non-JSON.
  }
  if (!detail) {
    detail = (code && ERROR_CODE_FALLBACK_DETAILS[code]) || fallback;
  }
  return { detail, code, status: response.status, retryAfterSeconds };
}

async function parseErrorDetail(response, fallback) {
  const { detail } = await parseErrorInfo(response, fallback);
  return detail;
}

function formatModelDisplayName(modelId) {
  const raw = typeof modelId === "string" ? modelId.trim() : "";
  if (!raw) {
    return "";
  }
  const match = raw.match(/^gemini-(\d+(?:\.\d+)*)-(.+)$/i);
  if (!match) {
    return raw;
  }
  const variant = match[2]
    .split("-")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1).toLowerCase())
    .join(" ");
  return `Gemini ${match[1]} ${variant}`.trim();
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    const displayModel = formatModelDisplayName(data.chat_model);
    els.healthIndicator.classList.remove("status-pill--checking", "status-pill--offline");
    els.healthIndicator.classList.add("status-pill--online");
    els.healthText.textContent = "System Online";
    if (els.healthTextTablet) {
      els.healthTextTablet.textContent = "System Online";
    }
    if (els.healthTextMobile) {
      els.healthTextMobile.textContent = "Online";
    }
    const statusDesc =
      "ClipSense backend is reachable. Provider connectivity and usage limits are checked per request.";
    els.healthIndicator.setAttribute("aria-label", statusDesc);
    els.healthIndicator.title = statusDesc;
    if (displayModel && els.chatModelBadge) {
      els.chatModelBadge.textContent = displayModel;
      els.chatModelBadge.title = String(data.chat_model);
    }
  } catch {
    els.healthIndicator.classList.remove("status-pill--checking", "status-pill--online");
    els.healthIndicator.classList.add("status-pill--offline");
    els.healthText.textContent = "System Offline";
    if (els.healthTextTablet) {
      els.healthTextTablet.textContent = "Offline";
    }
    if (els.healthTextMobile) {
      els.healthTextMobile.textContent = "Offline";
    }
    els.healthIndicator.setAttribute("aria-label", "ClipSense backend is unreachable.");
    els.healthIndicator.title = "ClipSense backend is unreachable";
  }
}

async function fetchJobStatus(jobId) {
  let response;
  try {
    response = await fetch(`/api/videos/${encodeURIComponent(jobId)}/status`, {
      cache: "no-store",
    });
  } catch {
    throw new PollError("Network error while checking processing status.", true);
  }

  if (response.status === 401) {
    return { unauthenticated: true, notFound: false, payload: null };
  }

  if (response.status === 404) {
    return { unauthenticated: false, notFound: true, payload: null };
  }

  if (!response.ok) {
    const { detail, retryAfterSeconds } = await parseErrorInfo(
      response,
      `Status check failed (HTTP ${response.status}).`
    );
    const isTransient =
      response.status >= 500 ||
      response.status === 408 ||
      (response.status === 429 && (!retryAfterSeconds || retryAfterSeconds <= 60));
    throw new PollError(
      response.status === 429
        ? formatRateLimitUserMessage(retryAfterSeconds, "status checks")
        : detail,
      isTransient,
      retryAfterSeconds
    );
  }

  try {
    const payload = await response.json();
    return { unauthenticated: false, notFound: false, payload };
  } catch {
    throw new PollError("Received an incomplete status response from the server.", true);
  }
}

async function pollJobStatus(jobId) {
  if (state.jobId !== jobId) return;

  try {
    const { unauthenticated, notFound, payload } = await fetchJobStatus(jobId);
    if (state.jobId !== jobId) return;

    if (unauthenticated) {
      state.isResumingPollFromRetry = false;
      handleUnauthenticatedSession("Your session expired. Sign in to continue.");
      return;
    }

    if (notFound) {
      const canAutoResubmit = state.isResumingPollFromRetry;
      const retryTarget = getRetryTargetVideoInput();
      state.isResumingPollFromRetry = false;
      if (canAutoResubmit && retryTarget && looksLikeValidVideoInput(retryTarget)) {
        await startVideoProcessing(retryTarget);
        return;
      }
      resetWorkspace(true);
      showAlert(
        els.sessionNotice,
        "Previous session expired because the server restarted or the job is no longer in memory. Submit a video URL below to start a new session."
      );
      return;
    }

    state.pollRetryCount = 0;
    state.isResumingPollFromRetry = false;
    state.lastFailureKind = null;
    state.videoId = payload.video_id;
    setActiveVideoBadge(payload.video_id);
    renderStages(payload);

    if (payload.status === "queued" || payload.status === "processing") {
      setActiveView("processing");
      state.shouldFocusErrorRecovery = true;
      setProcessingBusy(true);
      hideProcessingRecoveryActions();
      showAlert(els.processingError, "");
      if (state.currentStage !== payload.stage) {
        state.currentStage = payload.stage;
        state.stageStartedAtMs = Date.now();
      }
      startElapsedTimer(payload.created_at);
      const stageHeading = STAGE_LABELS[payload.stage] || payload.stage_label || "Preparing video";
      els.processingSubtitle.textContent = `${stageHeading}...`;
      updateStageLiveHint(payload.status, payload.stage);
      state.pollTimer = window.setTimeout(() => pollJobStatus(jobId), POLL_INTERVAL_MS);
      return;
    }

    stopPolling();
    stopElapsedTimer();
    setProcessingLiveHint("");
    setVideoSubmitting(false);
    setProcessingBusy(false);

    if (payload.status === "failed") {
      setActiveView("processing");
      state.lastFailureKind = "job";
      state.summaryText = "";
      state.summaryCoverage = null;
      state.summaryStatus = null;
      state.summaryError = null;
      renderSummaryCoverage(null);
      els.processingSubtitle.textContent = "Video preparation could not be completed.";
      const jobErrorCode =
        typeof payload.error_code === "string" && payload.error_code.trim()
          ? payload.error_code.trim()
          : null;
      if (jobErrorCode) {
        recordQuotaRejection(jobErrorCode, null);
      }
      if (jobErrorCode === "unauthenticated") {
        handleUnauthenticatedSession("Your session expired. Sign in to continue.");
        return;
      }
      if (jobErrorCode === "execution_authorization_stale") {
        refreshByokStatus();
      }
      const mappedProcErr = mapUserFacingError(
        payload.error || "Video processing failed.",
        jobErrorCode
      );
      showAlert(
        els.processingError,
        mappedProcErr.message,
        mappedProcErr.technicalDetail,
        mappedProcErr.action
      );
      showProcessingRecoveryActions();
      setChatEnabled(false);
      saveSession();
      focusErrorRecovery();
      refreshQuota({ force: true });
      return;
    }

    if (payload.status === "completed") {
      state.authRecoveryAttempts = 0;
      state.shouldFocusErrorRecovery = false;
      hideProcessingRecoveryActions();
      const rawSummary = typeof payload.summary === "string" ? payload.summary : "";
      const summaryStatus = normalizeSummaryStatus(payload.summary_status, rawSummary);
      const isSummaryUnavailable =
        summaryStatus === "failed" || (summaryStatus !== "completed" && !rawSummary.trim());

      state.summaryStatus = isSummaryUnavailable ? "failed" : summaryStatus;
      state.summaryError = isSummaryUnavailable ? normalizeSummaryError(payload.summary_error) : null;
      state.summaryText = isSummaryUnavailable ? "" : rawSummary;
      state.summaryCoverage = isSummaryUnavailable
        ? null
        : normalizeSummaryCoverage(payload.summary_coverage);
      showAlert(els.inputAlert, "");
      showAlert(els.sessionNotice, "");
      showAlert(els.processingError, "");

      state.videoMetadata = payload.metadata ? normalizeVideoMetadata(payload.metadata) : null;
      renderWorkspaceIdentity(payload.video_id, payload);
      if (state.videoMetadata && state.videoMetadata.metadataStatus === "pending") {
        scheduleBoundedMetadataRefresh(jobId, 0);
      } else {
        stopMetadataRefresh();
      }

      if (isSummaryUnavailable) {
        renderSummaryUnavailable(state.summaryError);
      } else {
        renderSummaryCoverage(state.summaryCoverage);
        renderFormattedText(els.summaryBody, state.summaryText);
        els.copySummaryBtn.classList.toggle("hidden", !state.summaryText.trim());
      }

      const wasInWorkspace = state.activeView === "workspace";
      setActiveView("workspace");
      if (!wasInWorkspace) {
        setWorkspaceTab("summary");
      }
      setChatEnabled(true);
      saveSession();
      refreshQuota({ force: true });
    }
  } catch (err) {
    if (state.jobId !== jobId) return;

    const isTransient = err instanceof PollError && err.transient;
    if (isTransient && state.pollRetryCount < MAX_POLL_RETRIES) {
      state.pollRetryCount += 1;
      state.isResumingPollFromRetry = false;
      setActiveView("processing");
      setProcessingBusy(true);
      els.processingSubtitle.textContent = `Connection hiccup — retrying status check (${state.pollRetryCount}/${MAX_POLL_RETRIES})...`;
      setProcessingLiveHint(
        `Temporary connection issue — retrying status check (${state.pollRetryCount}/${MAX_POLL_RETRIES}).`
      );
      const retryAfterMs =
        err instanceof PollError && typeof err.retryAfterSeconds === "number"
          ? err.retryAfterSeconds * 1000
          : 0;
      const retryDelayMs = Math.min(60_000, Math.max(POLL_RETRY_BASE_MS * state.pollRetryCount, retryAfterMs));
      state.pollTimer = window.setTimeout(() => pollJobStatus(jobId), retryDelayMs);
      return;
    }

    stopPolling();
    stopElapsedTimer();
    setProcessingLiveHint("");
    setVideoSubmitting(false);
    setProcessingBusy(false);
    state.isResumingPollFromRetry = false;
    state.lastFailureKind = "poll";
    setActiveView("processing");
    els.processingSubtitle.textContent = "Unable to retrieve preparation status.";
    const rawDetail = err instanceof Error ? err.message : "Unable to retrieve processing status.";
    const combinedDetail = isTransient
      ? `${rawDetail} Retried ${MAX_POLL_RETRIES} times without success. Please check your connection and retry.`
      : rawDetail;
    const mappedErr = mapUserFacingError(combinedDetail);
    showAlert(els.processingError, mappedErr.message, mappedErr.technicalDetail);
    showProcessingRecoveryActions();
    focusErrorRecovery();
  }
}

function fireAndForgetChatReset(jobId) {
  if (typeof jobId !== "string" || !jobId.trim()) {
    return;
  }
  try {
    Promise.resolve(
      fetch(`/api/videos/${encodeURIComponent(jobId)}/chat/reset`, {
        method: "POST",
      })
    ).catch(() => { });
  } catch {
    // Best-effort non-blocking cleanup.
  }
}

async function startVideoProcessing(rawUrl) {
  showAlert(els.sessionNotice, "");
  showAlert(els.inputAlert, "");

  const trimmed = rawUrl.trim();
  if (!looksLikeValidVideoInput(trimmed)) {
    showAlert(
      els.inputAlert,
      "Please enter a valid YouTube URL (watch, youtu.be, shorts, embed, live) or an 11-character video ID."
    );
    els.videoInput.focus();
    return;
  }

  const oldJobId = state.jobId;
  resetWorkspace(true);
  fireAndForgetChatReset(oldJobId);
  state.lastSubmittedInput = trimmed;
  state.shouldFocusErrorRecovery = true;
  setVideoSubmitting(true);
  setProcessingBusy(true);

  let payload;
  try {
    const response = await fetch("/api/videos", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: trimmed }),
    });

    if (response.status === 401) {
      setVideoSubmitting(false);
      setProcessingBusy(false);
      handleUnauthenticatedSession("Your session expired. Sign in to continue.");
      return;
    }

    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        "Unable to process this YouTube video."
      );
      setVideoSubmitting(false);
      setProcessingBusy(false);
      if (code) {
        recordQuotaRejection(code, retryAfterSeconds);
      }
      if (code === "execution_authorization_stale") {
        refreshByokStatus();
      }
      const mapped = mapUserFacingError(
        detail,
        response.status === 429 ? code || "rate_limit_exceeded" : code,
        retryAfterSeconds
      );
      showAlert(els.inputAlert, mapped.message, mapped.technicalDetail, mapped.action);
      els.videoInput.focus();
      refreshQuota({ force: true });
      return;
    }

    payload = await response.json();
    state.authRecoveryAttempts = 0;
    refreshQuota({ force: true });
  } catch {
    setVideoSubmitting(false);
    setProcessingBusy(false);
    showAlert(
      els.inputAlert,
      "Could not reach the ClipSense backend. Verify FastAPI is running and try again."
    );
    els.videoInput.focus();
    return;
  }

  state.jobId = payload.job_id;
  state.videoId = payload.video_id;
  saveSession();

  setActiveVideoBadge(payload.video_id);
  setActiveView("processing");
  const initialLabel = STAGE_LABELS[payload.stage] || payload.stage_label || "Checking video";
  els.processingSubtitle.textContent = `${initialLabel}...`;
  state.currentStage = payload.stage;
  state.stageStartedAtMs = Date.now();
  startElapsedTimer();
  updateStageLiveHint(payload.status, payload.stage);
  renderStages({
    status: payload.status,
    stage: payload.stage,
    completed_stages: [],
  });

  await pollJobStatus(payload.job_id);
}

async function handleVideoSubmit(event) {
  event.preventDefault();
  await startVideoProcessing(els.videoInput.value);
}

async function handleRetryClick() {
  if (state.isSubmittingVideo) return;
  const target = getRetryTargetVideoInput();
  if (!target) {
    if (els.videoInput) {
      els.videoInput.focus();
    }
    return;
  }

  if (els.videoInput && !els.videoInput.value.trim()) {
    els.videoInput.value = target;
    updateClearButtonVisibility();
  }

  if (!looksLikeValidVideoInput(target)) {
    showAlert(
      els.inputAlert,
      "Please enter a valid YouTube URL (watch, youtu.be, shorts, embed, live) or an 11-character video ID."
    );
    if (els.videoInput) {
      els.videoInput.focus();
    }
    return;
  }

  if (
    state.lastFailureKind === "poll" &&
    state.jobId &&
    target === (state.lastSubmittedInput || state.videoId || target)
  ) {
    showAlert(els.sessionNotice, "");
    showAlert(els.inputAlert, "");
    showAlert(els.processingError, "");
    hideProcessingRecoveryActions();
    state.pollRetryCount = 0;
    state.isResumingPollFromRetry = true;
    state.shouldFocusErrorRecovery = true;
    setVideoSubmitting(true);
    setProcessingBusy(true);
    els.processingSubtitle.textContent = "Reconnecting to check job status...";
    setProcessingLiveHint("Reconnecting to check your video processing job...");
    startElapsedTimer();
    await pollJobStatus(state.jobId);
    return;
  }

  await startVideoProcessing(target);
}

async function handleProcessingSampleClick() {
  if (state.isSubmittingVideo) return;
  if (els.videoInput) {
    els.videoInput.value = SAMPLE_VIDEO_ID;
    updateClearButtonVisibility();
  }
  await startVideoProcessing(SAMPLE_VIDEO_ID);
}

function createAbortError() {
  const err = new Error("Request aborted.");
  err.name = "AbortError";
  return err;
}

function getResponseContentType(response) {
  if (!response || !response.headers || typeof response.headers.get !== "function") {
    return "";
  }
  return (response.headers.get("content-type") || "").toLowerCase();
}

function parseSseJsonObject(rawData, frameLabel) {
  let parsed;
  try {
    parsed = JSON.parse(rawData);
  } catch {
    throw new Error(`Received malformed ${frameLabel} data from the server. Please try again.`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`Received malformed ${frameLabel} payload from the server. Please try again.`);
  }
  return parsed;
}

function parseSseErrorInfo(rawData) {
  let detail = "";
  let code = null;
  try {
    const parsed = JSON.parse(rawData);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      if (typeof parsed.detail === "string" && parsed.detail.trim()) {
        detail = parsed.detail.trim();
      }
      if (typeof parsed.code === "string" && parsed.code.trim()) {
        code = parsed.code.trim();
      }
    }
  } catch {
    // Ignore malformed JSON inside error event; return sanitized fallback below.
  }
  if (!detail) {
    detail =
      (code && ERROR_CODE_FALLBACK_DETAILS[code]) ||
      "Failed to generate an answer. Please try again.";
  }
  return { detail, code };
}

function parseSseErrorMessage(rawData) {
  return parseSseErrorInfo(rawData).detail;
}

function resolveHistoryStatus(payload) {
  if (!payload || typeof payload !== "object") {
    return null;
  }
  const raw =
    payload.history_status !== undefined ? payload.history_status : payload.historyStatus;
  if (raw === undefined || raw === null) {
    return null;
  }
  if (raw === "committed" || raw === "not_requested") {
    return raw;
  }
  const err = new Error(
    "The answer could not be confirmed by the server and was not saved. Please try again."
  );
  err.code = typeof raw === "string" && raw.trim() ? raw.trim() : "invalid_history_status";
  throw err;
}

function createSseEventParser(onEvent) {
  let buffer = "";
  let eventType = "";
  let dataLines = [];
  let isFirstLine = true;

  const dispatchEvent = () => {
    if (dataLines.length === 0 && !eventType) {
      return;
    }
    const resolvedType = eventType || "message";
    const resolvedData = dataLines.join("\n");
    const hasData = dataLines.length > 0;
    eventType = "";
    dataLines = [];
    if (hasData) {
      onEvent(resolvedType, resolvedData);
    }
  };

  const processLine = (rawLine) => {
    let line = rawLine;
    if (isFirstLine) {
      isFirstLine = false;
      if (line.startsWith("\uFEFF")) {
        line = line.slice(1);
      }
    }

    if (line === "") {
      dispatchEvent();
      return;
    }

    if (line.startsWith(":")) {
      return;
    }

    const colonIndex = line.indexOf(":");
    let field;
    let value;
    if (colonIndex === -1) {
      field = line;
      value = "";
    } else {
      field = line.slice(0, colonIndex);
      value = line.slice(colonIndex + 1);
      if (value.startsWith(" ")) {
        value = value.slice(1);
      }
    }

    if (field === "event") {
      eventType = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  };

  const drainLines = (isFinal) => {
    let start = 0;
    let i = 0;
    while (i < buffer.length) {
      const ch = buffer[i];
      if (ch === "\n") {
        processLine(buffer.slice(start, i));
        i += 1;
        start = i;
      } else if (ch === "\r") {
        if (i === buffer.length - 1 && !isFinal) {
          break;
        }
        processLine(buffer.slice(start, i));
        if (i + 1 < buffer.length && buffer[i + 1] === "\n") {
          i += 2;
        } else {
          i += 1;
        }
        start = i;
      } else {
        i += 1;
      }
    }
    buffer = buffer.slice(start);
  };

  return {
    push(chunkText) {
      if (!chunkText) return;
      buffer += chunkText;
      drainLines(false);
    },
    finish() {
      drainLines(true);
    },
  };
}

async function consumeChatSseStream(response, { signal, onSources, onToken }) {
  let receivedDone = false;
  let donePayload = null;

  const handleEvent = (eventName, rawData) => {
    if (receivedDone) {
      return;
    }
    if (eventName === "sources") {
      const payload = parseSseJsonObject(rawData, "sources");
      const rawSources = Array.isArray(payload.sources) ? payload.sources : [];
      const normalizedSources = rawSources
        .map((item, idx) => normalizeSourceRecord(item, idx + 1))
        .filter(Boolean);
      const sourceBasis =
        typeof payload.source_basis === "string" && payload.source_basis.trim()
          ? payload.source_basis.trim()
          : "retrieved_context";
      onSources(normalizedSources, sourceBasis);
      return;
    }

    if (eventName === "token") {
      const payload = parseSseJsonObject(rawData, "token");
      if (typeof payload.delta !== "string") {
        throw new Error("Received malformed token payload from the server. Please try again.");
      }
      onToken(payload.delta);
      return;
    }

    if (eventName === "done") {
      const payload = parseSseJsonObject(rawData, "completion");
      if (typeof payload.answer !== "string") {
        throw new Error("Received incomplete completion payload from the server. Please try again.");
      }
      resolveHistoryStatus(payload);
      receivedDone = true;
      donePayload = payload;
      return;
    }

    if (eventName === "error") {
      const { detail, code } = parseSseErrorInfo(rawData);
      const err = new Error(detail);
      if (code) {
        err.code = code;
      }
      throw err;
    }
  };

  const parser = createSseEventParser(handleEvent);

  if (!response.body || typeof response.body.getReader !== "function") {
    if (signal && signal.aborted) {
      throw createAbortError();
    }
    const fullText = typeof response.text === "function" ? await response.text() : "";
    if (signal && signal.aborted) {
      throw createAbortError();
    }
    parser.push(fullText);
    parser.finish();
    if (!receivedDone || !donePayload) {
      throw new Error("The answer stream ended unexpectedly before completion. Please try again.");
    }
    return donePayload;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let readerClosed = false;
  let streamCancelled = false;
  let cancelPromise = null;

  const cancelReaderSafely = () => {
    if (cancelPromise) {
      return cancelPromise;
    }
    if (streamCancelled || readerClosed) {
      return Promise.resolve();
    }
    streamCancelled = true;
    cancelPromise = (async () => {
      try {
        if (typeof reader.cancel === "function") {
          await reader.cancel();
        }
      } catch {
        // Ignore stream cancellation errors so cleanup never masks caller errors.
      }
    })();
    return cancelPromise;
  };

  const onAbort = () => {
    cancelReaderSafely().catch(() => { });
  };

  try {
    if (signal) {
      if (signal.aborted) {
        throw createAbortError();
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }

    while (true) {
      if (signal && signal.aborted) {
        throw createAbortError();
      }
      const { value, done } = await reader.read();
      if (signal && signal.aborted) {
        throw createAbortError();
      }
      if (done) {
        readerClosed = true;
        const flushed = decoder.decode();
        if (flushed) {
          parser.push(flushed);
        }
        parser.finish();
        break;
      }
      const textChunk =
        typeof value === "string" ? value : decoder.decode(value, { stream: true });
      if (textChunk) {
        parser.push(textChunk);
      }
      if (signal && signal.aborted) {
        throw createAbortError();
      }
      if (receivedDone) {
        await cancelReaderSafely();
        break;
      }
    }
  } finally {
    if (signal) {
      signal.removeEventListener("abort", onAbort);
    }
    if (cancelPromise || !readerClosed) {
      await cancelReaderSafely();
    }
    try {
      reader.releaseLock();
    } catch {
      // Ignore if reader lock is already released.
    }
  }

  if (!receivedDone || !donePayload) {
    throw new Error("The answer stream ended unexpectedly before completion. Please try again.");
  }

  return donePayload;
}

function restoreCancelledQuestion(questionText, expectedJobId) {
  if (!questionText || !els.chatInput) {
    return false;
  }
  if (expectedJobId && state.jobId !== expectedJobId) {
    return false;
  }
  // Preserve any newer non-empty draft the user started typing while streaming.
  if (els.chatInput.value.trim() !== "") {
    return false;
  }
  els.chatInput.value = questionText;
  resizeChatInput();
  if (!els.chatInput.disabled) {
    els.chatInput.focus();
    if (typeof els.chatInput.setSelectionRange === "function") {
      const endPos = questionText.length;
      els.chatInput.setSelectionRange(endPos, endPos);
    }
  }
  return true;
}

function commitCompletedChatTurn(
  fallbackQuestion,
  payload,
  streamSources = [],
  streamSourceBasis = "retrieved_context"
) {
  if (!payload || typeof payload !== "object" || typeof payload.answer !== "string") {
    throw new Error("Received an invalid answer payload from the server. Please try again.");
  }
  const historyStatus = resolveHistoryStatus(payload);
  const finalQuestion =
    typeof payload.question === "string" && payload.question.trim()
      ? payload.question.trim()
      : fallbackQuestion;
  const finalSources = Array.isArray(payload.sources)
    ? payload.sources.map((item, idx) => normalizeSourceRecord(item, idx + 1)).filter(Boolean)
    : streamSources;
  const finalSourceBasis =
    typeof payload.source_basis === "string" && payload.source_basis.trim()
      ? payload.source_basis.trim()
      : streamSourceBasis;

  state.provisionalTurn = null;
  state.chatHistory.push({ role: "user", text: finalQuestion });
  state.chatHistory.push(
    normalizeChatEntry({
      role: "ai",
      text: payload.answer,
      sources: finalSources,
      source_basis: finalSourceBasis,
      is_abstention: Boolean(payload.is_abstention),
      history_turns_used: payload.history_turns_used,
      history_status: historyStatus,
    })
  );
  saveSession();
  syncStarterPromptsState(true);
  announceChatStatus("Answer complete.");
}

async function submitQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  showAlert(els.chatError, "");

  if (!question) {
    showAlert(els.chatError, "Please enter a question before sending.");
    els.chatInput.focus();
    return;
  }
  if (!state.jobId || state.isSendingQuestion || state.isResettingChat) {
    return;
  }

  const activeJobId = state.jobId;
  const controller = new AbortController();
  const streamToken = ++state.chatStreamToken;
  let streamSources = [];
  let streamSourceBasis = "retrieved_context";
  let turnCommitted = false;

  state.chatAbortController = controller;
  state.provisionalTurn = {
    question,
    answerText: "",
    sources: [],
    sourceBasis: streamSourceBasis,
    jobId: activeJobId,
    videoId: state.videoId,
  };

  if (state.activeView === "workspace" && state.activeWorkspaceTab !== "chat" && isCompactWorkspaceViewport()) {
    setWorkspaceTab("chat");
  }
  els.chatInput.value = "";
  resizeChatInput();
  setChatSending(true);
  announceChatStatus("Generating answer.");
  renderChatHistory({ scrollMode: "bottom" });

  try {
    const response = await fetch(`/api/videos/${encodeURIComponent(activeJobId)}/chat/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify({ question, use_session_history: true }),
      signal: controller.signal,
    });
    if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
      return;
    }

    if (response.status === 401) {
      state.provisionalTurn = null;
      if (state.chatAbortController === controller) {
        state.chatAbortController = null;
      }
      setChatSending(false);
      handleUnauthenticatedSession("Your session expired. Sign in to continue.");
      return;
    }

    if (response.status === 404) {
      state.provisionalTurn = null;
      if (state.chatAbortController === controller) {
        state.chatAbortController = null;
      }
      setChatSending(false);
      resetWorkspace(true);
      showAlert(
        els.sessionNotice,
        "Your session expired because the server restarted. Please submit the video URL again."
      );
      return;
    }

    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        `Request failed (HTTP ${response.status}).`
      );
      if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
        return;
      }
      const err = new Error(detail);
      if (code) {
        err.code = code;
      } else if (response.status === 429) {
        err.code = "rate_limit_exceeded";
      }
      if (retryAfterSeconds) {
        err.retryAfterSeconds = retryAfterSeconds;
      }
      throw err;
    }

    state.authRecoveryAttempts = 0;

    const contentType = getResponseContentType(response);
    const hasStreamReader = Boolean(response.body && typeof response.body.getReader === "function");
    const useJsonFallback =
      contentType.includes("application/json") ||
      (!contentType.includes("text/event-stream") && !hasStreamReader);

    if (useJsonFallback) {
      const payload = await response.json();
      if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
        return;
      }
      commitCompletedChatTurn(question, payload);
      turnCommitted = true;
      return;
    }

    const donePayload = await consumeChatSseStream(response, {
      signal: controller.signal,
      onSources: (normalizedSources, sourceBasis) => {
        if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
          return;
        }
        streamSources = normalizedSources;
        streamSourceBasis = sourceBasis;
        updateProvisionalSources(normalizedSources, sourceBasis);
      },
      onToken: (delta) => {
        if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
          return;
        }
        appendProvisionalToken(delta);
      },
    });

    if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
      return;
    }
    commitCompletedChatTurn(question, donePayload, streamSources, streamSourceBasis);
    turnCommitted = true;
  } catch (err) {
    if (state.jobId !== activeJobId || state.chatStreamToken !== streamToken) {
      return;
    }
    state.provisionalTurn = null;
    const isAborted = controller.signal.aborted || (err && err.name === "AbortError");
    if (!isAborted) {
      const errCode = err && err.code ? err.code : null;
      const errRetry =
        err && typeof err.retryAfterSeconds === "number" ? err.retryAfterSeconds : null;
      if (errCode === "unauthenticated") {
        if (state.chatAbortController === controller) {
          state.chatAbortController = null;
        }
        setChatSending(false);
        handleUnauthenticatedSession("Your session expired. Sign in to continue.");
        return;
      }
      if (errCode) {
        recordQuotaRejection(errCode, errRetry);
      }
      if (errCode === "execution_authorization_stale") {
        refreshByokStatus();
      }
      if (els.chatInput && !els.chatInput.value.trim()) {
        els.chatInput.value = question;
        resizeChatInput();
      }
      const rawErrMsg =
        err instanceof Error && err.message
          ? err.message
          : "Failed to generate an answer. Please try again.";
      const mappedChatErr = mapUserFacingError(rawErrMsg, errCode, errRetry);
      showAlert(
        els.chatError,
        mappedChatErr.message,
        mappedChatErr.technicalDetail,
        mappedChatErr.action
      );
      announceChatStatus(mappedChatErr.message);
    }
  } finally {
    if (state.jobId === activeJobId && state.chatStreamToken === streamToken) {
      if (state.chatAbortController === controller) {
        state.chatAbortController = null;
      }
      state.provisionalTurn = null;
      setChatSending(false);
      renderChatHistory({
        scrollMode: turnCommitted ? "reveal-last-ai" : "preserve",
      });
      if (!els.chatInput.disabled) {
        els.chatInput.focus();
      }
      if (state.isAuthenticated === true) {
        refreshQuota({ force: true });
      }
    }
  }
}

function handleStopStreamClick() {
  if (!state.isSendingQuestion && !state.chatAbortController && !state.provisionalTurn) {
    return;
  }
  const cancelledQuestion = state.provisionalTurn ? state.provisionalTurn.question : "";
  const cancelledJobId = state.provisionalTurn ? state.provisionalTurn.jobId : state.jobId;
  state.chatStreamToken += 1;
  abortActiveChatStream();
  state.provisionalTurn = null;
  showAlert(els.chatError, "");
  setChatSending(false);
  renderChatHistory({ scrollMode: "preserve" });
  restoreCancelledQuestion(cancelledQuestion, cancelledJobId);
  announceChatStatus("Generation stopped. Question restored.");
  if (state.isAuthenticated === true) {
    refreshQuota({ force: true });
  }
}

async function handleClearChatClick() {
  if (!state.jobId || state.isResettingChat) {
    return;
  }
  if (state.isSendingQuestion || state.chatAbortController || state.provisionalTurn) {
    state.chatStreamToken += 1;
    abortActiveChatStream();
    state.provisionalTurn = null;
    setChatSending(false);
    renderChatHistory();
  }
  if (state.chatHistory.length === 0) {
    updateClearChatButton();
    return;
  }

  const activeJobId = state.jobId;
  let didClear = false;
  state.isResettingChat = true;
  showAlert(els.chatError, "");
  setChatEnabled(true);
  updateClearChatButton();

  try {
    const response = await fetch(`/api/videos/${encodeURIComponent(activeJobId)}/chat/reset`, {
      method: "POST",
    });
    if (state.jobId !== activeJobId) return;

    if (response.status === 401) {
      handleUnauthenticatedSession("Your session expired. Sign in to continue.");
      return;
    }

    if (response.status === 404) {
      resetWorkspace(true);
      showAlert(
        els.sessionNotice,
        "Your session expired because the server restarted. Please submit the video URL again."
      );
      return;
    }

    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        `Failed to clear chat history (HTTP ${response.status}).`
      );
      const err = new Error(detail);
      err.code = response.status === 429 ? code || "rate_limit_exceeded" : code;
      err.retryAfterSeconds = retryAfterSeconds;
      throw err;
    }

    state.chatHistory = [];
    saveSession();
    renderChatHistory();
    showAlert(els.chatError, "");
    didClear = true;
  } catch (err) {
    if (state.jobId !== activeJobId) return;
    const rawClearErr =
      err instanceof Error && err.message ? err.message : "Failed to clear chat history. Please try again.";
    const mappedClearErr = mapUserFacingError(
      rawClearErr,
      err && err.code ? err.code : null,
      err && typeof err.retryAfterSeconds === "number" ? err.retryAfterSeconds : null
    );
    showAlert(els.chatError, mappedClearErr.message, mappedClearErr.technicalDetail);
  } finally {
    if (state.jobId === activeJobId) {
      state.isResettingChat = false;
      setChatEnabled(Boolean(state.jobId));
      updateClearChatButton();
      if (didClear && els.chatInput && !els.chatInput.disabled) {
        els.chatInput.focus();
      }
    }
  }
}

function returnToHomepage() {
  if (state.isAuthenticated === false) {
    setActiveView("auth");
    return;
  }
  const oldJobId = state.jobId;
  showAlert(els.sessionNotice, "");
  resetWorkspace(true);
  fireAndForgetChatReset(oldJobId);
  els.videoInput.value = "";
  updateClearButtonVisibility();
  els.videoInput.focus();
}

function setSelectedSampleCard(videoId) {
  if (!Array.isArray(els.sampleCards)) return;
  const target = typeof videoId === "string" ? videoId.trim() : "";
  els.sampleCards.forEach((card) => {
    const isMatch = Boolean(target && card.dataset && card.dataset.sampleVideo === target);
    if (card.classList) {
      card.classList.toggle("is-selected", isMatch);
    }
    if (typeof card.setAttribute === "function") {
      card.setAttribute("aria-pressed", isMatch ? "true" : "false");
    }
  });
}

function selectExampleVideo(videoId) {
  if (!videoId || state.isSubmittingVideo) return;
  const known = KNOWN_EXAMPLE_VIDEOS[videoId];
  els.videoInput.value = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;
  setSelectedSampleCard(videoId);
  showAlert(els.inputAlert, "");
  if (known) {
    showAlert(
      els.sessionNotice,
      `Selected "${known.title}". Click Analyze Video to start.`
    );
  } else {
    showAlert(els.sessionNotice, "");
  }
  updateClearButtonVisibility();
  if (els.processBtn && !els.processBtn.disabled) {
    els.processBtn.focus();
  }
}

function setExportFeedback(message = "", isError = false) {
  if (!els.exportFeedback) {
    return;
  }
  const clean = typeof message === "string" ? message.trim() : "";
  els.exportFeedback.textContent = clean;
  els.exportFeedback.classList.toggle("hidden", !clean);
  els.exportFeedback.classList.toggle("export-feedback--error", Boolean(clean && isError));
}

function getExportAvailability() {
  const hasSummary = Boolean(typeof state.summaryText === "string" && state.summaryText.trim());
  const committedTurns =
    typeof ClipSenseExport !== "undefined"
      ? ClipSenseExport.collectCommittedTurns(state.chatHistory)
      : [];
  const hasConversation = committedTurns.length > 0;
  const hasStudyContent = hasSummary || hasConversation;
  const transcriptUnavailable = state.transcriptStatus === "unavailable";

  return {
    "study-notes": {
      enabled: Boolean(state.jobId) && hasStudyContent,
      note: !hasStudyContent
        ? "Requires a summary or at least one Q&A turn"
        : state.summaryStatus === "failed"
          ? "Includes availability notice + Q&A"
          : "Summary, Q&A, and timestamp links",
    },
    summary: {
      enabled: hasSummary,
      note: hasSummary
        ? "Overview and key takeaways"
        : state.summaryStatus === "failed"
          ? "Unavailable — automatic summary failed"
          : "Unavailable — summary not ready yet",
    },
    conversation: {
      enabled: hasConversation,
      note: hasConversation
        ? state.isSendingQuestion
          ? "Exports completed turns only"
          : "Completed Q&A turns and moments"
        : state.isSendingQuestion
          ? "Waiting for first completed answer"
          : "No completed Q&A turns yet",
    },
    transcript: {
      enabled: Boolean(state.jobId) && !transcriptUnavailable,
      note: transcriptUnavailable
        ? "Unavailable — transcript could not be loaded"
        : "Full original captions (.txt)",
    },
  };
}

function syncExportControls() {
  if (typeof ClipSenseExport === "undefined") {
    return;
  }
  const availability = getExportAvailability();
  if (!availability[state.exportType] || !availability[state.exportType].enabled) {
    const firstEnabled = ["study-notes", "summary", "conversation", "transcript"].find(
      (id) => availability[id] && availability[id].enabled
    );
    state.exportType = firstEnabled || "study-notes";
  }
  const spec = ClipSenseExport.EXPORT_TYPES[state.exportType];
  if (!spec.formats.includes(state.exportFormat)) {
    state.exportFormat = spec.defaultFormat;
  }

  for (const optionEl of els.exportTypeOptions) {
    const typeId = optionEl.dataset.exportType;
    const itemAvail = availability[typeId];
    const isSelected = typeId === state.exportType;
    optionEl.disabled = !itemAvail || !itemAvail.enabled;
    optionEl.classList.toggle("is-selected", isSelected);
    optionEl.setAttribute("aria-checked", isSelected ? "true" : "false");
    const noteEl = optionEl.querySelector("[data-export-note]");
    if (noteEl && itemAvail) {
      noteEl.textContent = itemAvail.note;
    }
  }

  for (const formatBtn of els.exportFormatBtns) {
    const fmt = formatBtn.dataset.exportFormat;
    const supported = spec.formats.includes(fmt);
    const isSelected = fmt === state.exportFormat;
    formatBtn.disabled = !supported;
    formatBtn.classList.toggle("is-selected", isSelected);
    formatBtn.setAttribute("aria-checked", isSelected ? "true" : "false");
  }

  if (els.exportDownloadBtn) {
    const selectedAvail = availability[state.exportType];
    els.exportDownloadBtn.disabled =
      state.isExporting || !selectedAvail || !selectedAvail.enabled;
    els.exportDownloadBtn.textContent = state.isExporting
      ? "Preparing download..."
      : `Download .${state.exportFormat}`;
  }
}

function openExportPopover() {
  if (!els.exportPopover || !els.exportWorkspaceBtn || !state.jobId) {
    return;
  }
  state.exportMenuOpen = true;
  setExportFeedback("");
  syncExportControls();
  els.exportPopover.classList.remove("hidden");
  els.exportWorkspaceBtn.setAttribute("aria-expanded", "true");
  const focusTarget =
    els.exportTypeOptions.find((btn) => btn.dataset.exportType === state.exportType && !btn.disabled) ||
    els.exportCloseBtn;
  if (focusTarget && typeof focusTarget.focus === "function") {
    focusTarget.focus();
  }
}

function closeExportPopover({ restoreFocus = true } = {}) {
  const wasOpen = state.exportMenuOpen;
  state.exportMenuOpen = false;
  if (els.exportPopover) {
    els.exportPopover.classList.add("hidden");
  }
  if (els.exportWorkspaceBtn) {
    els.exportWorkspaceBtn.setAttribute("aria-expanded", "false");
    if (wasOpen && restoreFocus && typeof els.exportWorkspaceBtn.focus === "function") {
      els.exportWorkspaceBtn.focus();
    }
  }
}

function buildWorkspaceExportData() {
  const known =
    state.videoId && KNOWN_EXAMPLE_VIDEOS[state.videoId]
      ? KNOWN_EXAMPLE_VIDEOS[state.videoId]
      : null;
  const resolvedTitle =
    (state.videoMetadata && state.videoMetadata.title) ||
    (known ? known.title : "") ||
    "YouTube video";
  const resolvedChannel =
    (state.videoMetadata && state.videoMetadata.channelName) ||
    (known ? known.channel : "") ||
    "";
  const durationLabel =
    (known && known.durationLabel) ||
    (state.transcriptPayload &&
      typeof state.transcriptPayload.transcriptEndSeconds === "number" &&
      state.transcriptPayload.transcriptEndSeconds > 0
      ? ClipSenseExport.formatDurationLabel(state.transcriptPayload.transcriptEndSeconds)
      : "");

  return {
    videoId: state.videoId,
    title: resolvedTitle,
    channelName: resolvedChannel,
    durationLabel,
    language: state.transcriptPayload ? state.transcriptPayload.language : null,
    languageCode: state.transcriptPayload ? state.transcriptPayload.languageCode : null,
    summaryText: state.summaryText,
    summaryStatus: state.summaryStatus,
    summaryCoverage: state.summaryCoverage,
    chatHistory: state.chatHistory,
    isStreaming: state.isSendingQuestion,
    transcriptPayload: state.transcriptPayload,
    exportDate: new Date(),
  };
}

function triggerBrowserDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = "noopener";
  anchor.style.display = "none";
  anchor.addEventListener("click", (event) => {
    event.stopPropagation();
  });

  try {
    document.body.appendChild(anchor);
    anchor.click();
  } finally {
    if (anchor.parentNode) {
      anchor.parentNode.removeChild(anchor);
    }
    setTimeout(() => {
      try {
        URL.revokeObjectURL(objectUrl);
      } catch {
        // Ignore already-revoked object URLs.
      }
    }, 1000);
  }
}

async function handleExportDownload() {
  if (typeof ClipSenseExport === "undefined" || !state.jobId || state.isExporting) {
    return;
  }
  const activeJobId = state.jobId;
  const exportToken = ++state.exportToken;
  const exportType = state.exportType;
  const exportFormat = state.exportFormat;

  state.isExporting = true;
  setExportFeedback("");
  syncExportControls();

  try {
    if (exportType === "transcript") {
      await ensureTranscriptLoaded(state.transcriptStatus === "error");
      if (state.jobId !== activeJobId || state.exportToken !== exportToken) {
        return;
      }
      if (state.transcriptStatus !== "ready" || !state.transcriptPayload) {
        throw new Error(
          state.transcriptError || "Transcript could not be loaded for export."
        );
      }
    }

    if (state.jobId !== activeJobId || state.exportToken !== exportToken) {
      return;
    }
    const workspaceData = buildWorkspaceExportData();
    const doc = ClipSenseExport.buildExportDocument({
      exportType,
      format: exportFormat,
      workspaceData,
    });
    triggerBrowserDownload(doc.filename, doc.content, doc.mimeType);
    setExportFeedback(`Download started: ${doc.filename}`, false);
  } catch (err) {
    if (state.jobId !== activeJobId || state.exportToken !== exportToken) {
      return;
    }
    const msg =
      sanitizeTechnicalErrorDetail(
        err instanceof Error && err.message ? err.message : "Could not prepare export."
      ) || "Could not prepare export.";
    setExportFeedback(msg, true);
  } finally {
    state.isExporting = false;
    syncExportControls();
  }
}

function restoreSavedWorkspaceIfPresent() {
  const saved = loadSavedSession();
  if (saved && saved.jobId) {
    state.jobId = saved.jobId;
    state.videoId = saved.videoId || null;
    state.lastSubmittedInput = saved.videoId || "";
    state.summaryCoverage = saved.summaryCoverage || null;
    state.summaryStatus = saved.summaryStatus || null;
    state.summaryError = saved.summaryError || null;
    state.shouldFocusErrorRecovery = false;
    state.chatHistory = Array.isArray(saved.chatHistory) ? saved.chatHistory : [];
    if (state.videoId) {
      els.videoInput.value = state.videoId;
      setActiveVideoBadge(state.videoId);
    }
    updateClearButtonVisibility();
    if (state.summaryStatus === "failed" && state.summaryText === "") {
      renderSummaryUnavailable(state.summaryError);
    } else {
      renderSummaryCoverage(state.summaryCoverage);
    }
    renderChatHistory();
    setActiveView("processing");
    setVideoSubmitting(true);
    setProcessingBusy(true);
    pollJobStatus(saved.jobId);
  } else if (!state.jobId) {
    setActiveView("home");
  }
}

async function checkAuthSession() {
  try {
    const response = await fetch("/api/auth/session", { cache: "no-store" });
    if (!response.ok) {
      handleUnauthenticatedSession("Unable to verify session. Enter the access passphrase to sign in.");
      return;
    }
    const data = await response.json();
    state.authMode = data.auth_mode === "public_demo" ? "public_demo" : "passphrase";
    state.authConfigured = data.configured !== false;
    if (data.authenticated === true) {
      state.isAuthenticated = true;
      state.authKind =
        data.auth_kind === "anonymous" || data.auth_kind === "passphrase"
          ? data.auth_kind
          : state.authMode === "public_demo"
            ? "anonymous"
            : "passphrase";
      state.authRecoveryAttempts = 0;
      showAlert(els.authAlert, "");
      if (els.logoutBtn) {
        els.logoutBtn.classList.toggle("hidden", state.authMode !== "passphrase");
      }
      restoreSavedWorkspaceIfPresent();
      refreshQuota({ force: true });
      if (isByokEligible()) {
        refreshByokStatus();
      }
      return;
    }
    if (state.authMode === "public_demo") {
      resetWorkspace(true);
      await bootstrapAnonymousDemoSession("");
      return;
    }
    const notice = state.authConfigured
      ? ""
      : "Access passphrase is not configured on the server.";
    handleUnauthenticatedSession(notice);
  } catch {
    handleUnauthenticatedSession("Could not verify authentication status with the server.");
  }
}

async function handleAuthSubmit(event) {
  event.preventDefault();
  if (state.isLoggingIn || !state.authConfigured || !els.authPassphraseInput) {
    return;
  }
  const passphrase = els.authPassphraseInput.value;
  if (!passphrase || !passphrase.trim()) {
    showAlert(els.authAlert, "Please enter the access passphrase.");
    els.authPassphraseInput.focus();
    return;
  }
  showAlert(els.authAlert, "");
  setAuthControlsBusy(true);

  try {
    const response = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passphrase }),
    });
    if (!response.ok) {
      const { detail, code, retryAfterSeconds } = await parseErrorInfo(
        response,
        "Authentication failed."
      );
      if (response.status === 429 || code === "login_throttled" || code === "rate_limit_exceeded") {
        showAlert(
          els.authAlert,
          formatRateLimitUserMessage(retryAfterSeconds, "login attempts"),
          detail
        );
      } else {
        showAlert(els.authAlert, detail);
      }
      return;
    }
    const data = await response.json();
    if (data && data.authenticated === true) {
      state.isAuthenticated = true;
      state.authKind = data.auth_kind === "anonymous" ? "anonymous" : "passphrase";
      state.byokHasKey = false;
      state.byokUpdatedAt = null;
      state.authRecoveryAttempts = 0;
      state.authConfigured = data.configured !== false;
      showAlert(els.authAlert, "");
      if (els.logoutBtn) {
        els.logoutBtn.classList.remove("hidden");
      }
      setActiveView("home");
      if (els.videoInput && typeof els.videoInput.focus === "function") {
        els.videoInput.focus();
      }
      refreshQuota({ force: true });
    } else {
      showAlert(els.authAlert, "Authentication failed.");
    }
  } catch {
    showAlert(els.authAlert, "Could not reach the server to verify the passphrase.");
  } finally {
    if (els.authPassphraseInput) {
      els.authPassphraseInput.value = "";
    }
    setAuthControlsBusy(false);
  }
}

async function handleLogoutClick() {
  if (state.isLoggingOut) {
    return;
  }
  state.isLoggingOut = true;
  if (els.logoutBtn) {
    els.logoutBtn.disabled = true;
  }
  try {
    await fetch("/api/auth/logout", { method: "POST" });
  } catch {
    // Clear local state regardless of network outcome.
  } finally {
    state.isLoggingOut = false;
    handleUnauthenticatedSession("Signed out. Enter the access passphrase to continue.");
  }
}

function init() {
  checkHealth();
  updateClearButtonVisibility();
  resizeChatInput();
  syncResponsiveTabSemantics();
  syncVisualViewportHeight();
  syncStarterPromptsState(false);

  if (els.authForm) {
    els.authForm.addEventListener("submit", handleAuthSubmit);
  }
  if (els.logoutBtn) {
    els.logoutBtn.addEventListener("click", handleLogoutClick);
  }

  if (els.homeUsageDetailsBtn) {
    els.homeUsageDetailsBtn.addEventListener("click", () => {
      state.usageDetailsOpen = !state.usageDetailsOpen;
      renderUsageUi();
    });
  }

  if (els.homeByokBtn) {
    els.homeByokBtn.addEventListener("click", () => {
      openByokDialog(els.homeByokBtn);
    });
  }

  if (els.workspaceByokBtn) {
    els.workspaceByokBtn.addEventListener("click", () => {
      openByokDialog(els.workspaceByokBtn);
    });
  }

  if (els.byokCloseBtn) {
    els.byokCloseBtn.addEventListener("click", () => {
      if (!state.byokMutating) {
        closeByokDialog({ restoreFocus: true });
      }
    });
  }

  if (els.byokCancelBtn) {
    els.byokCancelBtn.addEventListener("click", () => {
      if (!state.byokMutating) {
        closeByokDialog({ restoreFocus: true });
      }
    });
  }

  if (els.byokModal) {
    els.byokModal.addEventListener("click", (event) => {
      if (event.target === els.byokModal && !state.byokMutating) {
        closeByokDialog({ restoreFocus: true });
      }
    });
  }

  if (els.byokToggleVisibilityBtn && els.byokKeyInput) {
    els.byokKeyInput.addEventListener("input", () => {
      if (typeof els.byokKeyInput.removeAttribute === "function") {
        els.byokKeyInput.removeAttribute("aria-invalid");
      }
    });
    els.byokToggleVisibilityBtn.addEventListener("click", () => {
      const showing = els.byokKeyInput.type === "text";
      els.byokKeyInput.type = showing ? "password" : "text";
      els.byokToggleVisibilityBtn.setAttribute("aria-pressed", showing ? "false" : "true");
      els.byokToggleVisibilityBtn.setAttribute(
        "aria-label",
        showing ? "Show API key" : "Hide API key"
      );
      els.byokToggleVisibilityBtn.textContent = showing ? "Show" : "Hide";
    });
  }

  if (els.byokForm) {
    els.byokForm.addEventListener("submit", handleByokSubmit);
  }

  if (els.byokRemoveBtn) {
    els.byokRemoveBtn.addEventListener("click", handleByokRemoveClick);
  }

  if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
    document.addEventListener("visibilitychange", () => {
      if (
        document.visibilityState === "visible" &&
        state.isAuthenticated === true &&
        Date.now() - state.lastQuotaRefreshAtMs >= QUOTA_VISIBILITY_REFRESH_THROTTLE_MS
      ) {
        refreshQuota({ force: false });
      }
    });
  }

  els.videoForm.addEventListener("submit", handleVideoSubmit);
  els.videoInput.addEventListener("input", () => {
    setSelectedSampleCard(null);
    updateClearButtonVisibility();
    showAlert(els.inputAlert, "");
    showAlert(els.sessionNotice, "");
  });

  if (els.clearUrlBtn) {
    els.clearUrlBtn.addEventListener("click", () => {
      els.videoInput.value = "";
      setSelectedSampleCard(null);
      showAlert(els.inputAlert, "");
      showAlert(els.sessionNotice, "");
      updateClearButtonVisibility();
      els.videoInput.focus();
    });
  }

  if (els.sampleUrlBtn) {
    els.sampleUrlBtn.addEventListener("click", () => {
      selectExampleVideo(SAMPLE_VIDEO_ID);
    });
  }

  if (Array.isArray(els.sampleCards)) {
    els.sampleCards.forEach((card) => {
      card.addEventListener("click", () => {
        const videoId = card.dataset.sampleVideo || "";
        selectExampleVideo(videoId);
      });
    });
  }

  if (els.brandHomeLink) {
    els.brandHomeLink.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
        return;
      }
      event.preventDefault();
      returnToHomepage();
    });
  }

  if (els.newSessionBtn) {
    els.newSessionBtn.addEventListener("click", returnToHomepage);
  }

  if (els.exportWorkspaceBtn) {
    els.exportWorkspaceBtn.addEventListener("click", () => {
      if (state.exportMenuOpen) {
        closeExportPopover({ restoreFocus: false });
      } else {
        openExportPopover();
      }
    });
  }

  if (els.exportCloseBtn) {
    els.exportCloseBtn.addEventListener("click", () => {
      closeExportPopover({ restoreFocus: true });
    });
  }

  els.exportTypeOptions.forEach((optionEl) => {
    optionEl.addEventListener("click", () => {
      if (optionEl.disabled) return;
      state.exportType = optionEl.dataset.exportType || "study-notes";
      setExportFeedback("");
      syncExportControls();
    });
  });

  els.exportFormatBtns.forEach((formatBtn) => {
    formatBtn.addEventListener("click", () => {
      if (formatBtn.disabled) return;
      state.exportFormat = formatBtn.dataset.exportFormat || "md";
      setExportFeedback("");
      syncExportControls();
    });
  });

  if (els.exportDownloadBtn) {
    els.exportDownloadBtn.addEventListener("click", handleExportDownload);
  }

  document.addEventListener("keydown", (event) => {
    if (state.byokDialogOpen) {
      if (event.key === "Escape") {
        event.preventDefault();
        if (!state.byokMutating) {
          closeByokDialog({ restoreFocus: true });
        }
        return;
      }
      trapByokDialogFocus(event);
      return;
    }
    if (event.key === "Escape" && state.exportMenuOpen) {
      event.preventDefault();
      closeExportPopover({ restoreFocus: true });
    }
  });

  document.addEventListener("click", (event) => {
    if (!state.exportMenuOpen || !els.exportMenuAnchor) {
      return;
    }
    const target = event.target;
    if (target && typeof els.exportMenuAnchor.contains === "function" && !els.exportMenuAnchor.contains(target)) {
      closeExportPopover({ restoreFocus: false });
    }
  });

  if (els.tabBtnSummary) {
    els.tabBtnSummary.addEventListener("click", () => {
      setWorkspaceTab("summary");
    });
  }

  if (els.tabBtnTranscript) {
    els.tabBtnTranscript.addEventListener("click", () => {
      setWorkspaceTab("transcript");
    });
  }

  if (els.tabBtnChat) {
    els.tabBtnChat.addEventListener("click", () => {
      setWorkspaceTab("chat");
    });
  }

  if (els.desktopTabSummary) {
    els.desktopTabSummary.addEventListener("click", () => {
      setWorkspaceTab("summary");
    });
  }

  if (els.desktopTabTranscript) {
    els.desktopTabTranscript.addEventListener("click", () => {
      setWorkspaceTab("transcript");
    });
  }

  if (els.workspaceTabs) {
    els.workspaceTabs.addEventListener("keydown", (event) => {
      const key = event.key;
      if (key !== "ArrowLeft" && key !== "ArrowRight" && key !== "Home" && key !== "End") {
        return;
      }
      event.preventDefault();
      const tabOrder = ["summary", "transcript", "chat"];
      const currentIdx = Math.max(0, tabOrder.indexOf(state.activeWorkspaceTab));
      let targetTab = state.activeWorkspaceTab;
      if (key === "Home") {
        targetTab = "summary";
      } else if (key === "End") {
        targetTab = "chat";
      } else if (key === "ArrowRight") {
        targetTab = tabOrder[(currentIdx + 1) % tabOrder.length];
      } else {
        targetTab = tabOrder[(currentIdx - 1 + tabOrder.length) % tabOrder.length];
      }
      setWorkspaceTab(targetTab);
      const targetBtn =
        targetTab === "chat"
          ? els.tabBtnChat
          : targetTab === "transcript"
            ? els.tabBtnTranscript
            : els.tabBtnSummary;
      if (targetBtn && typeof targetBtn.focus === "function") {
        targetBtn.focus();
      }
    });
  }

  if (els.leftPanelSwitcher) {
    els.leftPanelSwitcher.addEventListener("keydown", (event) => {
      const key = event.key;
      if (key !== "ArrowLeft" && key !== "ArrowRight" && key !== "Home" && key !== "End") {
        return;
      }
      event.preventDefault();
      let targetTab = state.activeLeftTab;
      if (key === "Home") {
        targetTab = "summary";
      } else if (key === "End") {
        targetTab = "transcript";
      } else {
        targetTab = state.activeLeftTab === "summary" ? "transcript" : "summary";
      }
      setWorkspaceTab(targetTab);
      const targetBtn =
        targetTab === "transcript" ? els.desktopTabTranscript : els.desktopTabSummary;
      if (targetBtn && typeof targetBtn.focus === "function") {
        targetBtn.focus();
      }
    });
  }

  if (els.transcriptSearchInput) {
    els.transcriptSearchInput.addEventListener("input", (event) => {
      const val = event && event.target ? event.target.value : els.transcriptSearchInput.value;
      applyTranscriptSearch(val);
    });
    els.transcriptSearchInput.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        if (state.transcriptQuery || (els.transcriptSearchInput.value && els.transcriptSearchInput.value.length)) {
          event.preventDefault();
          clearTranscriptSearch(true);
        }
        return;
      }
      if (event.key === "Enter") {
        event.preventDefault();
        stepTranscriptMatch(event.shiftKey ? -1 : 1);
      }
    });
  }

  if (els.transcriptPrevBtn) {
    els.transcriptPrevBtn.addEventListener("click", () => {
      stepTranscriptMatch(-1);
    });
  }

  if (els.transcriptNextBtn) {
    els.transcriptNextBtn.addEventListener("click", () => {
      stepTranscriptMatch(1);
    });
  }

  if (els.transcriptClearBtn) {
    els.transcriptClearBtn.addEventListener("click", () => {
      clearTranscriptSearch(true);
    });
  }

  if (els.starterPromptsDetails) {
    els.starterPromptsDetails.addEventListener("toggle", () => {
      if (els.starterPromptsSummary) {
        els.starterPromptsSummary.setAttribute(
          "aria-expanded",
          els.starterPromptsDetails.open ? "true" : "false"
        );
      }
    });
  }

  if (els.summaryBody) {
    els.summaryBody.addEventListener("scroll", () => {
      if (state.activeView === "workspace") {
        state.summaryScrollTop = Number(els.summaryBody.scrollTop) || 0;
      }
    });
  }

  if (els.workspaceThumb) {
    els.workspaceThumb.addEventListener("error", () => {
      const currentUrl = state.appliedThumbUrl || "";
      if (currentUrl) {
        state.failedThumbUrls.add(currentUrl);
      }
      const known =
        state.videoId && KNOWN_EXAMPLE_VIDEOS[state.videoId]
          ? KNOWN_EXAMPLE_VIDEOS[state.videoId]
          : null;
      const fallbackUrl = known ? known.artPath : DEFAULT_FALLBACK_THUMB_PATH;
      if (currentUrl !== fallbackUrl) {
        applyWorkspaceThumbnailUrl(fallbackUrl);
      }
    });
  }

  if (els.transcriptBody) {
    els.transcriptBody.addEventListener("scroll", () => {
      if (state.activeView === "workspace") {
        state.transcriptScrollTop = Number(els.transcriptBody.scrollTop) || 0;
        if (Date.now() >= state.transcriptProgrammaticScrollUntilMs) {
          state.transcriptHasMatchFocus = false;
        }
      }
    });
  }

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", () => {
      syncResponsiveTabSemantics();
      syncVisualViewportHeight();
      if (state.activeView !== "workspace") return;
      if (els.summaryBody && typeof state.summaryScrollTop === "number") {
        els.summaryBody.scrollTop = state.summaryScrollTop;
      }
      if (els.transcriptBody && typeof state.transcriptScrollTop === "number") {
        els.transcriptBody.scrollTop = state.transcriptScrollTop;
      }
      if (state.activeLeftTab === "transcript" && state.transcriptHasMatchFocus) {
        reconcileActiveTranscriptMatchPosition();
      }
      if (els.chatMessages && typeof state.chatScrollTop === "number" && state.userDetachedScroll) {
        els.chatMessages.scrollTop = state.chatScrollTop;
      }
      updateJumpToLatestButton();
    });
    if (window.visualViewport && typeof window.visualViewport.addEventListener === "function") {
      window.visualViewport.addEventListener("resize", syncVisualViewportHeight);
    }
  }

  if (els.retryVideoBtn) {
    els.retryVideoBtn.addEventListener("click", handleRetryClick);
  }

  if (els.processingSampleBtn) {
    els.processingSampleBtn.addEventListener("click", handleProcessingSampleClick);
  }

  if (els.copySummaryBtn) {
    els.copySummaryBtn.addEventListener("click", () => {
      copyTextWithFeedback(state.summaryText, els.copySummaryLabel);
    });
  }

  if (els.clearChatBtn) {
    els.clearChatBtn.addEventListener("click", handleClearChatClick);
  }

  if (els.stopStreamBtn) {
    els.stopStreamBtn.addEventListener("click", handleStopStreamClick);
  }

  if (els.chatMessages) {
    els.chatMessages.addEventListener("scroll", handleChatMessagesScroll);
  }

  if (els.jumpToLatestBtn) {
    els.jumpToLatestBtn.addEventListener("click", () => {
      scrollChatToBottom(true);
    });
  }

  els.chatInput.addEventListener("input", resizeChatInput);
  els.chatInput.addEventListener("keydown", (event) => {
    const isComposing = Boolean(event.isComposing) || event.keyCode === 229;
    if (event.key === "Enter" && !event.shiftKey && !isComposing) {
      event.preventDefault();
      if (!els.chatSendBtn.disabled && !state.isSendingQuestion) {
        submitQuestion(els.chatInput.value);
      }
    }
  });

  els.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(els.chatInput.value);
  });

  els.promptChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const question = chip.dataset.question || "";
      submitQuestion(question);
    });
  });

  checkAuthSession();
}

document.addEventListener("DOMContentLoaded", init);
