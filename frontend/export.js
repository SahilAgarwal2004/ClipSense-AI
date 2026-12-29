(function (globalScope) {
  "use strict";

  const RAW_VIDEO_ID_RE = /^[A-Za-z0-9_-]{11}$/;
  const WINDOWS_RESERVED_NAME_RE = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;
  const MAX_TITLE_SLUG_CHARS = 64;

  const EXPORT_TYPES = Object.freeze({
    "study-notes": Object.freeze({
      id: "study-notes",
      label: "Complete study notes",
      slug: "study-notes",
      formats: Object.freeze(["md"]),
      defaultFormat: "md",
    }),
    summary: Object.freeze({
      id: "summary",
      label: "Video summary",
      slug: "summary",
      formats: Object.freeze(["md", "txt"]),
      defaultFormat: "md",
    }),
    conversation: Object.freeze({
      id: "conversation",
      label: "Conversation",
      slug: "conversation",
      formats: Object.freeze(["md", "txt"]),
      defaultFormat: "md",
    }),
    transcript: Object.freeze({
      id: "transcript",
      label: "Timestamped transcript",
      slug: "transcript",
      formats: Object.freeze(["txt"]),
      defaultFormat: "txt",
    }),
  });

  function isValidVideoId(videoId) {
    return typeof videoId === "string" && RAW_VIDEO_ID_RE.test(videoId.trim());
  }

  function buildCanonicalVideoUrl(videoId) {
    if (!isValidVideoId(videoId)) {
      return null;
    }
    return `https://www.youtube.com/watch?v=${videoId.trim()}`;
  }

  function buildCanonicalTimestampUrl(videoId, startSeconds) {
    if (!isValidVideoId(videoId)) {
      return null;
    }
    if (typeof startSeconds !== "number" || !Number.isFinite(startSeconds) || startSeconds < 0) {
      return null;
    }
    return `https://www.youtube.com/watch?v=${videoId.trim()}&t=${Math.floor(startSeconds)}s`;
  }

  function sanitizeTrustedYouTubeUrl(rawUrl) {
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
      parsed.pathname !== "/watch"
    ) {
      return null;
    }
    const v = parsed.searchParams.get("v");
    if (!isValidVideoId(v)) {
      return null;
    }
    const t = parsed.searchParams.get("t");
    if (t !== null) {
      if (!/^\d+s?$/.test(t)) {
        return null;
      }
      const secs = Number.parseInt(t, 10);
      if (!Number.isFinite(secs) || secs < 0) {
        return null;
      }
      return buildCanonicalTimestampUrl(v, secs);
    }
    return buildCanonicalVideoUrl(v);
  }

  function pad2(num) {
    return String(Math.max(0, Math.floor(num))).padStart(2, "0");
  }

  /**
   * Format transcript export timestamps consistently:
   * - Under 1 hour: [MM:SS] e.g. [00:00], [04:12]
   * - 1 hour or more: [HH:MM:SS] e.g. [01:12:35]
   */
  function formatExportTimestamp(seconds) {
    if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
      return "";
    }
    const whole = Math.floor(seconds);
    const hours = Math.floor(whole / 3600);
    const minutes = Math.floor((whole % 3600) / 60);
    const secs = whole % 60;
    if (hours > 0) {
      return `${pad2(hours)}:${pad2(minutes)}:${pad2(secs)}`;
    }
    return `${pad2(minutes)}:${pad2(secs)}`;
  }

  function formatDurationLabel(seconds) {
    if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) {
      return "";
    }
    const whole = Math.floor(seconds);
    const hours = Math.floor(whole / 3600);
    const minutes = Math.floor((whole % 3600) / 60);
    const secs = whole % 60;
    if (hours > 0) {
      return `${hours}:${pad2(minutes)}:${pad2(secs)}`;
    }
    return `${minutes}:${pad2(secs)}`;
  }

  function formatExportDate(dateInput) {
    const date = dateInput instanceof Date ? dateInput : new Date(dateInput || Date.now());
    if (Number.isNaN(date.getTime())) {
      return new Date().toISOString().slice(0, 10);
    }
    return date.toISOString().slice(0, 10);
  }

  function formatTranscriptLanguageLabel(language, languageCode) {
    const rawLang = typeof language === "string" ? language.trim() : "";
    const rawCode = typeof languageCode === "string" ? languageCode.trim() : "";
    const looksLikeBareCode =
      rawLang && /^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$/.test(rawLang);
    if (rawLang && !looksLikeBareCode) {
      return rawLang;
    }
    const codeCandidate = rawCode || rawLang;
    if (!codeCandidate) {
      return "";
    }
    if (typeof Intl !== "undefined" && typeof Intl.DisplayNames === "function") {
      try {
        const display = new Intl.DisplayNames(["en"], { type: "language" });
        const resolved = display.of(codeCandidate);
        if (resolved && resolved.toLowerCase() !== codeCandidate.toLowerCase()) {
          return resolved;
        }
      } catch {
        // Ignore unsupported locale tags and fall back cleanly.
      }
    }
    return rawLang || rawCode;
  }

  function sanitizeSingleLineText(value) {
    if (typeof value !== "string") {
      return "";
    }
    return value
      .replace(/[\u0000-\u001F\u007F-\u009F]+/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function escapeMarkdownPlainInline(text) {
    const clean = sanitizeMarkdownSegment(sanitizeSingleLineText(text));
    if (!clean) {
      return "";
    }
    return clean
      .replace(/\\/g, "\\\\")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/([[\]`*_])/g, "\\$1")
      .replace(/^(\s*#)/, "\\$1");
  }

  /**
   * Neutralize raw HTML tags, remote/local Markdown images, and dangerous link schemes
   * outside fenced code blocks and inline code spans, while preserving legitimate Markdown
   * formatting (headings, lists, emphasis, code, and LaTeX math).
   */
  function sanitizeMarkdownSegment(segment) {
    if (!segment) {
      return "";
    }
    // Neutralize Markdown image references ![alt](url) so viewers never auto-fetch images.
    let safe = segment.replace(/!\[([^\]]*)\]\(([^)]*)\)/g, (_, alt) => {
      const cleanAlt = sanitizeSingleLineText(alt);
      return cleanAlt ? `[Image: ${cleanAlt}]` : "[Image]";
    });

    // Neutralize dangerous link schemes in [label](url) while keeping safe http/https links.
    safe = safe.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (full, label, rawHref) => {
      const href = String(rawHref || "").trim();
      const lower = href.toLowerCase();
      if (lower.startsWith("https://") || lower.startsWith("http://")) {
        return `[${label}](${href})`;
      }
      return label;
    });

    // Escape raw HTML tags outside code spans/blocks (e.g. <script>, <img ...>, <iframe ...>).
    safe = safe.replace(/<\/?[a-zA-Z][^>\n]*>/g, (tag) =>
      tag.replace(/</g, "&lt;").replace(/>/g, "&gt;")
    );

    return safe;
  }

  function sanitizeMarkdownContent(rawText) {
    const text = typeof rawText === "string" ? rawText.replace(/\r\n?/g, "\n").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "") : "";
    if (!text.trim()) {
      return "";
    }

    const lines = text.split("\n");
    const out = [];
    let inFence = false;
    let fenceMarker = "";

    for (const line of lines) {
      const fenceMatch = line.match(/^\s*(```+|~~~+)/);
      if (fenceMatch) {
        const marker = fenceMatch[1][0];
        if (!inFence) {
          inFence = true;
          fenceMarker = marker;
        } else if (marker === fenceMarker) {
          inFence = false;
          fenceMarker = "";
        }
        out.push(line);
        continue;
      }
      if (inFence) {
        out.push(line);
        continue;
      }

      // Split on inline code spans (`...`) so code contents remain verbatim.
      const parts = line.split(/(`[^`]*`)/g);
      const rebuilt = parts
        .map((part) => (part.startsWith("`") && part.endsWith("`") && part.length >= 2 ? part : sanitizeMarkdownSegment(part)))
        .join("");
      out.push(rebuilt);
    }

    return out.join("\n").trim();
  }

  function stripInlineMarkdownFormatting(line) {
    // Process outside inline code spans.
    const parts = line.split(/(`[^`]*`)/g);
    return parts
      .map((part) => {
        if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
          return part.slice(1, -1);
        }
        let s = part;
        s = s.replace(/!\[([^\]]*)\]\(([^)]*)\)/g, (_, alt) => (alt ? `[Image: ${alt}]` : "[Image]"));
        s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, href) => {
          const cleanHref = String(href || "").trim();
          const lower = cleanHref.toLowerCase();
          if (lower.startsWith("https://") || lower.startsWith("http://")) {
            return `${label} (${cleanHref})`;
          }
          return label;
        });
        s = s.replace(/\*\*([^*\n]+)\*\*/g, "$1");
        s = s.replace(/__([^_\n]+)__/g, "$1");
        s = s.replace(/(^|[^\w*])\*([^*\s][^*\n]*?)\*(?=[^\w*]|$)/g, "$1$2");
        s = s.replace(/(^|[^\w_])_([^_\s][^_\n]*?)_(?=[^\w_]|$)/g, "$1$2");
        s = s.replace(/<\/?[a-zA-Z][^>\n]*>/g, "");
        return s;
      })
      .join("");
  }

  function markdownToPlainText(rawMarkdown) {
    const clean = sanitizeMarkdownContent(rawMarkdown);
    if (!clean) {
      return "";
    }
    const lines = clean.split("\n");
    const out = [];
    let inFence = false;
    let fenceChar = "";

    for (const rawLine of lines) {
      const fenceMatch = rawLine.match(/^\s*(```+|~~~+)/);
      if (fenceMatch) {
        const ch = fenceMatch[1][0];
        if (!inFence) {
          inFence = true;
          fenceChar = ch;
        } else if (ch === fenceChar) {
          inFence = false;
          fenceChar = "";
        }
        continue;
      }
      if (inFence) {
        out.push(rawLine);
        continue;
      }
      if (/^\s*([-*_])(?:\s*\1){2,}\s*$/.test(rawLine)) {
        out.push("----------------------------------------");
        continue;
      }
      let line = rawLine;
      const headingMatch = line.match(/^\s{0,3}#{1,6}\s+(.+?)\s*#*$/);
      if (headingMatch) {
        line = stripInlineMarkdownFormatting(headingMatch[1]);
        out.push(line);
        continue;
      }
      const quoteMatch = line.match(/^\s*>\s?(.*)$/);
      if (quoteMatch) {
        line = stripInlineMarkdownFormatting(quoteMatch[1]);
        out.push(line);
        continue;
      }
      const bulletMatch = line.match(/^(\s*)[-*+]\s+(.*)$/);
      if (bulletMatch) {
        line = `${bulletMatch[1]}- ${stripInlineMarkdownFormatting(bulletMatch[2])}`;
        out.push(line);
        continue;
      }
      out.push(stripInlineMarkdownFormatting(line));
    }

    return out
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function sanitizeFilenameSlug(rawTitle) {
    const base = sanitizeSingleLineText(rawTitle)
      .normalize("NFKC")
      // Replace OS-reserved chars, path separators, punctuation, and symbols with hyphens,
      // while preserving Unicode letters and numbers across scripts (e.g. Hindi/Devanagari).
      .replace(/[^\p{L}\p{N}]+/gu, "-")
      .replace(/^-+|-+$/g, "")
      .replace(/[. ]+$/g, "");

    if (!base) {
      return "youtube-video";
    }
    const lowerAscii = base.toLowerCase();
    if (WINDOWS_RESERVED_NAME_RE.test(lowerAscii)) {
      return `video-${lowerAscii}`;
    }
    const truncated = Array.from(base).slice(0, MAX_TITLE_SLUG_CHARS).join("").replace(/[-. ]+$/g, "");
    if (!truncated || WINDOWS_RESERVED_NAME_RE.test(truncated.toLowerCase())) {
      return "youtube-video";
    }
    return truncated.toLowerCase();
  }

  function buildExportFilename({ title, videoId, exportType, format }) {
    const typeSpec = EXPORT_TYPES[exportType];
    if (!typeSpec) {
      throw new Error(`Unsupported export type: ${exportType}`);
    }
    const safeFormat = typeSpec.formats.includes(format) ? format : typeSpec.defaultFormat;
    const slug = sanitizeFilenameSlug(title);
    const idPart = isValidVideoId(videoId) ? videoId.trim() : "video";
    return `${slug}-${idPart}-${typeSpec.slug}.${safeFormat}`;
  }

  function collectCommittedTurns(chatHistory) {
    if (!Array.isArray(chatHistory)) {
      return [];
    }
    const turns = [];
    for (let i = 0; i < chatHistory.length; i += 1) {
      const entry = chatHistory[i];
      if (!entry || entry.role !== "user") {
        continue;
      }
      const next = chatHistory[i + 1];
      if (!next || next.role !== "ai") {
        continue;
      }
      const question = typeof entry.text === "string" ? entry.text.trim() : "";
      const answer = typeof next.text === "string" ? next.text.trim() : "";
      if (!question || !answer) {
        continue;
      }
      turns.push({
        question,
        answer,
        isAbstention: Boolean(next.isAbstention || next.is_abstention),
        sourceBasis:
          typeof next.sourceBasis === "string"
            ? next.sourceBasis
            : typeof next.source_basis === "string"
              ? next.source_basis
              : "retrieved_context",
        sources: Array.isArray(next.sources) ? next.sources : [],
      });
      i += 1;
    }
    return turns;
  }

  function deduplicateTurnTimestamps(sources, videoId) {
    if (!Array.isArray(sources) || sources.length === 0) {
      return [];
    }
    const seenSeconds = new Set();
    const refs = [];
    for (const src of sources) {
      if (!src || typeof src !== "object") {
        continue;
      }
      const hasStart =
        typeof src.startSeconds === "number" &&
        Number.isFinite(src.startSeconds) &&
        src.startSeconds >= 0;
      const fallbackUrl = sanitizeTrustedYouTubeUrl(src.url);
      let wholeSeconds = hasStart ? Math.floor(src.startSeconds) : null;
      if (wholeSeconds === null && fallbackUrl) {
        try {
          const parsed = new URL(fallbackUrl);
          const tParam = parsed.searchParams.get("t");
          if (tParam) {
            wholeSeconds = Number.parseInt(tParam, 10);
          }
        } catch {
          wholeSeconds = null;
        }
      }
      if (wholeSeconds === null || !Number.isFinite(wholeSeconds) || wholeSeconds < 0) {
        continue;
      }
      if (seenSeconds.has(wholeSeconds)) {
        continue;
      }
      const url = buildCanonicalTimestampUrl(videoId, wholeSeconds) || fallbackUrl;
      if (!url) {
        continue;
      }
      seenSeconds.add(wholeSeconds);
      refs.push({
        seconds: wholeSeconds,
        label: formatDurationLabel(wholeSeconds) || "0:00",
        url,
      });
    }
    return refs;
  }

  function buildCoverageNoticeText(summaryCoverage) {
    if (!summaryCoverage || !summaryCoverage.isSampled) {
      return "";
    }
    if (
      typeof summaryCoverage.coverageNotice === "string" &&
      summaryCoverage.coverageNotice.trim()
    ) {
      return sanitizeSingleLineText(summaryCoverage.coverageNotice);
    }
    return "Generated from evenly spaced transcript excerpts because this video exceeds the single-pass summary budget.";
  }

  function buildIdentityHeaderLines(data, { includeLanguage = true } = {}) {
    const title = sanitizeSingleLineText(data.title) || "YouTube video";
    const channel = sanitizeSingleLineText(data.channelName);
    const canonicalUrl = buildCanonicalVideoUrl(data.videoId);
    const duration = sanitizeSingleLineText(data.durationLabel);
    const language = includeLanguage
      ? formatTranscriptLanguageLabel(data.language, data.languageCode)
      : "";
    const exportDate = formatExportDate(data.exportDate);

    const meta = [];
    if (channel) meta.push(`Channel: ${channel}`);
    if (canonicalUrl) meta.push(`Video: ${canonicalUrl}`);
    if (duration) meta.push(`Duration: ${duration}`);
    if (language) meta.push(`Language: ${language}`);
    meta.push(`Exported: ${exportDate}`);
    return { title, meta };
  }

  /**
   * Shift Markdown headings outside code blocks and display math blocks so summaries nest cleanly
   * beneath a parent ## Video Summary heading without altering code comments or math syntax.
   */
  function nestMarkdownHeadings(rawMarkdown, targetBaseLevel = 3) {
    if (typeof rawMarkdown !== "string" || !rawMarkdown.trim()) {
      return "";
    }
    const lines = rawMarkdown.split("\n");
    let inFence = false;
    let fenceChar = "";
    let inDisplayMath = false;
    let mathClose = "";
    let minHeadingLevel = Infinity;

    for (const line of lines) {
      if (!inDisplayMath) {
        const fenceMatch = line.match(/^\s*(```+|~~~+)/);
        if (fenceMatch) {
          const ch = fenceMatch[1][0];
          if (!inFence) {
            inFence = true;
            fenceChar = ch;
          } else if (ch === fenceChar) {
            inFence = false;
            fenceChar = "";
          }
          continue;
        }
      }
      if (inFence) continue;

      const trimmed = line.trim();
      if (!inDisplayMath) {
        if ((trimmed.startsWith("$$") && !trimmed.slice(2).includes("$$")) || (trimmed.startsWith("\\[") && !trimmed.includes("\\]"))) {
          inDisplayMath = true;
          mathClose = trimmed.startsWith("$$") ? "$$" : "\\]";
          continue;
        }
      } else {
        if (trimmed.includes(mathClose)) {
          inDisplayMath = false;
          mathClose = "";
        }
        continue;
      }

      const hMatch = line.match(/^(\s{0,3})(#{1,6})(\s+.+)$/);
      if (hMatch) {
        minHeadingLevel = Math.min(minHeadingLevel, hMatch[2].length);
      }
    }

    if (!Number.isFinite(minHeadingLevel) || minHeadingLevel >= targetBaseLevel) {
      return rawMarkdown;
    }

    const shift = targetBaseLevel - minHeadingLevel;
    inFence = false;
    fenceChar = "";
    inDisplayMath = false;
    mathClose = "";

    return lines
      .map((line) => {
        if (!inDisplayMath) {
          const fenceMatch = line.match(/^\s*(```+|~~~+)/);
          if (fenceMatch) {
            const ch = fenceMatch[1][0];
            if (!inFence) {
              inFence = true;
              fenceChar = ch;
            } else if (ch === fenceChar) {
              inFence = false;
              fenceChar = "";
            }
            return line;
          }
        }
        if (inFence) return line;

        const trimmed = line.trim();
        if (!inDisplayMath) {
          if ((trimmed.startsWith("$$") && !trimmed.slice(2).includes("$$")) || (trimmed.startsWith("\\[") && !trimmed.includes("\\]"))) {
            inDisplayMath = true;
            mathClose = trimmed.startsWith("$$") ? "$$" : "\\]";
            return line;
          }
        } else {
          if (trimmed.includes(mathClose)) {
            inDisplayMath = false;
            mathClose = "";
          }
          return line;
        }

        const hMatch = line.match(/^(\s{0,3})(#{1,6})(\s+.+)$/);
        if (hMatch) {
          const nextLevel = Math.min(6, hMatch[2].length + shift);
          return `${hMatch[1]}${"#".repeat(nextLevel)}${hMatch[3]}`;
        }
        return line;
      })
      .join("\n");
  }

  function formatStudyNotesMarkdown(data) {
    const { title, meta } = buildIdentityHeaderLines(data, { includeLanguage: true });
    const lines = [`# ${escapeMarkdownPlainInline(title)}`, ""];
    for (const item of meta) {
      lines.push(`- ${escapeMarkdownPlainInline(item)}`);
    }

    lines.push("", "## Video Summary", "");
    const summaryMd = nestMarkdownHeadings(sanitizeMarkdownContent(data.summaryText), 3);
    if (summaryMd) {
      const coverage = buildCoverageNoticeText(data.summaryCoverage);
      if (coverage) {
        lines.push(`> Note: ${escapeMarkdownPlainInline(coverage)}`, "");
      }
      lines.push(summaryMd);
    } else if (data.summaryStatus === "failed") {
      lines.push(
        "Automatic summary generation did not complete for this video. Verified Q&A notes remain included below."
      );
    } else {
      lines.push("Summary is not yet available for this video.");
    }

    lines.push("", "## Questions and Answers", "");
    const turns = collectCommittedTurns(data.chatHistory);
    if (data.isStreaming) {
      lines.push(
        "> Note: A response was actively streaming during export. Only completed turns are included.",
        ""
      );
    }
    if (turns.length === 0) {
      lines.push("No committed questions and answers yet.");
    } else {
      turns.forEach((turn, idx) => {
        if (idx > 0) {
          lines.push("");
        }
        lines.push(`### Q${idx + 1}. ${escapeMarkdownPlainInline(turn.question)}`, "");
        lines.push(sanitizeMarkdownContent(turn.answer));
        const refs = deduplicateTurnTimestamps(turn.sources, data.videoId);
        if (refs.length > 0) {
          const heading = turn.isAbstention
            ? "Retrieved context (not sufficient to confirm):"
            : "Related moments:";
          lines.push("", heading);
          for (const ref of refs) {
            lines.push(`- [${ref.label}](${ref.url})`);
          }
        }
      });
    }

    lines.push("", "---", "", "Generated with ClipSense", "");
    return lines.join("\n");
  }

  function formatSummaryExport(data, format = "md") {
    const summaryMd = sanitizeMarkdownContent(data.summaryText);
    if (!summaryMd) {
      throw new Error("Video summary is unavailable for export.");
    }
    const { title, meta } = buildIdentityHeaderLines(data, { includeLanguage: false });
    const coverage = buildCoverageNoticeText(data.summaryCoverage);

    if (format === "txt") {
      const lines = [title, ...meta, ""];
      if (coverage) {
        lines.push(`Note: ${coverage}`, "");
      }
      lines.push(markdownToPlainText(summaryMd), "", "---", "Generated with ClipSense", "");
      return lines.join("\n");
    }

    const lines = [`# ${escapeMarkdownPlainInline(title)}`, ""];
    for (const item of meta) {
      lines.push(`- ${escapeMarkdownPlainInline(item)}`);
    }
    lines.push("", "## Video Summary", "");
    if (coverage) {
      lines.push(`> Note: ${escapeMarkdownPlainInline(coverage)}`, "");
    }
    lines.push(nestMarkdownHeadings(summaryMd, 3), "", "---", "", "Generated with ClipSense", "");
    return lines.join("\n");
  }

  function formatConversationExport(data, format = "md") {
    const turns = collectCommittedTurns(data.chatHistory);
    if (turns.length === 0) {
      throw new Error("No completed conversation turns are available to export.");
    }
    const { title, meta } = buildIdentityHeaderLines(data, { includeLanguage: false });

    if (format === "txt") {
      const lines = [`${title} — Conversation`, ...meta, ""];
      if (data.isStreaming) {
        lines.push(
          "Note: An active response was still streaming at export time and was excluded.",
          ""
        );
      }
      turns.forEach((turn, idx) => {
        if (idx > 0) {
          lines.push("");
        }
        lines.push(`Q${idx + 1}: ${sanitizeSingleLineText(turn.question)}`);
        lines.push(`A${idx + 1}: ${markdownToPlainText(turn.answer)}`);
        const refs = deduplicateTurnTimestamps(turn.sources, data.videoId);
        if (refs.length > 0) {
          const label = turn.isAbstention
            ? "Retrieved context (not sufficient to confirm):"
            : "Related moments:";
          lines.push(label);
          for (const ref of refs) {
            lines.push(`- ${ref.label} (${ref.url})`);
          }
        }
      });
      lines.push("", "---", "Generated with ClipSense", "");
      return lines.join("\n");
    }

    const lines = [`# ${escapeMarkdownPlainInline(title)} — Conversation`, ""];
    for (const item of meta) {
      lines.push(`- ${escapeMarkdownPlainInline(item)}`);
    }
    lines.push("");
    if (data.isStreaming) {
      lines.push(
        "> Note: An active response was still streaming at export time and was excluded.",
        ""
      );
    }
    turns.forEach((turn, idx) => {
      if (idx > 0) {
        lines.push("");
      }
      lines.push(`### Q${idx + 1}. ${escapeMarkdownPlainInline(turn.question)}`, "");
      lines.push(sanitizeMarkdownContent(turn.answer));
      const refs = deduplicateTurnTimestamps(turn.sources, data.videoId);
      if (refs.length > 0) {
        const heading = turn.isAbstention
          ? "Retrieved context (not sufficient to confirm):"
          : "Related moments:";
        lines.push("", heading);
        for (const ref of refs) {
          lines.push(`- [${ref.label}](${ref.url})`);
        }
      }
    });
    lines.push("", "---", "", "Generated with ClipSense", "");
    return lines.join("\n");
  }

  function formatTranscriptExport(data) {
    const payload = data.transcriptPayload;
    if (!payload || !Array.isArray(payload.segments) || payload.segments.length === 0) {
      throw new Error("Transcript is unavailable for export.");
    }
    const { title, meta } = buildIdentityHeaderLines(
      {
        ...data,
        language: payload.language || data.language,
        languageCode: payload.languageCode || data.languageCode,
      },
      { includeLanguage: true }
    );
    const lines = [`${title} — Transcript`, ...meta];
    if (payload.isGenerated === true) {
      lines.push("Captions: Auto-generated");
    }
    if (payload.transcriptStatus === "text_only") {
      lines.push("Timing: Segment timestamps are unavailable for this text-only transcript.");
    }
    lines.push("", "----------------------------------------", "");

    for (const seg of payload.segments) {
      if (!seg || typeof seg.text !== "string") {
        continue;
      }
      const cleanText = seg.text.replace(/\r\n?/g, "\n").replace(/\u0000/g, "").trim();
      if (!cleanText) {
        continue;
      }
      if (
        payload.transcriptStatus === "timestamped" &&
        typeof seg.startSeconds === "number" &&
        Number.isFinite(seg.startSeconds) &&
        seg.startSeconds >= 0
      ) {
        lines.push(`[${formatExportTimestamp(seg.startSeconds)}] ${cleanText}`);
      } else {
        lines.push(cleanText);
      }
    }

    lines.push("", "---", "Generated with ClipSense", "");
    return lines.join("\n");
  }

  function buildExportDocument({ exportType, format, workspaceData }) {
    const typeSpec = EXPORT_TYPES[exportType];
    if (!typeSpec) {
      throw new Error(`Unsupported export type: ${exportType}`);
    }
    const resolvedFormat = typeSpec.formats.includes(format) ? format : typeSpec.defaultFormat;
    let content = "";
    if (exportType === "study-notes") {
      content = formatStudyNotesMarkdown(workspaceData);
    } else if (exportType === "summary") {
      content = formatSummaryExport(workspaceData, resolvedFormat);
    } else if (exportType === "conversation") {
      content = formatConversationExport(workspaceData, resolvedFormat);
    } else if (exportType === "transcript") {
      content = formatTranscriptExport(workspaceData);
    }

    const filename = buildExportFilename({
      title: workspaceData.title,
      videoId: workspaceData.videoId,
      exportType,
      format: resolvedFormat,
    });
    const mimeType =
      resolvedFormat === "md" ? "text/markdown;charset=utf-8" : "text/plain;charset=utf-8";

    return {
      filename,
      mimeType,
      format: resolvedFormat,
      content,
    };
  }

  const api = Object.freeze({
    EXPORT_TYPES,
    isValidVideoId,
    buildCanonicalVideoUrl,
    buildCanonicalTimestampUrl,
    sanitizeTrustedYouTubeUrl,
    formatExportTimestamp,
    formatDurationLabel,
    formatExportDate,
    formatTranscriptLanguageLabel,
    sanitizeSingleLineText,
    escapeMarkdownPlainInline,
    sanitizeMarkdownContent,
    nestMarkdownHeadings,
    markdownToPlainText,
    sanitizeFilenameSlug,
    buildExportFilename,
    collectCommittedTurns,
    deduplicateTurnTimestamps,
    formatStudyNotesMarkdown,
    formatSummaryExport,
    formatConversationExport,
    formatTranscriptExport,
    buildExportDocument,
  });

  globalScope.ClipSenseExport = api;
  if (typeof module === "object" && module !== null && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
