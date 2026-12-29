(function (globalScope) {
  "use strict";

  const KATEX_VERSION = "0.19.1";
  const MAX_MATH_EXPRESSION_CHARS = 2000;
  const MAX_RENDER_CACHE_ENTRIES = 250;
  const DISALLOWED_LATEX_COMMANDS_RE =
    /\\(?:href|url|includegraphics|htmlClass|htmlId|htmlStyle|htmlData|def|gdef|edef|xdef|let)\b/;

  const KATEX_SECURITY_OPTIONS = Object.freeze({
    trust: false,
    strict: "ignore",
    throwOnError: true,
    maxSize: 10,
    maxExpand: 100,
    globalGroup: false,
    output: "htmlAndMathml",
  });

  // LRU cache of safely KaTeX-rendered DOM subtrees (never stores macros or user text state)
  const renderedNodeCache = new Map();

  function getCachedRenderedNode(cacheKey, doc) {
    if (!renderedNodeCache.has(cacheKey)) {
      return null;
    }
    const stored = renderedNodeCache.get(cacheKey);
    renderedNodeCache.delete(cacheKey);
    renderedNodeCache.set(cacheKey, stored);
    try {
      if (doc && typeof doc.importNode === "function" && stored.ownerDocument !== doc) {
        return doc.importNode(stored, true);
      }
      return stored.cloneNode(true);
    } catch {
      return null;
    }
  }

  function setCachedRenderedNode(cacheKey, node) {
    if (!node || typeof node.cloneNode !== "function") {
      return;
    }
    try {
      if (renderedNodeCache.size >= MAX_RENDER_CACHE_ENTRIES) {
        const oldestKey = renderedNodeCache.keys().next().value;
        if (oldestKey !== undefined) {
          renderedNodeCache.delete(oldestKey);
        }
      }
      renderedNodeCache.set(cacheKey, node.cloneNode(true));
    } catch {
      // Ignore cache cloning failures in minimal test mocks.
    }
  }

  function clearRenderCache() {
    renderedNodeCache.clear();
  }

  function isKatexAvailable() {
    return (
      typeof globalScope.katex === "object" &&
      globalScope.katex !== null &&
      typeof globalScope.katex.render === "function"
    );
  }

  function isEscapedAt(text, index) {
    let backslashes = 0;
    for (let i = index - 1; i >= 0 && text[i] === "\\"; i -= 1) {
      backslashes += 1;
    }
    return backslashes % 2 === 1;
  }

  function isWordChar(ch) {
    return Boolean(ch && /[A-Za-z0-9]/.test(ch));
  }

  function isValidInlineDollarContent(rawExpr) {
    if (!rawExpr || rawExpr.length > MAX_MATH_EXPRESSION_CHARS) {
      return false;
    }
    if (rawExpr.includes("\n") || rawExpr.includes("\r")) {
      return false;
    }
    // No leading or trailing whitespace immediately inside $ ... $
    if (/^\s|\s$/.test(rawExpr)) {
      return false;
    }
    // Reject obvious currency / plain numeric amounts (e.g. "50", "10.50", "5 million")
    if (/^\d[\d,.]*(?:\s*(?:k|m|b|bn|mn|million|billion|thousand|usd|eur|gbp|inr))?$/i.test(rawExpr)) {
      return false;
    }
    // If expression starts with a digit or plain prose word and contains whitespace without any math cue, keep as prose
    const hasMathCue = /[\\^_=<>+*\/{}()[\]|]/.test(rawExpr);
    if (!hasMathCue && /\s/.test(rawExpr)) {
      return false;
    }
    if (/^\d/.test(rawExpr) && !/[\\^_=+*\/{}]/.test(rawExpr)) {
      return false;
    }
    return true;
  }

  function findClosingParenMath(text, openIndex) {
    for (let i = openIndex + 2; i < text.length - 1; i += 1) {
      if (text[i] === "\n" || text[i] === "\r") {
        return -1;
      }
      if (text[i] === "\\" && text[i + 1] === ")" && !isEscapedAt(text, i)) {
        return i;
      }
    }
    return -1;
  }

  function findClosingBracketMath(text, openIndex) {
    for (let i = openIndex + 2; i < text.length - 1; i += 1) {
      if (text[i] === "\\" && text[i + 1] === "]" && !isEscapedAt(text, i)) {
        return i;
      }
    }
    return -1;
  }

  function findClosingDoubleDollar(text, openIndex) {
    for (let i = openIndex + 2; i < text.length - 1; i += 1) {
      if (text[i] === "$" && text[i + 1] === "$" && !isEscapedAt(text, i)) {
        return i;
      }
    }
    return -1;
  }

  function findClosingSingleDollar(text, openIndex) {
    // Reject obvious uppercase shell identifiers like $HOME, $PATH, $DATA_DIR
    if (/^[A-Z][A-Z0-9_]{1,}(?:$|[^A-Za-z0-9^])/.test(text.slice(openIndex + 1))) {
      return -1;
    }
    for (let i = openIndex + 1; i < text.length; i += 1) {
      const ch = text[i];
      if (ch === "\n" || ch === "\r") {
        return -1;
      }
      if (ch === "$" && !isEscapedAt(text, i)) {
        if (text[i + 1] === "$") {
          return -1;
        }
        const afterCh = text[i + 1] || "";
        // Reject $50-$100 / $HOME ... $E = mc^2$ where the delimiter starts another token
        if (isWordChar(afterCh)) {
          return -1;
        }
        const candidate = text.slice(openIndex + 1, i);
        if (isValidInlineDollarContent(candidate)) {
          return i;
        }
        return -1;
      }
    }
    return -1;
  }

  /**
   * Split an inline text string (e.g. a paragraph, heading, or list item) into
   * ordered segments of plain/markdown text, inline code spans, and math tokens.
   * Code spans and math tokens protect underscores/asterisks from Markdown emphasis.
   */
  function tokenizeInlineSegments(rawText) {
    const text = typeof rawText === "string" ? rawText : "";
    if (!text) {
      return [];
    }

    const segments = [];
    let textStart = 0;
    let i = 0;

    const pushText = (endIdx) => {
      if (endIdx > textStart) {
        segments.push({ type: "text", text: text.slice(textStart, endIdx) });
      }
    };

    while (i < text.length) {
      // 1. Protect inline code span `...` verbatim
      if (text[i] === "`" && !isEscapedAt(text, i)) {
        const closeTick = text.indexOf("`", i + 1);
        if (closeTick > i + 1 && !text.slice(i + 1, closeTick).includes("\n")) {
          pushText(i);
          segments.push({ type: "code", text: text.slice(i + 1, closeTick), raw: text.slice(i, closeTick + 1) });
          i = closeTick + 1;
          textStart = i;
          continue;
        }
      }

      // 2. Display math inside a single block: $$...$$
      if (text[i] === "$" && text[i + 1] === "$" && !isEscapedAt(text, i)) {
        const closeIdx = findClosingDoubleDollar(text, i);
        if (closeIdx > i + 2) {
          pushText(i);
          segments.push({
            type: "math",
            displayMode: true,
            tex: text.slice(i + 2, closeIdx).trim(),
            raw: text.slice(i, closeIdx + 2),
          });
          i = closeIdx + 2;
          textStart = i;
          continue;
        }
      }

      // 3. Inline display-bracket math \[...\]
      if (text[i] === "\\" && text[i + 1] === "[" && !isEscapedAt(text, i)) {
        const closeIdx = findClosingBracketMath(text, i);
        if (closeIdx > i + 2) {
          pushText(i);
          segments.push({
            type: "math",
            displayMode: true,
            tex: text.slice(i + 2, closeIdx).trim(),
            raw: text.slice(i, closeIdx + 2),
          });
          i = closeIdx + 2;
          textStart = i;
          continue;
        }
      }

      // 4. Inline paren math \(...\)
      if (text[i] === "\\" && text[i + 1] === "(" && !isEscapedAt(text, i)) {
        const closeIdx = findClosingParenMath(text, i);
        if (closeIdx > i + 2) {
          const inner = text.slice(i + 2, closeIdx).trim();
          if (inner) {
            pushText(i);
            segments.push({
              type: "math",
              displayMode: false,
              tex: inner,
              raw: text.slice(i, closeIdx + 2),
            });
            i = closeIdx + 2;
            textStart = i;
            continue;
          }
        }
      }

      // 5. Inline dollar math $...$ (conservative heuristic against currency & $HOME)
      if (text[i] === "$" && text[i + 1] !== "$" && !isEscapedAt(text, i)) {
        const prevCh = i > 0 ? text[i - 1] : "";
        if (!isWordChar(prevCh)) {
          const closeIdx = findClosingSingleDollar(text, i);
          if (closeIdx > i + 1) {
            pushText(i);
            segments.push({
              type: "math",
              displayMode: false,
              tex: text.slice(i + 1, closeIdx),
              raw: text.slice(i, closeIdx + 1),
            });
            i = closeIdx + 1;
            textStart = i;
            continue;
          }
        }
      }

      i += 1;
    }

    pushText(text.length);
    return segments;
  }

  function buildFallbackMathNode(doc, rawText, displayMode) {
    const el = doc.createElement(displayMode ? "div" : "span");
    el.className = displayMode ? "math-fallback math-fallback--display" : "math-fallback";
    el.textContent = rawText;
    return el;
  }

  function renderMathNode(doc, { tex, displayMode = false, raw = "" }) {
    const rawFallback = raw || (displayMode ? `$$${tex}$$` : `$${tex}$`);
    const trimmedTex = typeof tex === "string" ? tex.trim() : "";

    if (
      !trimmedTex ||
      trimmedTex.length > MAX_MATH_EXPRESSION_CHARS ||
      DISALLOWED_LATEX_COMMANDS_RE.test(trimmedTex) ||
      !isKatexAvailable()
    ) {
      return buildFallbackMathNode(doc, rawFallback, displayMode);
    }

    const cacheKey = `${displayMode ? "D" : "I"}:${trimmedTex}`;
    const cached = getCachedRenderedNode(cacheKey, doc);
    if (cached) {
      return cached;
    }

    const host = doc.createElement(displayMode ? "div" : "span");
    host.className = displayMode ? "math-display-scroll" : "math-inline-wrap";
    if (displayMode) {
      host.setAttribute("tabindex", "0");
      host.setAttribute("role", "region");
      host.setAttribute("aria-label", "Mathematical equation");
    }

    const katexMount = doc.createElement(displayMode ? "div" : "span");
    katexMount.className = displayMode ? "math-display-inner" : "math-inline-inner";
    host.appendChild(katexMount);

    try {
      globalScope.katex.render(trimmedTex, katexMount, {
        displayMode: Boolean(displayMode),
        trust: KATEX_SECURITY_OPTIONS.trust,
        strict: KATEX_SECURITY_OPTIONS.strict,
        throwOnError: KATEX_SECURITY_OPTIONS.throwOnError,
        maxSize: KATEX_SECURITY_OPTIONS.maxSize,
        maxExpand: KATEX_SECURITY_OPTIONS.maxExpand,
        globalGroup: KATEX_SECURITY_OPTIONS.globalGroup,
        output: KATEX_SECURITY_OPTIONS.output,
        macros: {},
      });
      setCachedRenderedNode(cacheKey, host);
      return host;
    } catch {
      return buildFallbackMathNode(doc, rawFallback, displayMode);
    }
  }

  const api = Object.freeze({
    KATEX_VERSION,
    MAX_MATH_EXPRESSION_CHARS,
    KATEX_SECURITY_OPTIONS,
    isKatexAvailable,
    isValidInlineDollarContent,
    tokenizeInlineSegments,
    renderMathNode,
    clearRenderCache,
  });

  globalScope.ClipSenseMath = api;
  if (typeof module === "object" && module !== null && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
