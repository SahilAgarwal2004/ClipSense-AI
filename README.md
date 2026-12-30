# ClipSense

ClipSense is an AI-powered YouTube video understanding and learning assistant that transforms captioned English YouTube videos into structured summaries, searchable transcripts, and streaming multi-turn Q&A with clickable timestamp citations.

**Live Demo:** [https://clipsense.sahilagarwal.co.in](https://clipsense.sahilagarwal.co.in)

*(Hosted on Render Free; idle instances may experience cold starts, and all in-memory sessions, BYOK keys, quotas, and indexed videos reset on sleep or restart.)*

![ClipSense landing page showing the URL input, free demo usage indicator, and sample video cards](assets/screenshots/landing.png)

---

## Application Preview

| Analysis Workspace & Summary | Grounded Q&A with Timestamp Citations |
| --- | --- |
| ![ClipSense workspace showing completed summary, KaTeX math, summary and transcript tabs, export button, and usage indicator](assets/screenshots/workspace-summary.png) | ![ClipSense workspace showing a completed question and answer with inline math, clickable timestamp citations, and transcript excerpts toggle](assets/screenshots/workspace-chat.png) |

*Workspace previews captured at 1440 × 900 from the local application UI using deterministic transcript-supported fixtures derived from 3Blue1Brown's "But what is a neural network?" (`aircAruvnKk`).*

---

## Key Features

- **Grounded Summaries & Multi-Turn Q&A:** Automatically summarizes ingested videos and answers follow-up questions with prompt-instructed grounding in retrieved transcript context, asking the model to decline when evidence is insufficient. *(Stratified overflow sampling activates above `160,000` characters only when `CLIPSENSE_MAX_TRANSCRIPT_CHARS` is raised above the default `100,000`-character admission limit.)*
- **Timestamp Citations & Searchable Transcript:** Maps retrieved FAISS chunks back to transcript segment spans for clickable `?t=` YouTube links, alongside a lazy-loaded, searchable transcript tab.
- **Streaming Responses:** Delivers answers over Server-Sent Events (`POST /api/videos/{job_id}/chat/stream`) with graceful cancellation, cleanup of interrupted streams, and a synchronous JSON `/chat` fallback.
- **Conditional Native Transcript Fallback:** Extracts English captions via `youtube-transcript-api` and conditionally falls back to Supadata (`mode=native`, never AI generation) when direct retrieval is blocked — subject to `SUPADATA_API_KEY` configuration, service availability, upstream permissions, native caption availability, and Tier C quota.
- **Math Rendering & Exports:** Renders inline and display LaTeX via locally vendored KaTeX (`0.19.1`, zero CDN calls) and exports summaries, transcripts, conversations, and full study notes to `.md` and `.txt` in the browser.
- **Public Demo Security & BYOK:** Supports open anonymous sessions (`public_demo` default) with temporary, memory-only Bring-Your-Own-Key Gemini credentials (`PUT /api/auth/byok`) or optional `passphrase` mode, enforced alongside atomic rolling quotas, rate limits, same-origin CSRF validation, strict CSP, and secret redaction.

---

## Architecture

A single FastAPI process serves both the API and the zero-build Vanilla JavaScript workspace, while the terminal CLI reuses the same headless RAG service layer:

```mermaid
flowchart LR
    UI["Browser SPA (frontend/)"] -->|"HTTP / SSE"| API["FastAPI (web_app.py, backend/)"]
    CLI["Terminal CLI (main.py)"] --> Core["RAG Services (services/clipsense/)"]
    API --> Core
    Core --> YT["YouTube Captions & oEmbed"]
    Core -.->|"Fallback if blocked"| SD["Supadata (mode=native)"]
    Core --> GM["Google Gemini API"]
```

- **`backend/`:** Dual-mode auth & session-scoped BYOK vault (`auth.py`), immutable operation-scoped credential binding (`execution_credentials.py`), atomic process-local quota engine (`quota.py`), rate/concurrency limits (`rate_limit.py`), ThreadPool-backed job manager (`jobs.py`, `max_jobs=25`), schemas, and `/api` routes.
- **`services/clipsense/`:** URL validation, transcript fetching/fallback, oEmbed metadata, chunking, embeddings, in-memory FAISS (`IndexFlatL2`) with post-index credential detachment, timestamp grounding, bounded multi-turn history, stratified summarization, prompt construction, error/secret redaction, and streaming QA.
- **`frontend/`:** Semantic HTML5, CSS custom properties, Vanilla JS controller, client-side exporter, KaTeX integration (`vendor/katex/`), and SVG assets.

---

## Technology Stack

Python `3.12` (`>=3.11`), FastAPI, Uvicorn, Pydantic v2, LangChain (`langchain-core`, `langchain-community`, `langchain-google-genai`, `langchain-text-splitters`), Google Gemini (`gemini-3.5-flash-lite` generation, `gemini-embedding-001` embeddings), FAISS (`faiss-cpu`), `youtube-transcript-api`, `httpx` / `httpx2`, `requests`, Vanilla HTML/CSS/JavaScript, Server-Sent Events (SSE), and vendored KaTeX (`0.19.1`).

---

## How It Works

1. Validates a YouTube URL (`watch`, `youtu.be`, `shorts`, `embed`, `live`) or 11-character ID and enforces admission bounds (`3,600s` duration, `100,000` chars, `3,000` segments, `160` chunks by default).
2. Fetches English captions via `youtube-transcript-api` (falling back to Supadata `mode=native` only when blocked and configured) plus best-effort YouTube oEmbed metadata.
3. Splits the transcript with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`), aligns chunk spans to timestamps, embeds chunks with `gemini-embedding-001` (`3072`-dim), stores vectors in an ephemeral in-memory FAISS `IndexFlatL2` index, and immediately detaches the ingestion credential.
4. Generates an initial structured summary asynchronously (isolated from workspace readiness on failure).
5. Answers follow-up questions with bounded multi-turn history (`6` turns, `4,000` chars), top `k=4` similarity retrieval, XML delimiter escaping, `gemini-3.5-flash-lite` generation, and timestamped citations.

---

## Benchmark Evaluation and Results

The following figures come from controlled offline analysis of recorded evaluation runs across a curated dataset of **25 English YouTube videos**, **887 transcript chunks**, and **160 questions** (**128 answerable**, **32 unanswerable**). Raw evaluation datasets and third-party transcripts are excluded from this public repository; full benchmark reproduction is not bundled here.

### Production-Model Evaluation (`gemini-3.5-flash-lite`, `FAISS IndexFlatL2`, `k=4`)

| Metric | Result | Scope |
| --- | ---: | --- |
| **Hit@4** | `94.53%` (`121/128`) | Answerable questions |
| **Recall@4** | `85.94%` | Answerable questions |
| **MRR** | `0.7930` | Answerable questions |
| **nDCG@4** | `0.7739` | Answerable questions |
| **Correct abstention** | `96.88%` (`31/32`) | Unanswerable subset |
| **False abstention** | `5.47%` (`7/128`) | Answerable questions |

### Paired Model Comparison (`159` Query-Aligned Questions: `gemini-3.6-flash` to `gemini-3.5-flash-lite`)

| Metric | `gemini-3.6-flash` | `gemini-3.5-flash-lite` | Change |
| --- | ---: | ---: | ---: |
| Mean sync generation latency | `16.78s` | `5.04s` | `-69.97%` |
| Output tokens | `94,993` | `11,463` | `-87.93%` |
| Token F1 (`127` paired answerable) | `0.4206` | `0.4072` | `-0.0134` |

**Interpretation caveats:** Retrieval metrics apply to the `128` answerable questions and measure evidence coverage in the top-4 chunks — **Hit@4 is not answer-generation accuracy**. Synchronous generation latency is distinct from streaming time-to-first-token or end-to-end app latency. Token F1 and Exact Match (`0.0000` against concise references) measure unigram/exact lexical overlap rather than semantic correctness or hallucination rate, and this comparison does **not** establish statistical equivalence in answer quality. The historical benchmark ran `gemini-3.6-flash` (baseline) and `gemini-3.5-flash-lite` (with SDK retries disabled and runner-level retries); current production runs `gemini-3.5-flash-lite` with `MAX_RETRIES=3`.

---

## Local Installation and Configuration

Requires **Python `>=3.11`** (`3.12` recommended).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env` (never commit `.env`). Optionally configure:

- `SUPADATA_API_KEY` — enables native-mode Supadata transcript fallback when YouTube blocks direct requests.
- `CLIPSENSE_AUTH_MODE` — `public_demo` (default) or `passphrase` (requires `CLIPSENSE_ACCESS_PASSPHRASE`).
- `CLIPSENSE_PUBLIC_ORIGIN` — canonical HTTPS origin for CSRF checks behind TLS-terminating proxies.
- `CLIPSENSE_COOKIE_SECURE` — `auto` (default), `true` (HTTPS deployments), or `false` (local HTTP).

See `.env.example` for optional TTL, HSTS, proxy-trust, timeout, and admission/concurrency bounds.

---

## Running the Application

```bash
# Web application (single worker is mandatory)
uvicorn web_app:app --host 127.0.0.1 --port 8000 --workers 1

# Interactive CLI
python main.py
```

Open `http://127.0.0.1:8000` in your browser. Health check is exposed at `GET /api/health`.

---

## Deployment Guidance

A portable Blueprint is provided in `render.yaml` (`uvicorn web_app:app --host 0.0.0.0 --port $PORT --workers 1`, health check `/api/health`). When deploying a new instance:

1. Set `GEMINI_API_KEY` (and optional `SUPADATA_API_KEY`) as encrypted host environment variables.
2. Set **`CLIPSENSE_PUBLIC_ORIGIN`** to **your own** deployed HTTPS origin (e.g., `https://your-service.example.com`) so same-origin CSRF checks accept your browser requests.
3. Keep `CLIPSENSE_COOKIE_SECURE="true"` over HTTPS and **always run `--workers 1`** because sessions, BYOK keys, quotas, jobs, and FAISS indexes live in process-local memory.

---

## Privacy, API Key Handling, and Limitations

- **BYOK handling:** In `public_demo` mode, visitor Gemini keys stay in process memory for the active session, are detached from FAISS indexes right after embedding, and have their references cleared (`None`, session removed, `key_version` incremented) on removal, logout, expiry, eviction, or restart. *(Note: Python immutable `str` objects cannot be cryptographically zeroized in RAM.)* Keys bypass only the per-session complimentary Gemini allowance (`1` video, `5` questions); shared rolling 24-hour IP limits (`2` videos, `10` questions) and server-managed Supadata limits (`5`/session, `5`/IP, `5`/global per 24h) still apply.
- **No persistence & single worker:** All state is ephemeral; container restarts, redeploys, or free-tier idle sleep clear active sessions and indexed videos.
- **Prompting limitations:** Prompt-instructed grounding and delimiter escaping reduce unsupported answers and injection risk empirically, but cannot guarantee hallucination-free output.
- **External dependencies:** Requires English (`en`) captions and depends on YouTube, conditional Supadata, and Google Gemini availability, permissions, and quotas. Cloud datacenter IPs may trigger YouTube transcript blocks.
- **Third-party data flow:** Video IDs are sent to YouTube (and Supadata on fallback); transcript chunks and questions are sent to Google Gemini.

---

## License, Attribution, and Author

Original ClipSense source code is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Sahil Agarwal`).

Bundled KaTeX (`0.19.1`) is licensed under the MIT License (`frontend/vendor/katex/LICENSE`). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details. External YouTube content, provider APIs, and third-party trademarks are not covered by the ClipSense license.

**Author:** [Sahil Agarwal](https://github.com/SahilAgarwal2004)
