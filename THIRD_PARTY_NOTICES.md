# Third-Party Notices

Original ClipSense application source code is licensed under the MIT License (`LICENSE`). Third-party libraries, bundled assets, external provider services, and user-retrieved content remain governed by their own licenses and terms.

## Vendored Frontend Assets

### KaTeX (`0.19.1`)

- **License:** MIT License (`frontend/vendor/katex/LICENSE`)
- **Copyright:** Copyright (c) 2013-2020 Khan Academy and other contributors
- **Homepage:** https://katex.org
- **Source Package:** `https://registry.npmjs.org/katex/-/katex-0.19.1.tgz`
- **SHA-512 Integrity:** `sha512-jG8uKntjSEcm2EpQOh0XturpPuuC9r3Sq5HLHdsFdWZT27E672SF19QEi+of0/YeOy15lDgRhKvr5614uRrEfA==`
- **Bundled Files:** `frontend/vendor/katex/` (`63` files: `katex.min.js`, `katex.min.css`, `LICENSE`, and `60` font files in `fonts/` — `.woff2`, `.woff`, `.ttf`).

## External Python Dependencies (Not Vendored)

Runtime packages declared in `requirements.txt` and `pyproject.toml` are installed from PyPI under their respective upstream licenses: `youtube-transcript-api`, `langchain`, `langchain-community`, `langchain-google-genai`, `langchain-core`, `langchain-text-splitters`, `faiss-cpu`, `python-dotenv`, `fastapi`, `uvicorn`, `google-genai`, `httpx`, `httpx2`, `pydantic`, `requests`, and `starlette`.

## External Services, Models, and Content

The MIT License for ClipSense does **not** grant rights over external YouTube videos or captions, Google Gemini models or APIs, Supadata APIs, or third-party trademarks (including YouTube, Google, Gemini, and Supadata). Users are responsible for complying with the terms of service and copyright policies of any external platforms and APIs they access.
