"""Terminal CLI entry point for ClipSense."""

from __future__ import annotations

from typing import Any, Callable

from services.clipsense.config import ConfigurationError, load_config
from services.clipsense.errors import GeminiAPIError, redact_secrets
import services.clipsense.pipeline as pipeline_module
from services.clipsense.pipeline import build_rag_pipeline
from services.clipsense.qa_chain import close_operation_client_sync
from services.clipsense.transcript import TranscriptUnavailableError
from services.clipsense.url_utils import extract_video_id

_EXIT_COMMANDS = frozenset({"exit", "quit", "q"})


def run_cli(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run the interactive ClipSense terminal Q&A session."""
    try:
        settings = load_config()
    except ConfigurationError as exc:
        output_fn(f"Configuration error: {exc}")
        return 1

    output_fn("ClipSense — AI-Powered YouTube Video Summarization & QA")
    output_fn("Type 'exit' or 'quit' at any time to leave.\n")

    try:
        raw_video_input = input_fn("Enter YouTube URL or video ID: ").strip()
    except (EOFError, KeyboardInterrupt):
        output_fn("\nExiting ClipSense.")
        return 0

    if not raw_video_input or raw_video_input.lower() in _EXIT_COMMANDS:
        output_fn("Exiting ClipSense.")
        return 0

    try:
        video_id = extract_video_id(raw_video_input)
    except ValueError as exc:
        output_fn(f"Input error: {exc}")
        return 1

    output_fn(f"\nExtracting transcript and indexing video '{video_id}'...")
    try:
        qa_chain = build_rag_pipeline(video_id=video_id, settings=settings)
    except TranscriptUnavailableError as exc:
        output_fn(f"Transcript error: {redact_secrets(str(exc), [settings.gemini_api_key])}")
        return 1
    except GeminiAPIError as exc:
        output_fn(f"API error: {redact_secrets(str(exc), [settings.gemini_api_key])}")
        return 1
    except ValueError as exc:
        output_fn(f"Input error: {redact_secrets(str(exc), [settings.gemini_api_key])}")
        return 1
    except Exception as exc:  # pragma: no cover - defensive runtime boundary
        output_fn(
            f"Failed to initialize pipeline: {redact_secrets(str(exc), [settings.gemini_api_key])}"
        )
        return 1

    output_fn("Index ready! Enter your questions below.")

    while True:
        try:
            question = input_fn("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("\nExiting ClipSense.")
            return 0

        if question.lower() in _EXIT_COMMANDS:
            output_fn("Goodbye!")
            return 0

        if not question:
            output_fn("Please enter a question, or type 'exit' to quit.")
            continue

        turn_embeddings: Any = None
        turn_llm: Any = None
        try:
            if getattr(qa_chain, "requires_operation_dependencies", False) is True:
                turn_embeddings = pipeline_module.create_embeddings(
                    model=settings.embedding_model,
                    api_key=settings.gemini_api_key,
                    timeout=settings.request_timeout,
                )
                turn_llm = pipeline_module.create_llm(
                    model=settings.llm_model,
                    temperature=settings.llm_temperature,
                    api_key=settings.gemini_api_key,
                    timeout=settings.request_timeout,
                    max_retries=settings.max_retries,
                )
                answer = qa_chain.invoke(
                    question,
                    embeddings=turn_embeddings,
                    llm=turn_llm,
                )
            else:
                answer = qa_chain.invoke(question)
        except GeminiAPIError as exc:
            output_fn(f"API error: {redact_secrets(str(exc), [settings.gemini_api_key])}")
            continue
        except Exception as exc:
            output_fn(
                f"Error generating answer: {redact_secrets(str(exc), [settings.gemini_api_key])}"
            )
            continue
        finally:
            close_operation_client_sync(turn_llm)
            close_operation_client_sync(turn_embeddings)

        output_fn(f"\nAnswer:\n{answer}")


def main() -> int:
    """CLI entrypoint."""
    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())

