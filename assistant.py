"""Main orchestrator and CLI entrypoint for the Integrated OCR + RAG + Qwen system.

Provides :class:`IntegratedAssistant`, which wires together:
- :class:`ocr_pipeline.OCRProcessor` for images and scanned PDFs,
- :class:`rag_system.RAGEngine` for chunking, embeddings, and retrieval,
- :class:`context_manager.ContextManager` for local memory and prompt assembly,
- :class:`qwen_client.QwenClient` for stateless Qwen API completions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import sys
from typing import Any, Literal, Mapping, Sequence

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional at runtime
    load_dotenv = None  # type: ignore[assignment]

from context_manager import ContextConfig, ContextManager
from ocr_pipeline import OCRConfig, OCRError, OCRProcessor
from qwen_client import QwenClient, QwenClientError, QwenConfig
from rag_system import IngestReport, RAGEngine, RAGError, RetrievedChunk


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AssistantResponse:
    """Structured response returned by :meth:`IntegratedAssistant.ask`."""

    answer: str
    session_id: str
    model: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    memory_updates: dict[str, Any] = field(default_factory=dict)


class IntegratedAssistant:
    """High-level coordinator combining local OCR, RAG, memory, and stateless Qwen calls."""

    def __init__(
        self,
        *,
        ocr_processor: OCRProcessor,
        rag_engine: RAGEngine,
        context_manager: ContextManager,
        qwen_client: QwenClient,
        fallback_model: str | None = None,
    ) -> None:
        self.ocr_processor = ocr_processor
        self.rag_engine = rag_engine
        self.context_manager = context_manager
        self.qwen_client = qwen_client
        self.fallback_model = (fallback_model or os.getenv("FALLBACK_MODEL") or "").strip() or None

    @classmethod
    def from_env(
        cls,
        *,
        persist_dir: str | Path | None = None,
        session_dir: str | Path | None = None,
        ocr_engine: Literal["auto", "pytesseract", "easyocr"] | None = None,
        vector_backend: Literal["auto", "chroma", "faiss", "json"] | None = None,
        embedding_model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
    ) -> IntegratedAssistant:
        """Construct a ready-to-use :class:`IntegratedAssistant` from environment settings."""
        if load_dotenv is not None:
            load_dotenv()

        qwen_cfg = QwenConfig.from_env(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        qwen_client = QwenClient(config=qwen_cfg)

        ocr_cfg = OCRConfig.from_env()
        if ocr_engine is not None:
            ocr_cfg.engine = ocr_engine
        ocr_processor = OCRProcessor(
            config=ocr_cfg,
            vision_fallback=lambda img_bytes, mime: qwen_client.extract_text_from_image_bytes(
                img_bytes, mime_type=mime
            ),
        )

        rag_engine = RAGEngine(
            persist_dir=persist_dir,
            embedding_model=embedding_model,
            vector_backend=vector_backend,
            ocr_processor=ocr_processor,
        )

        resolved_session_dir = (
            Path(session_dir)
            if session_dir is not None
            else Path(os.getenv("SESSION_STORAGE_DIR") or "./sessions")
        )
        context_manager = ContextManager(
            qwen_client=qwen_client,
            config=ContextConfig(storage_dir=resolved_session_dir),
        )

        return cls(
            ocr_processor=ocr_processor,
            rag_engine=rag_engine,
            context_manager=context_manager,
            qwen_client=qwen_client,
            fallback_model=fallback_model,
        )

    def ingest(
        self,
        paths: Sequence[str | Path],
        *,
        recursive: bool = True,
        force_ocr: bool = False,
        strict: bool = False,
    ) -> IngestReport:
        """Ingest text docs, PDFs, and images (via OCR) into the vector store."""
        return self.rag_engine.ingest_paths(
            paths,
            recursive=recursive,
            force_ocr=force_ocr,
            strict=strict,
        )

    def ask(
        self,
        query: str,
        *,
        session_id: str = "default",
        memory_namespace: str = "default",
        top_k: int = 5,
        min_score: float | None = None,
        temperature: float | None = None,
        use_rag: bool = True,
        system_extra: str | None = None,
        history: Sequence[Mapping[str, Any]] | None = None,
        source_filter: str | None = None,
    ) -> AssistantResponse:
        """Retrieve relevant text/OCR evidence, assemble stateless prompt, and query Qwen."""
        if history:
            self.context_manager.seed_history_if_empty(
                session_id=session_id,
                history=history,
                exclude_last_user_text=query,
            )

        retrieved: list[RetrievedChunk] = []
        if use_rag:
            retrieved = self.rag_engine.retrieve(
                query,
                top_k=top_k,
                min_score=min_score,
                source_filter=source_filter,
            )

        messages = self.context_manager.build_prompt_messages(
            session_id=session_id,
            user_query=query,
            retrieved_chunks=retrieved,
            system_extra=system_extra,
            memory_namespace=memory_namespace,
        )

        try:
            qwen_reply = self.qwen_client.chat(messages, temperature=temperature)
        except QwenClientError as primary_err:
            if self.fallback_model and self.fallback_model != self.qwen_client.config.model:
                logger.warning(
                    "Primary model '%s' failed (%s); falling back to '%s'.",
                    self.qwen_client.config.model,
                    primary_err,
                    self.fallback_model,
                )
                qwen_reply = self.qwen_client.chat(
                    messages,
                    model=self.fallback_model,
                    temperature=temperature,
                )
            else:
                raise

        self.context_manager.add_turn(
            session_id=session_id,
            user_query=query,
            assistant_reply=qwen_reply.content,
        )
        memory_updates = self.context_manager.extract_and_update_memory(
            namespace=memory_namespace,
            user_query=query,
            assistant_reply=qwen_reply.content,
        )

        citations = _deduplicate_preserve_order(
            [chunk.format_citation() for chunk in retrieved]
        )
        return AssistantResponse(
            answer=qwen_reply.content,
            session_id=session_id,
            model=qwen_reply.model,
            retrieved_chunks=retrieved,
            citations=citations,
            usage=qwen_reply.usage,
            memory_updates=memory_updates,
        )

    def reset_session(self, session_id: str) -> None:
        """Clear conversation memory for ``session_id``."""
        self.context_manager.clear_session(session_id)


def _deduplicate_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assistant",
        description="Integrated Local OCR + RAG + Stateless Qwen Assistant",
    )
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="Vector store directory (defaults to RAG_PERSIST_DIR or ./rag_store).",
    )
    parser.add_argument(
        "--session-dir",
        default=None,
        help="Session JSON directory (defaults to SESSION_STORAGE_DIR or ./sessions).",
    )
    parser.add_argument(
        "--ocr-engine",
        choices=("auto", "pytesseract", "easyocr"),
        default=None,
        help="Local OCR engine to use.",
    )
    parser.add_argument(
        "--vector-backend",
        choices=("auto", "chroma", "faiss", "json"),
        default=None,
        help="Local vector store backend.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug/info logging.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = subparsers.add_parser(
        "ingest",
        help="Ingest documents, PDFs, images, or folders into the local RAG index.",
    )
    ingest_cmd.add_argument(
        "paths",
        nargs="+",
        help="Files or directories to ingest.",
    )
    ingest_cmd.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not scan directories recursively.",
    )
    ingest_cmd.add_argument(
        "--force-ocr",
        action="store_true",
        help="Run OCR on every PDF page even if native selectable text is present.",
    )

    chat_cmd = subparsers.add_parser(
        "chat",
        help="Start an interactive Q&A session backed by local RAG/OCR and stateless Qwen calls.",
    )
    chat_cmd.add_argument(
        "--session",
        default="default",
        help="Session ID for local conversation memory.",
    )
    chat_cmd.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of RAG/OCR chunks to retrieve per question.",
    )

    ask_cmd = subparsers.add_parser(
        "ask",
        help="Ask a single question non-interactively.",
    )
    ask_cmd.add_argument("question", help="User question to ask.")
    ask_cmd.add_argument("--session", default="default", help="Session ID.")
    ask_cmd.add_argument("--top-k", type=int, default=5, help="Top-K chunks to retrieve.")

    return parser


def _run_ingest(args: argparse.Namespace) -> int:
    if load_dotenv is not None:
        load_dotenv()

    ocr_cfg = OCRConfig.from_env()
    if args.ocr_engine:
        ocr_cfg.engine = args.ocr_engine
    ocr_processor = OCRProcessor(config=ocr_cfg)
    rag_engine = RAGEngine(
        persist_dir=args.persist_dir,
        vector_backend=args.vector_backend,
        ocr_processor=ocr_processor,
    )

    report = rag_engine.ingest_paths(
        args.paths,
        recursive=not args.no_recursive,
        force_ocr=args.force_ocr,
    )
    print(
        f"Ingestion complete: documents={report.documents_processed}, "
        f"ocr_records={report.ocr_records_processed}, "
        f"chunks_indexed={report.chunks_indexed}"
    )
    if report.skipped_files:
        print(f"Skipped files ({len(report.skipped_files)}):")
        for item in report.skipped_files:
            print(f"  - {item}")
    if report.errors:
        print(f"Warnings/Errors ({len(report.errors)}):")
        for err in report.errors:
            print(f"  - {err}")
    return 0


def _run_chat(args: argparse.Namespace) -> int:
    assistant = IntegratedAssistant.from_env(
        persist_dir=args.persist_dir,
        session_dir=args.session_dir,
        ocr_engine=args.ocr_engine,
        vector_backend=args.vector_backend,
    )
    session_id = args.session
    last_citations: list[str] = []

    print(
        f"Interactive Qwen OCR+RAG Chat (session='{session_id}'). "
        "Commands: /exit, /reset, /sources, /summary"
    )
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            return 0
        if user_input.lower() == "/reset":
            assistant.reset_session(session_id)
            last_citations = []
            print(f"Cleared local memory for session '{session_id}'.")
            continue
        if user_input.lower() == "/sources":
            if not last_citations:
                print("No citations from the previous turn.")
            else:
                print("Last retrieved sources:")
                for cite in last_citations:
                    print(f"  - {cite}")
            continue
        if user_input.lower() == "/summary":
            state = assistant.context_manager.get_session(session_id)
            print(state.rolling_summary or "(No rolling summary generated yet.)")
            continue

        try:
            response = assistant.ask(
                user_input,
                session_id=session_id,
                top_k=args.top_k,
            )
        except (QwenClientError, RAGError, OCRError) as exc:
            print(f"\nError: {exc}")
            continue

        last_citations = response.citations
        print(f"\nAssistant ({response.model})> {response.answer}")
        if response.citations:
            print("\nSources:")
            for cite in response.citations:
                print(f"  - {cite}")


def _run_ask(args: argparse.Namespace) -> int:
    assistant = IntegratedAssistant.from_env(
        persist_dir=args.persist_dir,
        session_dir=args.session_dir,
        ocr_engine=args.ocr_engine,
        vector_backend=args.vector_backend,
    )
    response = assistant.ask(
        args.question,
        session_id=args.session,
        top_k=args.top_k,
    )
    print(response.answer)
    if response.citations:
        print("\nSources:")
        for cite in response.citations:
            print(f"  - {cite}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s [%(name)s] %(message)s",
    )

    try:
        if args.command == "ingest":
            return _run_ingest(args)
        if args.command == "chat":
            return _run_chat(args)
        if args.command == "ask":
            return _run_ask(args)
    except (QwenClientError, RAGError, OCRError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
