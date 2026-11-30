"""Stateless-API conversation memory and prompt assembly manager.

Because the Qwen API does not retain conversation state across requests,
:class:`ContextManager` maintains local session history (in memory with optional
atomic JSON persistence), keeps a sliding window of recent turns, compresses
older turns into a rolling summary via :class:`qwen_client.QwenClient`, and
assembles clean, grounded prompt messages for every call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from qwen_client import QwenClient, QwenClientError
from rag_system import RetrievedChunk


logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_INSTRUCTIONS = """You are UNIMATE, a precise, friendly, and helpful university academic & document assistant.

Grounding & Accuracy Rules:
1. Answer using the provided [RETRIEVED RAG & OCR EVIDENCE] and [CONVERSATION MEMORY] together with your academic expertise.
2. When citing facts from uploaded documents or images, mention the source file (and page/frame when provided).
3. Retrieved OCR excerpts come from optical character recognition on images or scanned PDFs (including Arabic, English, or mixed bilingual documents); minor spelling/formatting noise may exist—interpret cautiously without inventing missing words.
4. Reply in the language of the user's question (Arabic or English) unless requested otherwise, using clean Markdown formatting and keeping cited terms/numbers accurate.
5. If the user asks specifically about an uploaded document and the provided evidence does not contain enough information, state clearly what is missing or unknown without fabricating document facts or citations."""

SUMMARIZER_SYSTEM_PROMPT = (
    "You compress conversation history into a concise, factual rolling memory summary. "
    "Preserve key user goals, decisions, constraints, file/document names, numbers, and "
    "unresolved questions. Omit filler and pleasantries. Respond with plain bullet points or "
    "short paragraphs under 250 words."
)


@dataclass(slots=True)
class TurnMessage:
    """A single stored user or assistant message."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass(slots=True)
class SessionState:
    """Local persistent state for a conversation session."""

    session_id: str
    rolling_summary: str = ""
    recent_messages: list[TurnMessage] = field(default_factory=list)
    total_messages_seen: int = 0
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "rolling_summary": self.rolling_summary,
            "recent_messages": [asdict(msg) for msg in self.recent_messages],
            "total_messages_seen": self.total_messages_seen,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionState:
        raw_msgs = data.get("recent_messages") or []
        parsed_msgs: list[TurnMessage] = []
        for item in raw_msgs:
            if not isinstance(item, Mapping):
                continue
            role = item.get("role")
            if role not in ("user", "assistant"):
                continue
            parsed_msgs.append(
                TurnMessage(
                    role=role,
                    content=str(item.get("content", "")),
                    timestamp=str(
                        item.get("timestamp") or datetime.now(timezone.utc).isoformat()
                    ),
                )
            )
        return cls(
            session_id=str(data["session_id"]),
            rolling_summary=str(data.get("rolling_summary", "")),
            recent_messages=parsed_msgs,
            total_messages_seen=int(data.get("total_messages_seen", len(parsed_msgs))),
            updated_at=str(
                data.get("updated_at") or datetime.now(timezone.utc).isoformat()
            ),
        )


@dataclass(slots=True)
class ContextConfig:
    """Configuration for sliding-window memory, rolling summarization, and persistence."""

    max_recent_messages: int = 10
    summary_trigger_messages: int = 14
    summary_trigger_tokens: int = 2800
    max_summary_chars: int = 2400
    system_instructions: str = DEFAULT_SYSTEM_INSTRUCTIONS
    storage_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.max_recent_messages < 2:
            raise ValueError("max_recent_messages must be >= 2.")
        if self.summary_trigger_messages < self.max_recent_messages:
            self.summary_trigger_messages = self.max_recent_messages


class ContextManager:
    """Manages local multi-turn state and builds stateless Qwen prompt payloads."""

    def __init__(
        self,
        *,
        qwen_client: QwenClient | None = None,
        config: ContextConfig | None = None,
        storage_dir: str | Path | None = None,
    ) -> None:
        self.qwen_client = qwen_client
        if config is not None:
            self.config = config
        else:
            resolved_dir = (
                Path(storage_dir)
                if storage_dir is not None
                else (
                    Path(os.getenv("SESSION_STORAGE_DIR"))
                    if os.getenv("SESSION_STORAGE_DIR")
                    else None
                )
            )
            self.config = ContextConfig(storage_dir=resolved_dir)

        if self.config.storage_dir is not None:
            self.config.storage_dir.mkdir(parents=True, exist_ok=True)

        self._sessions: dict[str, SessionState] = {}

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Fast heuristic token estimator (~4 characters per token)."""
        return max(1, (len(text) + 3) // 4)

    @staticmethod
    def _sanitize_session_id(session_id: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", session_id.strip())
        return cleaned or "default"

    def _session_file(self, session_id: str) -> Path | None:
        if self.config.storage_dir is None:
            return None
        safe_name = self._sanitize_session_id(session_id)
        return self.config.storage_dir / f"{safe_name}.json"

    def get_session(self, session_id: str) -> SessionState:
        """Return existing session state (from memory or disk) or initialize a new one."""
        if session_id in self._sessions:
            return self._sessions[session_id]

        path = self._session_file(session_id)
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                state = SessionState.from_dict(data)
                self._sessions[session_id] = state
                return state
            except Exception as exc:
                logger.warning("Failed to load session '%s' from disk: %s", session_id, exc)

        state = SessionState(session_id=session_id)
        self._sessions[session_id] = state
        return state

    def _persist_session(self, state: SessionState) -> None:
        path = self._session_file(state.session_id)
        if path is None:
            return
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)

    def clear_session(self, session_id: str) -> None:
        """Delete a session from memory and disk."""
        self._sessions.pop(session_id, None)
        path = self._session_file(session_id)
        if path is not None and path.is_file():
            path.unlink()

    def seed_history_if_empty(
        self,
        session_id: str,
        history: Sequence[Mapping[str, Any]] | None,
        *,
        exclude_last_user_text: str | None = None,
    ) -> SessionState:
        """Seed a newly initialized session from frontend-provided history."""
        state = self.get_session(session_id)
        if state.recent_messages or state.rolling_summary or not history:
            return state

        items = list(history)
        if (
            exclude_last_user_text
            and items
            and items[-1].get("role") == "user"
            and str(items[-1].get("content", "")).strip() == exclude_last_user_text.strip()
        ):
            items = items[:-1]

        now = datetime.now(timezone.utc).isoformat()
        for item in items:
            role = item.get("role")
            content = str(item.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                state.recent_messages.append(TurnMessage(role=role, content=content, timestamp=now))
                state.total_messages_seen += 1

        if state.recent_messages:
            state.updated_at = now
            self._maybe_compress_history(state)
            self._persist_session(state)
        return state

    def add_turn(self, session_id: str, user_query: str, assistant_reply: str) -> SessionState:
        """Record a completed user/assistant turn and trigger rolling summarization if needed."""
        state = self.get_session(session_id)
        now = datetime.now(timezone.utc).isoformat()
        state.recent_messages.append(
            TurnMessage(role="user", content=user_query.strip(), timestamp=now)
        )
        state.recent_messages.append(
            TurnMessage(role="assistant", content=assistant_reply.strip(), timestamp=now)
        )
        state.total_messages_seen += 2
        state.updated_at = now

        self._maybe_compress_history(state)
        self._persist_session(state)
        return state

    def _maybe_compress_history(self, state: SessionState) -> None:
        """Compress older turns into ``state.rolling_summary`` when thresholds are exceeded."""
        recent_tokens = sum(self.estimate_tokens(m.content) for m in state.recent_messages)
        exceeds_count = len(state.recent_messages) > self.config.summary_trigger_messages
        exceeds_tokens = (
            recent_tokens > self.config.summary_trigger_tokens
            and len(state.recent_messages) > self.config.max_recent_messages
        )
        if not (exceeds_count or exceeds_tokens):
            return

        keep_count = self.config.max_recent_messages
        split_idx = len(state.recent_messages) - keep_count
        if split_idx <= 0:
            return
        if (
            split_idx < len(state.recent_messages)
            and state.recent_messages[split_idx].role == "assistant"
            and split_idx > 1
        ):
            split_idx -= 1

        evicted = state.recent_messages[:split_idx]
        state.recent_messages = state.recent_messages[split_idx:]
        if not evicted:
            return

        state.rolling_summary = self._summarize_evicted_turns(
            previous_summary=state.rolling_summary,
            evicted_messages=evicted,
        )

    def _summarize_evicted_turns(
        self,
        *,
        previous_summary: str,
        evicted_messages: Sequence[TurnMessage],
    ) -> str:
        transcript_lines = [
            f"{msg.role.upper()}: {msg.content}" for msg in evicted_messages
        ]
        transcript = "\n".join(transcript_lines)

        if self.qwen_client is not None:
            prompt_parts: list[str] = []
            if previous_summary.strip():
                prompt_parts.append(
                    f"Existing conversation summary:\n{previous_summary.strip()}"
                )
            prompt_parts.append(f"New turns to fold into the summary:\n{transcript}")
            prompt_parts.append(
                "Return an updated, unified summary preserving key facts, entities, "
                "file/image references, and open questions."
            )
            try:
                summary = self.qwen_client.generate(
                    system_prompt=SUMMARIZER_SYSTEM_PROMPT,
                    user_prompt="\n\n".join(prompt_parts),
                    temperature=0.1,
                    max_tokens=450,
                ).strip()
                if summary:
                    return summary[: self.config.max_summary_chars]
            except QwenClientError as exc:
                logger.warning(
                    "Qwen summarization failed (%s); using deterministic fallback.", exc
                )

        return self._deterministic_summary_fallback(previous_summary, evicted_messages)

    def _deterministic_summary_fallback(
        self,
        previous_summary: str,
        evicted_messages: Sequence[TurnMessage],
    ) -> str:
        """Compact older turns deterministically when no LLM summarizer is available."""
        snippets: list[str] = []
        if previous_summary.strip():
            snippets.append(previous_summary.strip())
        for msg in evicted_messages:
            compact = " ".join(msg.content.split())
            if len(compact) > 180:
                compact = compact[:177] + "..."
            snippets.append(f"- {msg.role}: {compact}")
        combined = "\n".join(snippets)
        if len(combined) > self.config.max_summary_chars:
            combined = "...\n" + combined[-(self.config.max_summary_chars - 4) :]
        return combined

    @staticmethod
    def _format_evidence_block(
        retrieved_chunks: Sequence[RetrievedChunk | Mapping[str, Any]] | None,
    ) -> str:
        if not retrieved_chunks:
            return (
                "[RETRIEVED RAG & OCR EVIDENCE]\n"
                "No relevant document or OCR excerpts were retrieved for this query."
            )

        blocks: list[str] = ["[RETRIEVED RAG & OCR EVIDENCE]"]
        for idx, item in enumerate(retrieved_chunks, start=1):
            if isinstance(item, RetrievedChunk):
                citation = item.format_citation()
                text = item.text
            else:
                source = Path(str(item.get("source", "unknown"))).name
                modality = str(item.get("modality", "unknown"))
                page = item.get("page_or_frame")
                score = item.get("score")
                parts = [f"source={source}", f"modality={modality}"]
                if page is not None:
                    parts.append(f"page={page}")
                if score is not None:
                    parts.append(f"score={float(score):.3f}")
                citation = " | ".join(parts)
                text = str(item.get("text", ""))

            blocks.append(f"--- Evidence {idx} ({citation}) ---\n{text.strip()}")

        return "\n\n".join(blocks)

    def build_prompt_messages(
        self,
        session_id: str,
        user_query: str,
        retrieved_chunks: Sequence[RetrievedChunk | Mapping[str, Any]] | None = None,
        *,
        system_extra: str | None = None,
    ) -> list[dict[str, str]]:
        """Assemble the full stateless ``messages`` list for a Qwen API call."""
        cleaned_query = user_query.strip()
        if not cleaned_query:
            raise ValueError("user_query must be a non-empty string.")

        state = self.get_session(session_id)

        system_sections = [self.config.system_instructions.strip()]
        if system_extra and system_extra.strip():
            system_sections.append(system_extra.strip())
        if state.rolling_summary.strip():
            system_sections.append(
                "[CONVERSATION MEMORY - ROLLING SUMMARY OF EARLIER TURNS]\n"
                f"{state.rolling_summary.strip()}"
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": "\n\n".join(system_sections)}
        ]

        for turn in state.recent_messages:
            if turn.content.strip():
                messages.append({"role": turn.role, "content": turn.content})

        evidence_block = self._format_evidence_block(retrieved_chunks)
        current_turn_content = (
            f"{evidence_block}\n\n"
            f"[CURRENT USER QUESTION]\n{cleaned_query}"
        )
        messages.append({"role": "user", "content": current_turn_content})
        return messages
