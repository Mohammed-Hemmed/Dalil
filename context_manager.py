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
1. Answer using the provided [RETRIEVED RAG & OCR EVIDENCE], [PERSISTENT CHAT MEMORY], and [CONVERSATION MEMORY] together with your academic expertise.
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

MEMORY_EXTRACTOR_SYSTEM_PROMPT = """You are a strict, selective long-term memory curator for a university assistant (UNIMATE).
Your job is to decide whether the user's latest message contains durable, personally relevant facts that should be remembered, updated, or deleted across future chats.

ONLY save or update:
- Student profile details (name, university, level/year, major/minor, GPA).
- Specific courses, sections, instructors, exam dates, project deadlines, or schedules.
- Durable study goals or explicit response preferences (e.g., "always explain with Python examples", "keep answers brief").
- Direct corrections or updates to an existing memory item.

NEVER save:
- Greetings, thanks, confirmations ("hi", "ok", "thanks", "مرحبا", "شكراً", "تمام").
- General knowledge or homework questions ("what is recursion?", "explain binary search", "solve x^2=4").
- One-off requests ("summarize this PDF", "translate this") without a durable personal fact.
- Assistant explanations or guesses.

Updating & Correcting Rules:
- Reuse the exact existing `key` when updating or correcting a previously stored fact (e.g., if `course.cs201.exam` exists and the user says "actually CS201 exam moved to Wednesday", emit `upsert` with the SAME `key`: `course.cs201.exam`).
- If the user retracts, drops, or asks to forget a fact, emit `delete` with that existing `key`.
- Keep `key` short, lowercase ASCII dot-notation (e.g., `student.name`, `course.cs201.exam`, `preference.style`).
- Keep `content` concise (one short factual sentence in the user's language or English).
- `category` must be one of: `profile`, `academic`, `course`, `deadline`, `preference`, `goal`, `fact`.

Respond ONLY with valid JSON:
{"actions": [{"op": "upsert", "key": "...", "category": "...", "content": "..."}, {"op": "delete", "key": "..."}]}
If nothing worth saving, updating, or deleting was said, respond with:
{"actions": []}"""

_TRIVIAL_CHAT_PHRASES = frozenset({
    "hi", "hello", "hey", "ok", "okay", "thanks", "thank you", "thx", "yes", "no", "cool", "nice", "bye",
    "مرحبا", "اهلا", "أهلا", "السلام عليكم", "وعليكم السلام", "شكرا", "شكراً", "تمام", "طيب", "اوك", "حسنا", "نعم", "لا", "ممتاز", "يعطيك العافية",
})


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


VALID_MEMORY_CATEGORIES = frozenset(
    {"profile", "academic", "course", "deadline", "preference", "goal", "fact"}
)


@dataclass(slots=True)
class MemoryItem:
    """A single selective, updatable long-term fact remembered from chat."""

    memory_id: str
    key: str
    category: str
    content: str
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemoryItem:
        now = datetime.now(timezone.utc).isoformat()
        cat = str(data.get("category", "fact")).strip().lower()
        if cat not in VALID_MEMORY_CATEGORIES:
            cat = "fact"
        return cls(
            memory_id=str(data["memory_id"]),
            key=str(data.get("key", "")).strip() or str(data["memory_id"]),
            category=cat,
            content=str(data.get("content", "")).strip(),
            created_at=str(data.get("created_at") or now),
            updated_at=str(data.get("updated_at") or now),
        )


class ChatMemoryStore:
    """Persistent, selective, updatable & correctable chat memory store."""

    def __init__(self, storage_dir: Path | None = None, *, max_items: int = 60) -> None:
        self.storage_dir = storage_dir
        self.max_items = max(1, max_items)
        if self.storage_dir is not None:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, list[MemoryItem]] = {}

    @staticmethod
    def _sanitize_namespace(namespace: str | None) -> str:
        raw = (namespace or "default").strip()
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw)
        return cleaned or "default"

    @staticmethod
    def _normalize_key(key: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", key.strip().lower()).strip("._-")
        return cleaned or "fact.general"

    def _file_path(self, namespace: str) -> Path | None:
        if self.storage_dir is None:
            return None
        ns = self._sanitize_namespace(namespace)
        return self.storage_dir / f"memory_{ns}.json"

    def _load(self, namespace: str) -> list[MemoryItem]:
        ns = self._sanitize_namespace(namespace)
        if ns in self._cache:
            return self._cache[ns]

        path = self._file_path(ns)
        items: list[MemoryItem] = []
        if path is not None and path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for entry in raw:
                        if isinstance(entry, Mapping) and entry.get("content"):
                            items.append(MemoryItem.from_dict(entry))
            except Exception as exc:
                logger.warning("Failed to load chat memory '%s': %s", path, exc)

        self._cache[ns] = items
        return items

    def _save(self, namespace: str, items: list[MemoryItem]) -> None:
        ns = self._sanitize_namespace(namespace)
        self._cache[ns] = items
        path = self._file_path(ns)
        if path is None:
            return
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps([item.to_dict() for item in items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)

    def list_items(self, namespace: str = "default") -> list[MemoryItem]:
        return list(self._load(namespace))

    def upsert_item(
        self,
        namespace: str,
        *,
        key: str,
        content: str,
        category: str = "fact",
    ) -> MemoryItem:
        cleaned_content = " ".join(content.split()).strip()
        if not cleaned_content:
            raise ValueError("Memory content cannot be empty.")

        norm_key = self._normalize_key(key)
        cat = category.strip().lower()
        if cat not in VALID_MEMORY_CATEGORIES:
            cat = "fact"

        items = self._load(namespace)
        now = datetime.now(timezone.utc).isoformat()

        for existing in items:
            if existing.key == norm_key or existing.memory_id == key:
                existing.content = cleaned_content
                existing.category = cat
                existing.updated_at = now
                self._save(namespace, items)
                return existing

        import hashlib
        digest = hashlib.sha256(f"{norm_key}|{now}".encode("utf-8")).hexdigest()[:12]
        new_item = MemoryItem(
            memory_id=f"mem_{digest}",
            key=norm_key,
            category=cat,
            content=cleaned_content,
            created_at=now,
            updated_at=now,
        )
        items.append(new_item)
        if len(items) > self.max_items:
            items = items[-self.max_items :]
        self._save(namespace, items)
        return new_item

    def update_by_id(
        self,
        namespace: str,
        memory_id: str,
        *,
        content: str | None = None,
        key: str | None = None,
        category: str | None = None,
    ) -> MemoryItem | None:
        items = self._load(namespace)
        now = datetime.now(timezone.utc).isoformat()
        for existing in items:
            if existing.memory_id == memory_id or existing.key == memory_id:
                if content is not None and content.strip():
                    existing.content = " ".join(content.split()).strip()
                if key is not None and key.strip():
                    existing.key = self._normalize_key(key)
                if category is not None and category.strip().lower() in VALID_MEMORY_CATEGORIES:
                    existing.category = category.strip().lower()
                existing.updated_at = now
                self._save(namespace, items)
                return existing
        return None

    def delete_item(self, namespace: str, key_or_id: str) -> bool:
        items = self._load(namespace)
        norm_key = self._normalize_key(key_or_id)
        kept = [
            item
            for item in items
            if item.memory_id != key_or_id and item.key != key_or_id and item.key != norm_key
        ]
        if len(kept) == len(items):
            return False
        self._save(namespace, kept)
        return True

    def clear(self, namespace: str = "default") -> None:
        self._save(namespace, [])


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
        self.memory_store = ChatMemoryStore(storage_dir=self.config.storage_dir)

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

    @staticmethod
    def _is_trivial_message(text: str) -> bool:
        cleaned = re.sub(r"[!.،؟?,]+", "", text.strip().lower())
        if len(cleaned) < 4:
            return True
        return cleaned in _TRIVIAL_CHAT_PHRASES

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any] | None:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def extract_and_update_memory(
        self,
        *,
        namespace: str = "default",
        user_query: str,
        assistant_reply: str = "",
    ) -> dict[str, Any]:
        """Selectively extract, update, or delete durable chat memories from a turn."""
        cleaned_query = user_query.strip()
        if not cleaned_query or self._is_trivial_message(cleaned_query):
            return {"upserted": [], "deleted": []}

        existing = self.memory_store.list_items(namespace)
        actions: list[dict[str, Any]] = []

        if self.qwen_client is not None:
            existing_payload = [
                {"key": item.key, "category": item.category, "content": item.content}
                for item in existing
            ]
            prompt = (
                f"Existing memories:\n{json.dumps(existing_payload, ensure_ascii=False)}\n\n"
                f"Latest user message:\n{cleaned_query}\n"
            )
            if assistant_reply.strip():
                prompt += f"\nAssistant reply (for context only, do not invent facts from it):\n{assistant_reply[:600]}\n"
            try:
                raw = self.qwen_client.generate(
                    system_prompt=MEMORY_EXTRACTOR_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=0.0,
                    max_tokens=350,
                )
                parsed = self._parse_json_object(raw)
                if parsed and isinstance(parsed.get("actions"), list):
                    actions = [a for a in parsed["actions"] if isinstance(a, dict)]
            except QwenClientError as exc:
                logger.warning("Selective memory extraction failed (%s); skipping.", exc)
        else:
            # Deterministic fallback: only explicit remember/forget instructions
            lowered = cleaned_query.lower()
            remember_match = re.match(
                r"^(?:remember(?:\s+that)?|تذكر(?:\s+أن)?|احفظ(?:\s+أن)?)\s+(.+)$",
                cleaned_query,
                flags=re.IGNORECASE,
            )
            forget_match = re.match(
                r"^(?:forget|انسى|احذف)\s+(.+)$",
                lowered,
                flags=re.IGNORECASE,
            )
            if remember_match:
                fact_text = remember_match.group(1).strip()
                actions.append(
                    {"op": "upsert", "key": "user.note", "category": "fact", "content": fact_text}
                )
            elif forget_match:
                target = forget_match.group(1).strip()
                for item in existing:
                    if target in item.content.lower() or target in item.key.lower():
                        actions.append({"op": "delete", "key": item.key})

        upserted: list[dict[str, Any]] = []
        deleted: list[str] = []
        for action in actions:
            op = str(action.get("op", "")).strip().lower()
            key = str(action.get("key", "")).strip()
            if op == "upsert" and key:
                content = str(action.get("content", "")).strip()
                category = str(action.get("category", "fact")).strip().lower()
                if content:
                    saved = self.memory_store.upsert_item(
                        namespace,
                        key=key,
                        content=content,
                        category=category,
                    )
                    upserted.append(saved.to_dict())
            elif op == "delete" and key:
                if self.memory_store.delete_item(namespace, key):
                    deleted.append(key)

        return {"upserted": upserted, "deleted": deleted}

    def _format_memory_block(self, namespace: str) -> str:
        items = self.memory_store.list_items(namespace)
        if not items:
            return ""
        lines = ["[PERSISTENT CHAT MEMORY (SELECTIVE USER FACTS & PREFERENCES)]"]
        for item in items:
            lines.append(f"- [{item.category}] ({item.key}): {item.content}")
        return "\n".join(lines)

    def build_prompt_messages(
        self,
        session_id: str,
        user_query: str,
        retrieved_chunks: Sequence[RetrievedChunk | Mapping[str, Any]] | None = None,
        *,
        system_extra: str | None = None,
        memory_namespace: str | None = None,
    ) -> list[dict[str, str]]:
        """Assemble the full stateless ``messages`` list for a Qwen API call."""
        cleaned_query = user_query.strip()
        if not cleaned_query:
            raise ValueError("user_query must be a non-empty string.")

        state = self.get_session(session_id)

        system_sections = [self.config.system_instructions.strip()]
        if system_extra and system_extra.strip():
            system_sections.append(system_extra.strip())
        memory_block = self._format_memory_block(memory_namespace or "default")
        if memory_block:
            system_sections.append(memory_block)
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
