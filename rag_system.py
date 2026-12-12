"""Local RAG ingestion, chunking, embedding, and vector retrieval engine.

Supports plain text (``.txt``, ``.md``, ``.csv``, ``.py``, ``.json``), native PDF
text (``.pdf``), standalone images (via :class:`ocr_pipeline.OCRProcessor`), and
structured OCR records produced by ``ocr_pipeline.py``. Embeddings default to a
local ``sentence-transformers`` model (with a lightweight multilingual n-gram
hash fallback when unavailable), and vectors persist locally via ChromaDB,
FAISS, or a zero-dependency JSON vector store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Protocol, Sequence

from ocr_pipeline import (
    IMAGE_EXTENSIONS,
    MissingOCRDependencyError,
    OCRError,
    OCRProcessor,
    OCRRecord,
)


logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".csv", ".py", ".json"})
PDF_EXTENSIONS = frozenset({".pdf"})
DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class RAGError(RuntimeError):
    """Base exception for RAG ingestion and retrieval errors."""


class MissingRAGDependencyError(RAGError):
    """Raised when required embedding or vector-store packages are absent."""


@dataclass(slots=True)
class ChunkRecord:
    """A text chunk paired with provenance metadata prior to indexing."""

    chunk_id: str
    text: str
    source: str
    modality: str
    chunk_index: int
    page_or_frame: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievedChunk:
    """A ranked chunk returned from vector similarity retrieval."""

    chunk_id: str
    text: str
    score: float
    source: str
    modality: str
    chunk_index: int
    page_or_frame: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def format_citation(self) -> str:
        """Render a concise source citation label for prompts and CLI output."""
        source_name = Path(self.source).name or self.source
        parts = [f"source={source_name}", f"modality={self.modality}"]
        if self.page_or_frame is not None:
            parts.append(f"page={self.page_or_frame}")
        parts.append(f"chunk={self.chunk_index}")
        parts.append(f"score={self.score:.3f}")
        return " | ".join(parts)


@dataclass(slots=True)
class IngestReport:
    """Summary of an :meth:`RAGEngine.ingest_paths` run."""

    documents_processed: int = 0
    ocr_records_processed: int = 0
    chunks_indexed: int = 0
    skipped_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class EmbeddingProvider(Protocol):
    """Interface for dense text embedding models."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode document chunks into normalized embedding vectors."""

    def embed_query(self, text: str) -> list[float]:
        """Encode a single query into a normalized embedding vector."""


class VectorStoreBackend(Protocol):
    """Interface for persistent local vector databases."""

    def upsert(self, chunks: Sequence[ChunkRecord], embeddings: Sequence[Sequence[float]]) -> None:
        """Insert or update chunks and their dense vectors."""

    def query(
        self,
        embedding: Sequence[float],
        top_k: int,
        modality_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` most similar chunks."""

    def count(self) -> int:
        """Return total number of indexed chunks."""


class TextChunker:
    """Overlapping structure-aware text splitter."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        """Split ``text`` into overlapping chunks preserving natural boundaries."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        chunks: list[str] = []
        start = 0
        text_len = len(cleaned)
        min_advance = max(1, self.chunk_size - self.chunk_overlap)

        while start < text_len:
            raw_end = min(start + self.chunk_size, text_len)
            end = raw_end

            if raw_end < text_len:
                window = cleaned[start:raw_end]
                split_offset = self._find_best_split_point(window)
                if split_offset is not None and split_offset >= self.chunk_size // 3:
                    end = start + split_offset

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= text_len:
                break

            next_start = max(start + min_advance, end - self.chunk_overlap)
            if next_start <= start:
                next_start = start + min_advance
            start = next_start

        return chunks

    @staticmethod
    def _find_best_split_point(window: str) -> int | None:
        for separator in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
            idx = window.rfind(separator)
            if idx != -1:
                return idx + len(separator)
        return None


class LocalHashEmbedder:
    """Zero-dependency multilingual word + character n-gram hash embedder fallback."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        normalized = " ".join(text.lower().split())
        if not normalized:
            return vec

        tokens = re.findall(r"[\w\u0600-\u06FF]+", normalized)
        for tok in tokens:
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            vec[h % self.dim] += 2.0
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    gh = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "little")
                    vec[gh % self.dim] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class SentenceTransformerEmbedder:
    """Local embedding provider backed by ``sentence-transformers``."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str | None = None,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.allow_fallback = allow_fallback
        self._model: Any = None
        self._fallback: LocalHashEmbedder | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._fallback is not None:
            return None
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            if self.allow_fallback:
                logger.warning("sentence-transformers not installed; using LocalHashEmbedder fallback.")
                self._fallback = LocalHashEmbedder()
                return None
            raise MissingRAGDependencyError(
                "sentence-transformers is required for local embeddings. "
                "Install with `pip install sentence-transformers`."
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.device:
            kwargs["device"] = self.device
        try:
            self._model = SentenceTransformer(self.model_name, **kwargs)
            return self._model
        except Exception as exc:
            if self.allow_fallback:
                logger.warning("Failed to load SentenceTransformer '%s' (%s); using LocalHashEmbedder fallback.", self.model_name, exc)
                self._fallback = LocalHashEmbedder()
                return None
            raise RAGError(f"Failed to load SentenceTransformer '{self.model_name}': {exc}") from exc

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        if model is None and self._fallback is not None:
            return self._fallback.embed_documents(texts)
        vectors = model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        model = self._load_model()
        if model is None and self._fallback is not None:
            return self._fallback.embed_query(text)
        vector = model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)


class ChromaVectorStore:
    """Persistent local vector store powered by ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "integrated_rag_chunks",
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise MissingRAGDependencyError(
                "chromadb is not installed. Install with `pip install chromadb`."
            ) from exc

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _sanitize_metadata(chunk: ChunkRecord) -> dict[str, str | int | float | bool]:
        meta: dict[str, str | int | float | bool] = {
            "source": chunk.source,
            "modality": chunk.modality,
            "chunk_index": int(chunk.chunk_index),
        }
        if chunk.page_or_frame is not None:
            meta["page_or_frame"] = int(chunk.page_or_frame)

        for key, value in chunk.metadata.items():
            if value is None or key in meta:
                continue
            if isinstance(value, (str, int, float, bool)):
                meta[str(key)] = value
            else:
                meta[str(key)] = json.dumps(value, ensure_ascii=False)
        return meta

    def upsert(self, chunks: Sequence[ChunkRecord], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=[list(e) for e in embeddings],
            metadatas=[self._sanitize_metadata(c) for c in chunks],
        )

    def query(
        self,
        embedding: Sequence[float],
        top_k: int,
        modality_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [list(embedding)],
            "n_results": min(top_k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if modality_filter:
            kwargs["where"] = {"modality": modality_filter}

        results = self._collection.query(**kwargs)
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = dict(metas[idx] or {}) if idx < len(metas) else {}
            distance = float(dists[idx]) if idx < len(dists) and dists[idx] is not None else 1.0
            score = max(0.0, 1.0 - distance)
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(docs[idx]) if idx < len(docs) else "",
                    score=score,
                    source=str(meta.get("source", "unknown")),
                    modality=str(meta.get("modality", "unknown")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    page_or_frame=(
                        int(meta["page_or_frame"])
                        if meta.get("page_or_frame") is not None
                        else None
                    ),
                    metadata=meta,
                )
            )
        return retrieved

    def count(self) -> int:
        return int(self._collection.count())


class FaissVectorStore:
    """Persistent local vector store powered by FAISS (``faiss-cpu``) + JSON metadata."""

    def __init__(self, persist_dir: str | Path) -> None:
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise MissingRAGDependencyError(
                "faiss-cpu and numpy are required for FaissVectorStore. "
                "Install with `pip install faiss-cpu numpy`."
            ) from exc

        self._faiss = faiss
        self._np = np
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.persist_dir / "index.faiss"
        self._records_path = self.persist_dir / "records.json"

        self._records: list[dict[str, Any]] = []
        self._id_to_pos: dict[str, int] = {}
        self._index: Any = None
        self._load()

    def _load(self) -> None:
        if self._records_path.is_file():
            with self._records_path.open("r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, list):
                self._records = loaded
                self._id_to_pos = {
                    str(item["chunk_id"]): idx for idx, item in enumerate(self._records)
                }

        if self._index_path.is_file():
            self._index = self._faiss.read_index(str(self._index_path))

    def _save(self) -> None:
        if self._index is not None:
            self._faiss.write_index(self._index, str(self._index_path))
        tmp_path = self._records_path.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(self._records, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self._records_path)

    def _normalize_matrix(self, embeddings: Sequence[Sequence[float]]) -> Any:
        arr = self._np.asarray(embeddings, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = self._np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def upsert(self, chunks: Sequence[ChunkRecord], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        matrix = self._normalize_matrix(embeddings)
        dim = int(matrix.shape[1])

        has_existing = any(c.chunk_id in self._id_to_pos for c in chunks)
        if not has_existing and (self._index is None or self._index.d == dim):
            if self._index is None:
                self._index = self._faiss.IndexFlatIP(dim)
            self._index.add(matrix)
            for chunk, vec in zip(chunks, matrix.tolist()):
                self._id_to_pos[chunk.chunk_id] = len(self._records)
                self._records.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.text,
                        "source": chunk.source,
                        "modality": chunk.modality,
                        "chunk_index": chunk.chunk_index,
                        "page_or_frame": chunk.page_or_frame,
                        "metadata": chunk.metadata,
                        "vector": vec,
                    }
                )
            self._save()
            return

        for chunk, vec in zip(chunks, matrix.tolist()):
            entry = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source": chunk.source,
                "modality": chunk.modality,
                "chunk_index": chunk.chunk_index,
                "page_or_frame": chunk.page_or_frame,
                "metadata": chunk.metadata,
                "vector": vec,
            }
            if chunk.chunk_id in self._id_to_pos:
                self._records[self._id_to_pos[chunk.chunk_id]] = entry
            else:
                self._id_to_pos[chunk.chunk_id] = len(self._records)
                self._records.append(entry)

        all_vectors = self._np.asarray(
            [item["vector"] for item in self._records], dtype="float32"
        )
        self._index = self._faiss.IndexFlatIP(dim)
        self._index.add(all_vectors)
        self._save()

    def query(
        self,
        embedding: Sequence[float],
        top_k: int,
        modality_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if self._index is None or not self._records or top_k <= 0:
            return []

        q_vec = self._normalize_matrix([embedding])
        search_k = len(self._records) if modality_filter else min(top_k, len(self._records))
        scores, indices = self._index.search(q_vec, search_k)

        retrieved: list[RetrievedChunk] = []
        for score_val, pos in zip(scores[0].tolist(), indices[0].tolist()):
            if pos < 0 or pos >= len(self._records):
                continue
            rec = self._records[pos]
            if modality_filter and rec.get("modality") != modality_filter:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(rec["chunk_id"]),
                    text=str(rec["text"]),
                    score=float(score_val),
                    source=str(rec["source"]),
                    modality=str(rec["modality"]),
                    chunk_index=int(rec["chunk_index"]),
                    page_or_frame=rec.get("page_or_frame"),
                    metadata=dict(rec.get("metadata") or {}),
                )
            )
            if len(retrieved) >= top_k:
                break
        return retrieved

    def count(self) -> int:
        return len(self._records)


class JsonVectorStore:
    """Zero-dependency persistent JSON vector store fallback."""

    def __init__(self, persist_dir: str | Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._records_path = self.persist_dir / "records.json"
        self._records: list[dict[str, Any]] = []
        self._id_to_pos: dict[str, int] = {}
        self._load()

    def _load(self) -> None:
        if self._records_path.is_file():
            try:
                loaded = json.loads(self._records_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self._records = loaded
                    self._id_to_pos = {
                        str(item["chunk_id"]): idx for idx, item in enumerate(self._records)
                    }
            except Exception as exc:
                logger.warning("Failed to load JSON vector store '%s': %s", self._records_path, exc)

    def _save(self) -> None:
        tmp_path = self._records_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(self._records, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, self._records_path)

    @staticmethod
    def _normalize_vec(vec: Sequence[float]) -> list[float]:
        norm = math.sqrt(sum(float(v) * float(v) for v in vec))
        if norm <= 0:
            return [float(v) for v in vec]
        return [float(v) / norm for v in vec]

    def upsert(self, chunks: Sequence[ChunkRecord], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        for chunk, raw_vec in zip(chunks, embeddings):
            entry = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source": chunk.source,
                "modality": chunk.modality,
                "chunk_index": chunk.chunk_index,
                "page_or_frame": chunk.page_or_frame,
                "metadata": chunk.metadata,
                "vector": self._normalize_vec(raw_vec),
            }
            if chunk.chunk_id in self._id_to_pos:
                self._records[self._id_to_pos[chunk.chunk_id]] = entry
            else:
                self._id_to_pos[chunk.chunk_id] = len(self._records)
                self._records.append(entry)
        self._save()

    @staticmethod
    def _matches_source(record_source: str, source_filter: str | Sequence[str] | None) -> bool:
        if not source_filter:
            return True
        if isinstance(source_filter, (list, tuple, set)):
            return any(
                JsonVectorStore._matches_source(record_source, sf)
                for sf in source_filter
                if sf
            )
        if record_source == source_filter:
            return True
        return Path(record_source).name == Path(source_filter).name

    def query(
        self,
        embedding: Sequence[float],
        top_k: int,
        modality_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self._records or top_k <= 0:
            return []
        q_vec = self._normalize_vec(embedding)
        scored: list[tuple[float, dict[str, Any]]] = []
        for rec in self._records:
            if modality_filter and rec.get("modality") != modality_filter:
                continue
            if not self._matches_source(str(rec.get("source", "")), source_filter):
                continue
            r_vec = rec.get("vector") or []
            if len(r_vec) != len(q_vec):
                continue
            score = sum(a * float(b) for a, b in zip(q_vec, r_vec))
            scored.append((score, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                chunk_id=str(rec["chunk_id"]),
                text=str(rec["text"]),
                score=float(score_val),
                source=str(rec["source"]),
                modality=str(rec["modality"]),
                chunk_index=int(rec["chunk_index"]),
                page_or_frame=rec.get("page_or_frame"),
                metadata=dict(rec.get("metadata") or {}),
            )
            for score_val, rec in scored[:top_k]
        ]

    def get_by_source(
        self,
        source_filter: str,
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        """Return chunks belonging to ``source_filter`` in natural page/chunk order."""
        if not self._records or not source_filter or limit <= 0:
            return []
        matching = [
            rec
            for rec in self._records
            if self._matches_source(str(rec.get("source", "")), source_filter)
        ]
        matching.sort(
            key=lambda r: (
                int(r.get("page_or_frame") or 0),
                int(r.get("chunk_index") or 0),
            )
        )
        return [
            RetrievedChunk(
                chunk_id=str(rec["chunk_id"]),
                text=str(rec["text"]),
                score=1.0,
                source=str(rec["source"]),
                modality=str(rec["modality"]),
                chunk_index=int(rec["chunk_index"]),
                page_or_frame=rec.get("page_or_frame"),
                metadata=dict(rec.get("metadata") or {}),
            )
            for rec in matching[:limit]
        ]

    def count(self) -> int:
        return len(self._records)

    def list_sources(self) -> list[str]:
        return sorted({str(rec.get("source", "")) for rec in self._records if rec.get("source")})


class RAGEngine:
    """Unified ingestion, chunking, embedding, and retrieval engine."""

    def __init__(
        self,
        *,
        persist_dir: str | Path | None = None,
        embedding_model: str | None = None,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        vector_backend: Literal["auto", "chroma", "faiss", "json"] | None = None,
        ocr_processor: OCRProcessor | None = None,
        embedder: EmbeddingProvider | None = None,
        vector_store: VectorStoreBackend | None = None,
    ) -> None:
        resolved_dir = Path(persist_dir or os.getenv("RAG_PERSIST_DIR") or "./rag_store")
        resolved_model = embedding_model or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        resolved_backend = (
            vector_backend
            or os.getenv("VECTOR_BACKEND", "auto").strip().lower()
        )
        if resolved_backend not in {"auto", "chroma", "faiss", "json"}:
            resolved_backend = "auto"

        self.persist_dir = resolved_dir
        self.vector_backend_name = resolved_backend
        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.ocr_processor = ocr_processor
        self.embedder: EmbeddingProvider = embedder or SentenceTransformerEmbedder(
            model_name=resolved_model
        )
        self.vector_store: VectorStoreBackend = vector_store or self._init_vector_store(
            resolved_dir,
            resolved_backend,  # type: ignore[arg-type]
        )

    def _init_vector_store(
        self,
        persist_dir: Path,
        backend: Literal["auto", "chroma", "faiss", "json"],
    ) -> VectorStoreBackend:
        if backend == "chroma":
            self.vector_backend_name = "chroma"
            return ChromaVectorStore(persist_dir=persist_dir)
        if backend == "faiss":
            self.vector_backend_name = "faiss"
            return FaissVectorStore(persist_dir=persist_dir)
        if backend == "json":
            self.vector_backend_name = "json"
            return JsonVectorStore(persist_dir=persist_dir)

        try:
            store = ChromaVectorStore(persist_dir=persist_dir)
            self.vector_backend_name = "chroma"
            return store
        except MissingRAGDependencyError:
            pass

        try:
            store = FaissVectorStore(persist_dir=persist_dir)
            self.vector_backend_name = "faiss"
            return store
        except MissingRAGDependencyError:
            pass

        logger.info("Neither chromadb nor faiss-cpu is installed; using JsonVectorStore.")
        self.vector_backend_name = "json"
        return JsonVectorStore(persist_dir=persist_dir)

    @staticmethod
    def _make_chunk_id(
        source: str,
        modality: str,
        page_or_frame: int | None,
        chunk_index: int,
        text: str,
    ) -> str:
        digest = hashlib.sha256(
            f"{source}|{modality}|{page_or_frame}|{chunk_index}|{text}".encode("utf-8")
        ).hexdigest()[:24]
        return f"chunk_{digest}"

    def ingest_text(
        self,
        text: str,
        *,
        source: str,
        modality: str = "text_document",
        page_or_frame: int | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> int:
        """Chunk, embed, and index raw text along with provenance metadata."""
        pieces = self.chunker.split(text)
        if not pieces:
            return 0

        records: list[ChunkRecord] = []
        base_meta = dict(extra_metadata or {})
        for idx, piece in enumerate(pieces):
            chunk_id = self._make_chunk_id(source, modality, page_or_frame, idx, piece)
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    text=piece,
                    source=source,
                    modality=modality,
                    chunk_index=idx,
                    page_or_frame=page_or_frame,
                    metadata=dict(base_meta),
                )
            )

        embeddings = self.embedder.embed_documents([r.text for r in records])
        self.vector_store.upsert(records, embeddings)
        return len(records)

    def ingest_ocr_records(
        self,
        records: Sequence[OCRRecord | Mapping[str, Any]],
    ) -> int:
        """Index structured OCR records produced by :mod:`ocr_pipeline`."""
        total_chunks = 0
        for item in records:
            rec = item if isinstance(item, OCRRecord) else OCRRecord.from_dict(item)
            if not rec.extracted_text.strip():
                continue

            extra: dict[str, Any] = dict(rec.metadata)
            if rec.confidence is not None:
                extra["ocr_confidence"] = rec.confidence

            total_chunks += self.ingest_text(
                rec.extracted_text,
                source=rec.source_file,
                modality=rec.modality,
                page_or_frame=rec.page_or_frame,
                extra_metadata=extra,
            )
        return total_chunks

    def ingest_paths(
        self,
        paths: Sequence[str | Path],
        *,
        recursive: bool = True,
        force_ocr: bool = False,
        strict: bool = False,
    ) -> IngestReport:
        """Ingest text files, PDFs (native text + optional OCR), and images."""
        report = IngestReport()
        discovered = self._discover_paths(paths, recursive=recursive)

        for file_path in discovered:
            ext = file_path.suffix.lower()
            try:
                if ext in TEXT_EXTENSIONS:
                    chunks = self._ingest_text_file(file_path)
                    report.documents_processed += 1
                    report.chunks_indexed += chunks
                elif ext in PDF_EXTENSIONS:
                    docs_count, ocr_count, chunks = self._ingest_pdf_file(
                        file_path, force_ocr=force_ocr
                    )
                    report.documents_processed += docs_count
                    report.ocr_records_processed += ocr_count
                    report.chunks_indexed += chunks
                elif ext in IMAGE_EXTENSIONS:
                    if self.ocr_processor is None:
                        msg = f"Skipped image '{file_path}': no OCRProcessor configured."
                        logger.warning(msg)
                        report.skipped_files.append(str(file_path))
                        report.errors.append(msg)
                        continue
                    ocr_records = self.ocr_processor.process_image(file_path)
                    report.ocr_records_processed += len(ocr_records)
                    report.chunks_indexed += self.ingest_ocr_records(ocr_records)
                else:
                    report.skipped_files.append(str(file_path))
            except (MissingRAGDependencyError, MissingOCRDependencyError):
                raise
            except (OSError, OCRError, RAGError) as exc:
                if strict:
                    raise
                err_msg = f"Failed to ingest '{file_path}': {exc}"
                logger.warning(err_msg)
                report.skipped_files.append(str(file_path))
                report.errors.append(err_msg)

        return report

    def _ingest_text_file(self, path: Path) -> int:
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="utf-8", errors="replace")

        return self.ingest_text(
            content,
            source=str(path),
            modality="text_document",
            page_or_frame=None,
            extra_metadata={"file_extension": path.suffix.lower()},
        )

    def _ingest_pdf_file(self, path: Path, *, force_ocr: bool) -> tuple[int, int, int]:
        try:
            import fitz
        except ImportError as exc:
            raise MissingRAGDependencyError(
                "PyMuPDF (fitz) is required to ingest PDF documents. Install with `pip install PyMuPDF`."
            ) from exc

        native_chunks = 0
        try:
            doc = fitz.open(path)
        except Exception as exc:
            raise RAGError(f"Unable to open PDF '{path}': {exc}") from exc

        try:
            if getattr(doc, "is_encrypted", False) and not doc.authenticate(""):
                raise RAGError(f"PDF '{path}' is encrypted and cannot be read.")

            if not force_ocr:
                for page_idx in range(len(doc)):
                    page = doc.load_page(page_idx)
                    native_text = (page.get_text("text") or "").strip()
                    if native_text:
                        native_chunks += self.ingest_text(
                            native_text,
                            source=str(path),
                            modality="pdf_text",
                            page_or_frame=page_idx + 1,
                            extra_metadata={"file_extension": ".pdf"},
                        )
        finally:
            doc.close()

        ocr_count = 0
        ocr_chunks = 0
        if self.ocr_processor is not None:
            ocr_records = self.ocr_processor.process_pdf(path, force_ocr=force_ocr)
            ocr_count = len(ocr_records)
            ocr_chunks = self.ingest_ocr_records(ocr_records)
        elif native_chunks == 0:
            logger.warning(
                "PDF '%s' yielded no native text and no OCRProcessor is configured.", path
            )

        return 1, ocr_count, native_chunks + ocr_chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        min_score: float | None = None,
        modality_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the top-k relevant text and OCR chunks for ``query``."""
        cleaned_query = query.strip()
        if not cleaned_query or top_k <= 0 or self.vector_store.count() == 0:
            return []

        query_vec = self.embedder.embed_query(cleaned_query)
        if source_filter and isinstance(self.vector_store, JsonVectorStore):
            results = self.vector_store.query(
                query_vec,
                top_k=top_k,
                modality_filter=modality_filter,
                source_filter=source_filter,
            )
            if not results or max(r.score for r in results) < 0.15:
                ordered = self.vector_store.get_by_source(source_filter, limit=top_k)
                if ordered:
                    results = ordered
        else:
            fetch_k = top_k * 4 if source_filter else top_k
            results = self.vector_store.query(
                query_vec, top_k=fetch_k, modality_filter=modality_filter
            )
            if source_filter:
                results = [
                    r
                    for r in results
                    if JsonVectorStore._matches_source(r.source, source_filter)
                ][:top_k]

        if min_score is not None:
            results = [item for item in results if item.score >= min_score]
        return results

    @staticmethod
    def _discover_paths(paths: Sequence[str | Path], *, recursive: bool) -> list[Path]:
        supported = TEXT_EXTENSIONS | PDF_EXTENSIONS | IMAGE_EXTENSIONS
        discovered: list[Path] = []
        seen: set[Path] = set()
        for raw in paths:
            p = Path(raw)
            if p.is_file():
                if p not in seen:
                    seen.add(p)
                    discovered.append(p)
            elif p.is_dir():
                iterator = p.rglob("*") if recursive else p.glob("*")
                for child in sorted(iterator):
                    if child.is_file() and child.suffix.lower() in supported and child not in seen:
                        seen.add(child)
                        discovered.append(child)
            else:
                logger.warning("Ingestion path does not exist: %s", p)
        return discovered
