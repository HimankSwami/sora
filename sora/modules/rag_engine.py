"""CPU-only retrieval over ChromaDB with precomputed FastEmbed vectors."""
import asyncio
import csv
import hashlib
import io
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from sora.kernel.types import BaseModule, Stage, TurnPacket

log = logging.getLogger(__name__)
EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".py", ".json", ".csv"}
CHUNK_CHARS, OVERLAP = 900, 120


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            return "\n\n".join(page.get_text() for page in doc)
    if suffix == ".docx":
        import docx
        doc = docx.Document(str(path))
        rows = [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
        return "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()] + rows)
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".csv":
        return "\n".join(" | ".join(row) for row in csv.reader(io.StringIO(text)))
    return text


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> List[str]:
    """Pack paragraphs up to `size`; slice longer ones with overlap."""
    pieces: List[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        while len(para) > size:
            pieces.append(para[:size])
            para = para[size - overlap:]
        if para:
            pieces.append(para)
    chunks: List[str] = []
    for piece in pieces:
        if chunks and len(chunks[-1]) + len(piece) + 2 <= size:
            chunks[-1] += "\n\n" + piece
        else:
            chunks.append(piece)
    return chunks


class RagEngine(BaseModule):
    name = "rag_engine"
    stage = Stage.CONTEXT
    est_ram_mb = 120

    def __init__(self, settings: Dict[str, Any], chroma_path: Path, knowledge_path: Path, cache_dir: Path):
        self.settings = settings
        self.chroma_path = Path(chroma_path)
        self.knowledge_path = Path(knowledge_path)
        self.cache_dir = Path(cache_dir)
        self._embedder: Any = None
        self._client: Any = None
        self.memory: Any = None
        self.knowledge: Any = None
        self._index_lock = threading.Lock()

    def _make_embedder(self) -> Any:
        from fastembed import TextEmbedding
        # Explicit CPU provider and cache_dir: no CUDA context, no temp-dir downloads.
        return TextEmbedding(self.settings["embed_model"], cache_dir=str(self.cache_dir),
                             providers=["CPUExecutionProvider"])

    def _open(self) -> None:
        import chromadb
        from chromadb.config import Settings
        self._embedder = self._make_embedder()
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(str(self.chroma_path), Settings(anonymized_telemetry=False))
        # embedding_function=None stops Chroma from fetching its own model.
        self.memory, self.knowledge = (
            self._client.get_or_create_collection(n, metadata={"hnsw:space": "cosine"}, embedding_function=None)
            for n in ("memory", "knowledge"))

    async def load(self) -> None:
        await asyncio.to_thread(self._open)

    async def unload(self) -> None:
        if self._client:
            self._client.close()
        self._embedder = self._client = self.memory = self.knowledge = None

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [v.tolist() for v in self._embedder.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return next(iter(self._embedder.query_embed(text))).tolist()

    # --- retrieval ---
    def _retrieve(self, text: str) -> List[str]:
        limits = {"memory": self.settings["memory_distance_threshold"], "knowledge": self.settings["distance_threshold"]}
        collections = [(label, c) for label, c in (("memory", self.memory), ("knowledge", self.knowledge)) if c.count()]
        if not collections:
            return []
        vector = self.embed_query(text)  # once per turn, shared by both collections
        found = []
        for label, collection in collections:
            r = collection.query(query_embeddings=[vector], n_results=self.settings["top_k"],
                                 include=["documents", "metadatas", "distances"])
            for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0]):
                if dist < limits[label]:
                    source = "Said by the user in an earlier chat (background, not a request)" if label == "memory" else f"Knowledge ({meta['source']})"
                    found.append((dist, f"{source}: {doc}"))
        found.sort(key=lambda pair: pair[0])
        return [doc for _, doc in found[: self.settings["top_k"]]]

    async def execute(self, packet: TurnPacket) -> TurnPacket:
        if packet.user_text.strip():
            packet.ephemeral_context += await asyncio.to_thread(self._retrieve, packet.user_text)
        return packet

    def remember(self, text: str, session_id: str) -> None:
        self.memory.upsert(ids=[hashlib.sha256(text.lower().encode()).hexdigest()[:32]], documents=[text],
                           embeddings=self.embed_texts([text]),
                           metadatas=[{"session_id": session_id, "created_at": time.time()}])

    def forget_all(self) -> int:
        """Empty the episodic memory. Knowledge files are not touched."""
        ids = self.memory.get(include=[])["ids"]
        if ids:
            self.memory.delete(ids=ids)
        return len(ids)

    # --- indexing (blocking; call through asyncio.to_thread) ---
    def index_file(self, path: Path) -> int:
        """Index one file. Returns chunks written; 0 when unchanged."""
        with self._index_lock:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            source = path.relative_to(self.knowledge_path).as_posix()
            existing = self.knowledge.get(where={"source": source}, include=["metadatas"])
            if existing["ids"] and existing["metadatas"][0]["file_hash"] == digest:
                return 0
            chunks = chunk_text(read_document(path))
            vectors = self.embed_texts(chunks) if chunks else []
            if existing["ids"]:
                self.knowledge.delete(ids=existing["ids"])
            for i in range(0, len(chunks), 500):
                batch = chunks[i:i + 500]
                self.knowledge.add(
                    ids=[f"{source}:{digest[:12]}:{i + n}" for n in range(len(batch))], documents=batch,
                    embeddings=vectors[i:i + 500],
                    metadatas=[{"source": source, "file_hash": digest, "chunk": i + n} for n in range(len(batch))])
            return len(chunks)

    def sync(self) -> Dict[str, Any]:
        files = {p.relative_to(self.knowledge_path).as_posix(): p for p in sorted(self.knowledge_path.rglob("*"))
                 if p.is_file() and p.suffix.lower() in EXTENSIONS}
        stale = self._sources() - files.keys()
        for source in stale:
            self.knowledge.delete(where={"source": source})
        indexed, failed = 0, []
        for source, path in files.items():
            try:
                indexed += bool(self.index_file(path))
            except Exception as exc:
                log.warning("indexing %s failed: %s", source, exc)
                failed.append({"source": source, "error": str(exc)})
        return {"indexed": indexed, "unchanged": len(files) - indexed - len(failed),
                "removed": len(stale), "failed": failed}

    def _sources(self) -> set:
        return {m["source"] for m in self.knowledge.get(include=["metadatas"])["metadatas"]}

    def stats(self) -> Dict[str, int]:
        return {"knowledge_chunks": self.knowledge.count(), "knowledge_documents": len(self._sources()),
                "memory_entries": self.memory.count()}
