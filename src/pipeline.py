from dataclasses import dataclass
from typing import Generator, Dict, List, Optional, Tuple

from src.chunker import Chunk, chunk_pages
from src.config import settings
from src.embedder import Embedder
from src.generator import generate_answer, generate_answer_stream
from src.loader import load_pdf, load_pdf_from_bytes
from src.retriever import Retriever
from src.store import VectorStore


@dataclass
class Answer:
    text: str
    sources: List[Tuple[Chunk, float]]


class RAGPipeline:
    def __init__(self, embedder: Optional[Embedder] = None, store: Optional[VectorStore] = None):
        self.embedder = embedder or Embedder()
        self.store = store or VectorStore()
        self.retriever = Retriever(self.store, self.embedder)

    @property
    def chunk_count(self) -> int:
        return len(self.store.chunks)

    def ingest_pdf(self, path: str) -> int:
        pages = load_pdf(path)
        chunks = chunk_pages(pages)
        if chunks:
            vectors = self.embedder.encode([c.text for c in chunks])
            self.store.add(chunks, vectors)
        return len(chunks)

    def ingest_bytes(self, file_bytes: bytes, doc_name: str) -> int:
        pages = load_pdf_from_bytes(file_bytes, doc_name=doc_name)
        chunks = chunk_pages(pages)
        if chunks:
            vectors = self.embedder.encode([c.text for c in chunks])
            self.store.add(chunks, vectors)
        return len(chunks)

    def ingest_pages(self, pages) -> int:
        chunks = chunk_pages(pages)
        if chunks:
            vectors = self.embedder.encode([c.text for c in chunks])
            self.store.add(chunks, vectors)
        return len(chunks)

    def delete_document(self, doc_name: str) -> int:
        return self.store.delete_document(doc_name)

    def get_documents(self) -> List[Dict]:
        return self.store.get_documents()

    def ask(
        self,
        question: str,
        k: Optional[int] = None,
        filter_doc: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        model: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> Answer:
        results = self.retriever.retrieve(
            question, k=k or settings.top_k, filter_doc=filter_doc, use_hybrid=use_hybrid
        )
        context = self.retriever.format_context(results)
        text = generate_answer(question, context, history=history, model=model)
        return Answer(text=text, sources=results)

    def ask_stream(
        self,
        question: str,
        k: Optional[int] = None,
        filter_doc: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        model: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> Tuple[Generator[str, None, None], List[Tuple[Chunk, float]]]:
        results = self.retriever.retrieve(
            question, k=k or settings.top_k, filter_doc=filter_doc, use_hybrid=use_hybrid
        )
        context = self.retriever.format_context(results)
        stream_gen = generate_answer_stream(question, context, history=history, model=model)
        return stream_gen, results

