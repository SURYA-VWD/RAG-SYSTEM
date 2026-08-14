import json
from typing import Dict, List, Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from mangum import Mangum
from pydantic import BaseModel

from src.config import settings
from src.pipeline import RAGPipeline

app = FastAPI(
    title="Copilot RAG Platform API",
    description="Production Ready PDF RAG Serverless API for Vercel",
    version="1.0.0",
)

import os
from pathlib import Path
from fastapi.staticfiles import StaticFiles

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


pipeline = RAGPipeline()


class ChatRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    filter_doc: Optional[str] = None
    history: Optional[List[Dict[str, str]]] = None
    model: Optional[str] = None
    use_hybrid: Optional[bool] = True
    stream: Optional[bool] = False
    api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None


@app.get("/api/health")
def health_check():
    settings.require_key()
    return {
        "status": "healthy",
        "api_key_configured": bool(settings.openai_api_key and settings.openai_api_key != "fallback-key"),
        "gemini_api_key_configured": bool(settings.gemini_api_key or (settings.openai_api_key and settings.openai_api_key.startswith("AIza"))),
        "base_url_configured": bool(settings.openai_base_url),
        "chunk_count": pipeline.chunk_count,
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
    }


@app.get("/api/documents")
def get_documents():
    return {"documents": pipeline.get_documents(), "total_chunks": pipeline.chunk_count}


@app.delete("/api/documents/{doc_name}")
def delete_document(doc_name: str):
    removed = pipeline.delete_document(doc_name)
    return {"message": f"Deleted document {doc_name}", "removed_chunks": removed}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        count = pipeline.ingest_bytes(file_bytes, doc_name=file.filename)
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_indexed": count,
            "total_chunks": pipeline.chunk_count,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if req.gemini_api_key:
        settings.gemini_api_key = req.gemini_api_key
        settings.openai_api_key = req.gemini_api_key
        if not settings.openai_base_url:
            settings.openai_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    elif req.api_key:
        settings.openai_api_key = req.api_key

    settings.require_key()

    if not settings.openai_api_key or settings.openai_api_key == "fallback-key":
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY or OPENAI_API_KEY is missing. Please add your key in Settings or environment variables.",
        )

    if req.stream:

        def event_generator():
            try:
                stream_gen, sources = pipeline.ask_stream(
                    question=req.question,
                    k=req.top_k,
                    filter_doc=req.filter_doc,
                    history=req.history,
                    model=req.model,
                    use_hybrid=req.use_hybrid,
                )

                # First emit sources event
                sources_payload = [
                    {
                        "page_number": c.page_number,
                        "doc_name": getattr(c, "doc_name", "document.pdf"),
                        "text": c.text,
                        "score": round(score, 4),
                    }
                    for c, score in sources
                ]
                yield f"event: sources\ndata: {json.dumps(sources_payload)}\n\n"

                # Then stream token chunks
                for token in stream_gen:
                    yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

                yield "event: end\ndata: [DONE]\n\n"
            except Exception as e:
                yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    try:
        ans = pipeline.ask(
            question=req.question,
            k=req.top_k,
            filter_doc=req.filter_doc,
            history=req.history,
            model=req.model,
            use_hybrid=req.use_hybrid,
        )
        sources_payload = [
            {
                "page_number": c.page_number,
                "doc_name": getattr(c, "doc_name", "document.pdf"),
                "text": c.text,
                "score": round(score, 4),
            }
            for c, score in ans.sources
        ]
        return {"answer": ans.text, "sources": sources_payload}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query error: {str(e)}")


public_dir = Path(__file__).parent.parent / "public"
if public_dir.exists():
    app.mount("/", StaticFiles(directory=str(public_dir), html=True), name="static")

handler = Mangum(app)

