from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agent_pipeline import run_agent_pipeline
from models import (
    AnalysisResponse,
    AnalyzeRequest,
    DocumentInput,
    TopicMetadata,
    TopicSummary,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

app = FastAPI(
    title="VeritySync PS-04 API",
    description="Multi-Source Document Synthesis & Contradiction Detection Agent",
    version="1.0.0",
)

# Configure CORS for local Vite dev server and deployed origins
raw_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.(run\.app|vercel\.app|netlify\.app|web\.app|firebaseapp\.com)",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory cache for instant repeated demo runs
_ANALYSIS_CACHE: dict[str, AnalysisResponse] = {}


def _resolve_dataset_path() -> Path:
    candidates = []
    env_path = os.getenv("DATASET_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        candidates.append(p if p.is_absolute() else (BASE_DIR / p).resolve())
    candidates.extend(
        [
            BASE_DIR.parent / "data" / "ps04_advisor_transcripts.json",
            BASE_DIR / "data" / "ps04_advisor_transcripts.json",
            Path.cwd() / "data" / "ps04_advisor_transcripts.json",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Dataset ps04_advisor_transcripts.json not found. Checked: {[str(c) for c in candidates]}"
    )


def _load_dataset() -> tuple[str, list[dict[str, Any]]]:
    dataset_path = _resolve_dataset_path()
    with dataset_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        return "Advisor Transcripts", raw
    if isinstance(raw, dict):
        title = str(raw.get("title") or "Advisor Transcripts")
        topics = raw.get("topics")
        if isinstance(topics, list):
            return title, topics
    raise ValueError("Unsupported schema in ps04_advisor_transcripts.json")


def _parse_topic_documents(topic_raw: dict[str, Any]) -> tuple[TopicMetadata, list[DocumentInput]]:
    topic_id = str(topic_raw.get("topic_id") or topic_raw.get("id") or "custom-topic")
    title = str(topic_raw.get("title") or topic_id)
    category = str(topic_raw.get("category") or "Strategic Advisory")
    date = topic_raw.get("date")
    description = str(topic_raw.get("description") or "")

    raw_transcripts = topic_raw.get("transcripts") or topic_raw.get("documents") or []
    documents: list[DocumentInput] = []
    for idx, item in enumerate(raw_transcripts, start=1):
        text = str(
            item.get("transcript") or item.get("text") or item.get("content") or ""
        ).strip()
        if not text:
            continue
        documents.append(
            DocumentInput(
                source_id=str(item.get("source_id") or item.get("id") or f"{topic_id}-src-{idx}"),
                advisor_name=str(
                    item.get("advisor_name") or item.get("advisor") or item.get("source") or f"Advisor {idx}"
                ),
                role=str(item.get("role") or "External Advisor"),
                organization=str(item.get("organization") or "Independent"),
                date=item.get("date"),
                transcript=text,
            )
        )

    meta = TopicMetadata(
        topic_id=topic_id,
        title=title,
        category=category,
        date=date,
        description=description,
    )
    return meta, documents


def _resolve_analyze_payload(req: AnalyzeRequest) -> tuple[str, TopicMetadata, list[DocumentInput]]:
    if req.documents and len(req.documents) > 0:
        serialized = json.dumps(
            [d.model_dump() for d in req.documents], sort_keys=True
        ).encode("utf-8")
        digest = hashlib.sha256(serialized).hexdigest()[:16]
        cache_key = f"custom:{digest}"
        meta = TopicMetadata(
            topic_id=cache_key,
            title=(req.topic_title or "Custom Multi-Source Synthesis").strip(),
            category="Custom Input",
            date=None,
            description=f"Ad-hoc synthesis across {len(req.documents)} custom advisor transcripts.",
        )
        return cache_key, meta, req.documents

    if req.topic_id:
        _, topics = _load_dataset()
        match = next(
            (
                t
                for t in topics
                if str(t.get("topic_id") or t.get("id")) == req.topic_id
            ),
            None,
        )
        if not match:
            raise HTTPException(status_code=404, detail=f"Topic '{req.topic_id}' not found.")
        meta, docs = _parse_topic_documents(match)
        if not docs:
            raise HTTPException(status_code=400, detail=f"Topic '{req.topic_id}' has no transcripts.")
        return f"topic:{meta.topic_id}", meta, docs

    raise HTTPException(
        status_code=400,
        detail="Provide either 'topic_id' or a non-empty 'documents' list.",
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "gemini_configured": bool(
            os.getenv("GEMINI_API_KEY", "").strip()
            and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
        ),
        "cached_analyses": len(_ANALYSIS_CACHE),
    }


@app.get("/api/topics")
def get_topics() -> dict[str, Any]:
    try:
        dataset_title, raw_topics = _load_dataset()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    summaries: list[TopicSummary] = []
    for raw_t in raw_topics:
        meta, docs = _parse_topic_documents(raw_t)
        word_count = sum(len(d.transcript.split()) for d in docs)
        summaries.append(
            TopicSummary(
                topic_id=meta.topic_id,
                title=meta.title,
                category=meta.category,
                date=meta.date,
                description=meta.description,
                advisor_count=len(docs),
                word_count=word_count,
                advisors=[
                    {
                        "source_id": d.source_id,
                        "advisor_name": d.advisor_name,
                        "role": d.role,
                        "organization": d.organization,
                    }
                    for d in docs
                ],
            )
        )

    return {
        "dataset_title": dataset_title,
        "topics": [s.model_dump() for s in summaries],
    }


@app.get("/api/topics/{topic_id}")
def get_topic_detail(topic_id: str) -> dict[str, Any]:
    try:
        _, raw_topics = _load_dataset()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    match = next(
        (t for t in raw_topics if str(t.get("topic_id") or t.get("id")) == topic_id),
        None,
    )
    if not match:
        raise HTTPException(status_code=404, detail=f"Topic '{topic_id}' not found.")

    meta, docs = _parse_topic_documents(match)
    return {
        "topic": meta.model_dump(),
        "documents": [d.model_dump() for d in docs],
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_documents(req: AnalyzeRequest) -> AnalysisResponse:
    cache_key, meta, docs = _resolve_analyze_payload(req)

    if not req.force_refresh and cache_key in _ANALYSIS_CACHE:
        cached_resp = _ANALYSIS_CACHE[cache_key]
        return cached_resp.model_copy(
            update={
                "pipeline_metadata": cached_resp.pipeline_metadata.model_copy(
                    update={"cached": True}
                )
            }
        )

    try:
        result = await run_agent_pipeline(meta, docs)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent pipeline failed: {exc}") from exc

    _ANALYSIS_CACHE[cache_key] = result
    return result


@app.post("/api/analyze/stream")
async def analyze_documents_stream(req: AnalyzeRequest) -> StreamingResponse:
    cache_key, meta, docs = _resolve_analyze_payload(req)

    async def event_generator():
        def sse(event: str, payload: dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(payload)}\n\n"

        if not req.force_refresh and cache_key in _ANALYSIS_CACHE:
            cached_resp = _ANALYSIS_CACHE[cache_key].model_copy(
                update={
                    "pipeline_metadata": _ANALYSIS_CACHE[cache_key].pipeline_metadata.model_copy(
                        update={"cached": True}
                    )
                }
            )
            for step_id, msg in [
                ("extract", "Loaded extracted claims from cache"),
                ("align", "Loaded aligned sub-topics from cache"),
                ("verify", "Loaded verified citations from cache"),
                ("synthesize", "Loaded executive brief from cache"),
            ]:
                yield sse("step", {"step": step_id, "status": "done", "detail": msg})
                await asyncio.sleep(0.05)
            yield sse("result", cached_resp.model_dump())
            return

        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

        async def on_step(step: str, status: str, detail: str) -> None:
            await queue.put(("step", {"step": step, "status": status, "detail": detail}))

        async def runner() -> None:
            try:
                result = await run_agent_pipeline(meta, docs, on_step=on_step)
                _ANALYSIS_CACHE[cache_key] = result
                await queue.put(("result", result.model_dump()))
            except Exception as exc:
                await queue.put(("error", {"detail": str(exc)}))

        task = asyncio.create_task(runner())
        while True:
            event_name, payload = await queue.get()
            yield sse(event_name, payload)
            if event_name in ("result", "error"):
                break
        await task

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
