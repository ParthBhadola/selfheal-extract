"""
FastAPI endpoint for SelfHeal-Extract.

Run locally (from the repo root):
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs for the interactive Swagger page.

Endpoints:
    GET  /health         liveness check plus which model is configured
    GET  /schema         the JSON Schema every output is validated against
    POST /extract        multipart upload (PDF or .txt) -> extraction + full attempt log
    POST /extract/text   JSON body with plain text -> same

Status codes:
    200 run finished (check "success": the repair loop may still have given up)
    413 / 415 / 422 bad input
    502 the LLM provider failed (quota, network) mid-run
    503 no API key configured on the server
"""

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_client import LLMClient  # noqa: E402
from src.schema import Resume  # noqa: E402
from src.service import (  # noqa: E402
    MAX_RETRIES_ALLOWED,
    MAX_UPLOAD_BYTES,
    InputError,
    extract_text,
    public_payload,
    run_extraction,
)

app = FastAPI(
    title="SelfHeal-Extract API",
    version="1.0.0",
    description="Schema-validated, self-correcting resume extraction with a full audit log of every attempt.",
)


@lru_cache(maxsize=1)
def _default_client() -> LLMClient:
    return LLMClient.from_env()


def get_client():
    """Dependency, so tests can swap in a fake model with app.dependency_overrides."""
    try:
        return _default_client()
    except RuntimeError as exc:  # missing API key
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class TextRequest(BaseModel):
    text: str = Field(..., min_length=20, description="Plain resume text")
    max_retries: int = Field(3, ge=0, le=MAX_RETRIES_ALLOWED)
    feedback: Literal["specific", "blind"] = "specific"
    check_grounding: bool = True
    include_raw: bool = True


def _respond(result, include_raw: bool) -> dict:
    if result.error:
        raise HTTPException(status_code=502, detail={"message": "LLM provider error", "error": result.error,
                                                     "partial_run": public_payload(result, include_raw)})
    return public_payload(result, include_raw)


@app.get("/health")
def health() -> dict:
    provider = os.getenv("LLM_PROVIDER", "gemini")
    return {"status": "ok", "provider": provider, "model": os.getenv("LLM_MODEL") or "provider default"}


@app.get("/schema")
def schema() -> dict:
    return Resume.model_json_schema()


@app.post("/extract")
async def extract_file(
    file: UploadFile = File(..., description="Resume as PDF or .txt"),
    max_retries: int = Form(3, ge=0, le=MAX_RETRIES_ALLOWED),
    feedback: Literal["specific", "blind"] = Form("specific"),
    check_grounding: bool = Form(True),
    include_raw: bool = Form(True),
    client=Depends(get_client),
) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 5 MB)")
    try:
        text = extract_text(data, file.filename or "upload")
        result = run_extraction(text, client, max_retries, feedback, check_grounding)
    except InputError as exc:
        code = 415 if "Unsupported" in str(exc) else 422
        raise HTTPException(status_code=code, detail=str(exc)) from exc
    return _respond(result, include_raw)


@app.post("/extract/text")
def extract_plain_text(body: TextRequest, client=Depends(get_client)) -> dict:
    try:
        result = run_extraction(body.text, client, body.max_retries, body.feedback, body.check_grounding)
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _respond(result, body.include_raw)
