"""
One entry point used by BOTH the Streamlit app and the FastAPI endpoint, so the
two front ends can never drift apart: file in -> text -> repair loop -> RunResult.
"""

from typing import Optional

from src.extractor import load_resume_text
from src.repair_loop import FeedbackMode, RunResult, run_with_repair

MAX_UPLOAD_BYTES = 5 * 1024 * 1024   # 5 MB is plenty for a resume
MAX_RETRIES_ALLOWED = 5              # a public app shouldn't let one request burn 20 calls
MIN_TEXT_CHARS = 20


class InputError(ValueError):
    """Bad input from the user (wrong type, too big, empty). Maps to HTTP 4xx."""


def extract_text(data: bytes, filename: str) -> str:
    if len(data) > MAX_UPLOAD_BYTES:
        raise InputError(f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        text = load_resume_text(data, filename=filename)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    return text


def run_extraction(
    text: str,
    client,
    max_retries: int = 3,
    feedback: str = "specific",
    check_grounding: bool = True,
) -> RunResult:
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise InputError("Resume text is too short to extract anything")
    if not 0 <= max_retries <= MAX_RETRIES_ALLOWED:
        raise InputError(f"max_retries must be between 0 and {MAX_RETRIES_ALLOWED}")
    try:
        mode = FeedbackMode(feedback)
    except ValueError as exc:
        raise InputError("feedback must be 'specific' or 'blind'") from exc
    return run_with_repair(text, client, max_retries, mode, check_grounding)


def extract_document(data: bytes, filename: str, client, **kwargs) -> tuple[str, RunResult]:
    text = extract_text(data, filename)
    return text, run_extraction(text, client, **kwargs)


def public_payload(result: RunResult, include_raw: Optional[bool] = True) -> dict:
    """What we return to API callers. Raw outputs stay in by default: auditability is the point."""
    payload = result.to_dict()
    if not include_raw:
        for attempt in payload["attempts"]:
            attempt.pop("raw_output", None)
    return payload
