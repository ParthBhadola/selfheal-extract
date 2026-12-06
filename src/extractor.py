"""
Two jobs:
1. load_resume_text: PDF or .txt -> plain text
2. extract_single_pass: text -> one LLM call -> validated result

Single pass is the baseline (retry bound 0 in Experiment 1).
The repair loop in Phase 3 builds on top of it.

Run from the repo root:
    python -m src.extractor data/raw/some_resume.pdf
    python -m src.extractor resume.txt --provider groq
"""

import argparse
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pdfplumber

from src.llm_client import LLMClient, LLMResponse
from src.prompts import build_extraction_messages
from src.validator import ValidationResult, format_issues_for_llm, validate_output

TEXT_SUFFIXES = {".txt", ".md"}


# ---------- 1. text loading ----------

def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)    # trailing spaces
    text = re.sub(r"\n{3,}", "\n\n", text)    # runs of blank lines
    return text.strip()


def _pdf_to_text(file) -> str:
    with pdfplumber.open(file) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n\n".join(pages)


def load_resume_text(source: Union[str, Path, bytes], filename: Optional[str] = None) -> str:
    """
    source can be a path (CLI, experiments) or raw bytes (Streamlit / FastAPI uploads).
    With bytes we need the filename to know whether it's a PDF.
    """
    if isinstance(source, bytes):
        if not filename:
            raise ValueError("filename is required when passing bytes")
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            text = _pdf_to_text(io.BytesIO(source))
        elif suffix in TEXT_SUFFIXES:
            text = source.decode("utf-8", errors="replace")
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    else:
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            text = _pdf_to_text(path)
        elif suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    text = _clean(text)
    if not text:
        raise ValueError("No text found. If this is a scanned PDF, it needs OCR, which isn't supported.")
    return text


# ---------- 2. single-pass extraction ----------

@dataclass
class SinglePassResult:
    validation: ValidationResult
    response: LLMResponse

    @property
    def raw_output(self) -> str:
        return self.response.text


def extract_single_pass(resume_text: str, client: LLMClient, check_grounding: bool = True) -> SinglePassResult:
    messages = build_extraction_messages(resume_text)
    response = client.invoke(messages)
    validation = validate_output(response.text, source_text=resume_text, check_grounding=check_grounding)
    return SinglePassResult(validation=validation, response=response)


# ---------- CLI for quick manual checks ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Single-pass resume extraction")
    parser.add_argument("path", help="PDF or .txt resume")
    parser.add_argument("--provider", default=None, help="gemini | groq | mistral | openai")
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-grounding", action="store_true", help="skip the hallucination check")
    args = parser.parse_args()

    text = load_resume_text(args.path)
    client = LLMClient.from_env(args.provider, args.model)
    result = extract_single_pass(text, client, check_grounding=not args.no_grounding)

    r = result.response
    print(f"model={r.model} latency={r.latency_s}s tokens_in={r.input_tokens} tokens_out={r.output_tokens}")
    if result.validation.is_valid:
        print("VALID\n" + json.dumps(result.validation.resume.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(f"INVALID {result.validation.counts()}")
        print(format_issues_for_llm(result.validation.issues))
        print("\nRaw output:\n" + result.raw_output)


if __name__ == "__main__":
    main()
