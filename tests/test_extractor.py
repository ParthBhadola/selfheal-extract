"""Text loading, prompt/schema sync and single-pass extraction with a fake LLM."""

import json
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import BaseModel

from src.extractor import extract_single_pass, load_resume_text
from src.llm_client import LLMClient
from src.prompts import JSON_SKELETON, SYSTEM_PROMPT, build_extraction_messages
from src.schema import Education, Experience, Project, Resume
from src.validator import FailureType

FIXTURES = Path(__file__).parent / "fixtures"


def fake_client(*replies: str) -> LLMClient:
    return LLMClient(FakeListChatModel(responses=list(replies)), model_name="fake")


# ---- text loading ----

def test_load_pdf_from_path():
    text = load_resume_text(FIXTURES / "sample_resume.pdf")
    assert "Riya Sharma" in text and "Infosys Limited" in text


def test_load_pdf_from_bytes():
    data = (FIXTURES / "sample_resume.pdf").read_bytes()
    assert "UPES Dehradun" in load_resume_text(data, filename="cv.pdf")


def test_load_txt_cleans_blank_lines(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("Riya   \n\n\n\n\nPython", encoding="utf-8")
    assert load_resume_text(path) == "Riya\n\nPython"


def test_bytes_without_filename_raises():
    with pytest.raises(ValueError, match="filename"):
        load_resume_text(b"hello")


def test_unsupported_type_raises(tmp_path):
    path = tmp_path / "cv.docx"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_resume_text(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(ValueError, match="No text"):
        load_resume_text(path)


# ---- prompt stays in sync with schema ----

def _assert_same_keys(skeleton: dict, model: type[BaseModel]):
    assert set(skeleton) == set(model.model_fields), model.__name__


def test_skeleton_matches_schema():
    _assert_same_keys(JSON_SKELETON, Resume)
    _assert_same_keys(JSON_SKELETON["education"][0], Education)
    _assert_same_keys(JSON_SKELETON["experience"][0], Experience)
    _assert_same_keys(JSON_SKELETON["projects"][0], Project)


def test_resume_text_goes_into_user_message():
    system, user = build_extraction_messages("Riya Sharma, Python")
    assert system.content == SYSTEM_PROMPT
    assert "<resume>\nRiya Sharma, Python\n</resume>" in user.content


# ---- single pass ----

def test_single_pass_valid(resume_dict, source_text):
    result = extract_single_pass(source_text, fake_client(json.dumps(resume_dict)))
    assert result.validation.is_valid
    assert result.validation.resume.email == "riya.sharma@gmail.com"


def test_single_pass_reports_issues(resume_dict, source_text):
    resume_dict["education"][0]["start_date"] = "Aug 2021"
    resume_dict["experience"][0]["company"] = "Google"
    result = extract_single_pass(source_text, fake_client(json.dumps(resume_dict)))
    assert not result.validation.is_valid
    assert result.validation.counts() == {"format_error": 1, "hallucination": 1}
    assert "Aug 2021" in result.raw_output  # raw output kept for logging


def test_single_pass_handles_garbage(source_text):
    result = extract_single_pass(source_text, fake_client("Sorry, I can't read this resume."))
    assert [i.type for i in result.validation.issues] == [FailureType.JSON_PARSE]
