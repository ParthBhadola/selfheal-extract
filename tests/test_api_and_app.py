"""FastAPI endpoint (fake LLM injected via dependency_overrides) and a Streamlit smoke test."""

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_client
from src.llm_client import LLMResponse

FIXTURES = Path(__file__).parent / "fixtures"


class ScriptedClient:
    model_name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, messages):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, 100, 50, 0.2, self.model_name)


@pytest.fixture
def api():
    def use(*replies):
        app.dependency_overrides[get_client] = lambda: ScriptedClient(*replies)
        return TestClient(app)
    yield use
    app.dependency_overrides.clear()


def test_health_and_schema(api):
    client = api()
    assert client.get("/health").json()["status"] == "ok"
    assert "education" in client.get("/schema").json()["properties"]


def test_extract_text_repairs(api, resume_dict, source_text):
    bad = copy.deepcopy(resume_dict)
    bad["education"][0]["start_date"] = "Aug 2021"
    r = api(json.dumps(bad), json.dumps(resume_dict)).post("/extract/text", json={"text": source_text})
    body = r.json()
    assert r.status_code == 200 and body["success"] and body["n_attempts"] == 2
    assert body["attempts"][1]["fixed"] == ["format_error @ education[0].start_date"]
    assert body["resume"]["name"] == "Riya Sharma"


def test_extract_pdf_upload(api):
    from src.extractor import load_resume_text
    text = load_resume_text(FIXTURES / "sample_resume.pdf")
    gt = {"name": "Riya Sharma", "email": "riya.sharma@gmail.com", "phone": "+91 98765 43210",
          "education": [], "experience": [], "skills": ["Python"], "projects": []}
    assert "Riya" in text
    with (FIXTURES / "sample_resume.pdf").open("rb") as f:
        r = api(json.dumps(gt)).post("/extract", files={"file": ("cv.pdf", f, "application/pdf")},
                                     data={"max_retries": "1"})
    assert r.status_code == 200 and r.json()["success"]


def test_raw_output_can_be_hidden(api, resume_dict, source_text):
    r = api(json.dumps(resume_dict)).post("/extract/text", json={"text": source_text, "include_raw": False})
    assert "raw_output" not in r.json()["attempts"][0]


def test_unsupported_file_is_415(api):
    r = api().post("/extract", files={"file": ("cv.docx", b"hello", "application/octet-stream")})
    assert r.status_code == 415


def test_bad_parameters_are_422(api, source_text):
    client = api()
    assert client.post("/extract/text", json={"text": "too short"}).status_code == 422
    assert client.post("/extract/text", json={"text": source_text, "max_retries": 9}).status_code == 422
    assert client.post("/extract/text", json={"text": source_text, "feedback": "loud"}).status_code == 422


def test_provider_failure_is_502(api, source_text):
    r = api(TimeoutError("429 quota")).post("/extract/text", json={"text": source_text})
    assert r.status_code == 502 and "429" in r.json()["detail"]["error"]


def test_missing_key_is_503(monkeypatch, source_text):
    import api.main as main
    main._default_client.cache_clear()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.llm_client.load_dotenv", lambda *a, **k: None, raising=False)
    r = TestClient(app).post("/extract/text", json={"text": source_text})
    main._default_client.cache_clear()
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]


def test_streamlit_app_renders_without_key():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert at.title[0].value == "SelfHeal-Extract"
    assert len(at.tabs) == 3


def test_streamlit_sample_extraction_flow(monkeypatch):
    """Pick the first sample, click Extract with a fake model that needs one repair."""
    from streamlit.testing.v1 import AppTest
    import src.llm_client as llm

    gt = json.loads((Path(__file__).parent.parent / "data" / "ground_truth" / "syn_001.json").read_text())
    bad = copy.deepcopy(gt)
    bad["skills"] = ", ".join(gt["skills"])                      # type_error on attempt 1
    monkeypatch.setattr(llm.LLMClient, "from_env",
                        classmethod(lambda cls, *a, **k: ScriptedClient(json.dumps(bad), json.dumps(gt))))

    at = AppTest.from_file(str(Path(__file__).parent.parent / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.radio[0].set_value("Use a sample from the dataset").run()   # first radio on the page is the input choice
    at.button[0].click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Result"] == "Valid" and metrics["Attempts"] == "2"
    assert any("type_error @ skills" in md.value for md in at.markdown)


def test_sidebar_starts_on_configured_provider(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert at.sidebar.selectbox[0].value == "groq"
    assert at.sidebar.text_input[0].value == "openai/gpt-oss-120b"
