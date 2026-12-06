"""
Repair loop tests with a scripted fake LLM.

ScriptedClient returns its replies in order and records every message list
it was sent, so we can check exactly what feedback the model would have seen.
"""

import copy
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.llm_client import LLMResponse
from src.repair_loop import FeedbackMode, diff_issues, run_with_repair, save_run
from src.validator import FailureType, Issue


class ScriptedClient:
    model_name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []  # one entry per invoke: the messages sent

    def invoke(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, input_tokens=100, output_tokens=50, latency_s=0.5, model=self.model_name)


def broken(resume_dict, **changes):
    data = copy.deepcopy(resume_dict)
    for path, value in changes.items():
        if path == "start_date":
            data["education"][0]["start_date"] = value
        elif path == "company":
            data["experience"][0]["company"] = value
    return json.dumps(data)


# ---- basic flow ----

def test_valid_first_try_makes_one_call(resume_dict, source_text):
    client = ScriptedClient(json.dumps(resume_dict))
    result = run_with_repair(source_text, client, max_retries=3)
    assert result.success and result.n_attempts == 1 and result.first_attempt_valid
    assert len(client.calls) == 1


def test_repair_succeeds_on_second_attempt(resume_dict, source_text):
    client = ScriptedClient(broken(resume_dict, start_date="Aug 2021"), json.dumps(resume_dict))
    result = run_with_repair(source_text, client, max_retries=3)
    assert result.success and result.n_attempts == 2
    assert not result.first_attempt_valid
    assert result.resume.education[0].start_date == "2021-08"


def test_gives_up_after_max_retries(resume_dict, source_text):
    bad = broken(resume_dict, start_date="Aug 2021")
    client = ScriptedClient(bad, bad, bad, bad, bad)
    result = run_with_repair(source_text, client, max_retries=2)
    assert not result.success and result.resume is None
    assert result.n_attempts == 3          # 1 first try + 2 repairs
    assert len(client.replies) == 2        # the rest were never requested


def test_zero_retries_is_single_pass(resume_dict, source_text):
    client = ScriptedClient(broken(resume_dict, start_date="Aug 2021"), json.dumps(resume_dict))
    result = run_with_repair(source_text, client, max_retries=0)
    assert result.n_attempts == 1 and not result.success


def test_negative_retries_rejected(source_text):
    with pytest.raises(ValueError):
        run_with_repair(source_text, ScriptedClient(), max_retries=-1)


# ---- what the model is told ----

def test_specific_feedback_contains_the_errors(resume_dict, source_text):
    bad = broken(resume_dict, start_date="Aug 2021")
    client = ScriptedClient(bad, json.dumps(resume_dict))
    run_with_repair(source_text, client, max_retries=3, feedback_mode=FeedbackMode.SPECIFIC)

    second_call = client.calls[1]
    assert isinstance(second_call[-2], AIMessage) and second_call[-2].content == bad
    assert isinstance(second_call[-1], HumanMessage)
    assert "education[0].start_date" in second_call[-1].content
    assert "Aug 2021" in second_call[-1].content


def test_blind_feedback_hides_the_errors(resume_dict, source_text):
    client = ScriptedClient(broken(resume_dict, start_date="Aug 2021"), json.dumps(resume_dict))
    run_with_repair(source_text, client, max_retries=3, feedback_mode="blind")
    feedback = client.calls[1][-1].content
    assert "invalid" in feedback
    assert "start_date" not in feedback and "format_error" not in feedback


def test_history_grows_each_attempt(resume_dict, source_text):
    bad = broken(resume_dict, start_date="Aug 2021")
    client = ScriptedClient(bad, bad, json.dumps(resume_dict))
    run_with_repair(source_text, client, max_retries=3)
    assert [len(c) for c in client.calls] == [2, 4, 6]


# ---- fixed / introduced diff ----

def test_diff_tracks_fixed_and_new(resume_dict, source_text):
    client = ScriptedClient(
        broken(resume_dict, start_date="Aug 2021"),                      # format error
        broken(resume_dict, company="Google"),                           # fixed date, new hallucination
        json.dumps(resume_dict),
    )
    result = run_with_repair(source_text, client, max_retries=3)
    a1, a2, a3 = result.attempts
    assert a1.fixed == [] and a1.introduced == []
    assert a2.fixed == ["format_error @ education[0].start_date"]
    assert a2.introduced == ["hallucination @ experience[0].company"]
    assert a3.fixed == ["hallucination @ experience[0].company"]
    assert result.initial_error_counts == {"format_error": 1}
    assert result.final_error_counts == {}


def test_diff_issues_direct():
    a = Issue(FailureType.FORMAT_ERROR, "email", "bad")
    b = Issue(FailureType.MISSING_FIELD, "phone", "missing")
    assert diff_issues([a, b], [b]) == (["format_error @ email"], [])


# ---- totals, errors, logging ----

def test_totals_add_up(resume_dict, source_text):
    client = ScriptedClient(broken(resume_dict, start_date="Aug 2021"), json.dumps(resume_dict))
    result = run_with_repair(source_text, client)
    assert result.total_input_tokens == 200 and result.total_output_tokens == 100
    assert result.total_latency_s == 1.0


def test_llm_crash_is_recorded_not_raised(resume_dict, source_text):
    client = ScriptedClient(broken(resume_dict, start_date="Aug 2021"), TimeoutError("quota exceeded"))
    result = run_with_repair(source_text, client, max_retries=3)
    assert not result.success and result.n_attempts == 1
    assert result.error == "TimeoutError: quota exceeded"


def test_save_run_writes_one_json_line(tmp_path, resume_dict, source_text):
    client = ScriptedClient(broken(resume_dict, start_date="Aug 2021"), json.dumps(resume_dict))
    result = run_with_repair(source_text, client)
    path = tmp_path / "logs" / "runs.jsonl"
    save_run(result, path, resume_id="r001")
    save_run(result, path, resume_id="r002")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["resume_id"] == "r001"
    assert record["success"] is True and record["n_attempts"] == 2
    assert record["attempts"][0]["issues"][0]["type"] == "format_error"
    assert record["resume"]["name"] == "Riya Sharma"
