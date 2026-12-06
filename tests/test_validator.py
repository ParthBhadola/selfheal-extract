"""Tests for src/validator.py: parsing, error classification and the grounding check."""

import json

from src.validator import FailureType, format_issues_for_llm, parse_json, validate_output


def types_of(result) -> set[FailureType]:
    return {issue.type for issue in result.issues}


# ---- JSON parsing ----

def test_clean_json_parses(resume_dict):
    data, issue = parse_json(json.dumps(resume_dict))
    assert issue is None and data["name"] == "Riya Sharma"


def test_markdown_fences_are_stripped(resume_dict):
    data, issue = parse_json("```json\n" + json.dumps(resume_dict) + "\n```")
    assert issue is None and data["email"] == "riya.sharma@gmail.com"


def test_surrounding_prose_is_stripped(resume_dict):
    data, issue = parse_json("Sure! Here is the JSON:\n" + json.dumps(resume_dict) + "\nHope that helps.")
    assert issue is None


def test_broken_json_is_parse_error():
    result = validate_output('{"name": "Riya", "email": ')
    assert not result.is_valid
    assert types_of(result) == {FailureType.JSON_PARSE}


def test_json_array_is_parse_error():
    result = validate_output("[1, 2, 3]")
    assert types_of(result) == {FailureType.JSON_PARSE}


# ---- full validation ----

def test_valid_output_passes_with_grounding(resume_dict, source_text):
    result = validate_output(json.dumps(resume_dict), source_text)
    assert result.is_valid, result.issues
    assert result.resume.name == "Riya Sharma"


def test_each_category_is_classified(resume_dict):
    del resume_dict["phone"]                                # missing_field
    resume_dict["skills"] = "Python"                        # type_error
    resume_dict["education"][0]["start_date"] = "Aug 2021"  # format_error
    resume_dict["experience"][0]["end_date"] = "2024-01"    # logical_error (before 2024-06)
    resume_dict["hobbies"] = ["chess"]                      # extra_field
    result = validate_output(json.dumps(resume_dict), check_grounding=False)
    assert types_of(result) == {
        FailureType.MISSING_FIELD,
        FailureType.TYPE_ERROR,
        FailureType.FORMAT_ERROR,
        FailureType.LOGICAL_ERROR,
        FailureType.EXTRA_FIELD,
    }
    assert result.resume is None


def test_issue_locations_are_readable(resume_dict):
    resume_dict["education"][0]["start_date"] = "Aug 2021"
    result = validate_output(json.dumps(resume_dict))
    assert result.issues[0].loc == "education[0].start_date"
    assert result.issues[0].value == "Aug 2021"


def test_counts_groups_by_type(resume_dict):
    resume_dict["email"] = "bad"
    resume_dict["education"][0]["start_date"] = "bad"
    result = validate_output(json.dumps(resume_dict))
    assert result.counts() == {"format_error": 2}


# ---- grounding / hallucination ----

def test_invented_company_is_hallucination(resume_dict, source_text):
    resume_dict["experience"][0]["company"] = "Google"
    result = validate_output(json.dumps(resume_dict), source_text)
    assert not result.is_valid
    assert [(i.type, i.loc) for i in result.issues] == [(FailureType.HALLUCINATION, "experience[0].company")]


def test_invented_skill_is_hallucination(resume_dict, source_text):
    resume_dict["skills"].append("Kubernetes")
    result = validate_output(json.dumps(resume_dict), source_text)
    assert [i.loc for i in result.issues] == ["skills[3]"]


def test_small_typo_still_counts_as_grounded(resume_dict, source_text):
    resume_dict["experience"][0]["company"] = "Infosys Limted"
    assert validate_output(json.dumps(resume_dict), source_text).is_valid


def test_case_and_punctuation_ignored(resume_dict, source_text):
    resume_dict["education"][0]["institution"] = "upes, dehradun"
    assert validate_output(json.dumps(resume_dict), source_text).is_valid


def test_phone_matched_on_digits(resume_dict, source_text):
    resume_dict["phone"] = "9876543210"
    assert validate_output(json.dumps(resume_dict), source_text).is_valid


def test_wrong_phone_is_hallucination(resume_dict, source_text):
    resume_dict["phone"] = "9999999999"
    result = validate_output(json.dumps(resume_dict), source_text)
    assert types_of(result) == {FailureType.HALLUCINATION}


def test_wrong_email_is_hallucination(resume_dict, source_text):
    resume_dict["email"] = "riya@gmail.com"
    result = validate_output(json.dumps(resume_dict), source_text)
    assert types_of(result) == {FailureType.HALLUCINATION}


def test_grounding_runs_even_when_schema_fails(resume_dict, source_text):
    resume_dict["experience"][0]["company"] = "Google"
    resume_dict["email"] = "not-an-email"
    result = validate_output(json.dumps(resume_dict), source_text)
    assert FailureType.HALLUCINATION in types_of(result)
    assert FailureType.FORMAT_ERROR in types_of(result)


def test_grounding_can_be_switched_off(resume_dict, source_text):
    resume_dict["experience"][0]["company"] = "Google"
    assert validate_output(json.dumps(resume_dict), source_text, check_grounding=False).is_valid


# ---- feedback text for the repair loop ----

def test_feedback_text_contains_type_loc_and_value(resume_dict):
    resume_dict["education"][0]["end_date"] = "May 2025"
    result = validate_output(json.dumps(resume_dict))
    text = format_issues_for_llm(result.issues)
    assert text == (
        "- [format_error] education[0].end_date: "
        "Date 'May 2025' must be in YYYY-MM format (got: 'May 2025')"
    )
