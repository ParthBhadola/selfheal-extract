"""Tests for src/schema.py: does each rule accept good data and reject bad data?"""

import pytest
from pydantic import ValidationError

from src.schema import Resume


def error_types(data: dict) -> list[str]:
    with pytest.raises(ValidationError) as exc:
        Resume.model_validate(data)
    return [e["type"] for e in exc.value.errors()]


def test_valid_resume_passes(resume_dict):
    resume = Resume.model_validate(resume_dict)
    assert resume.name == "Riya Sharma"
    assert resume.education[0].cgpa == 8.4


def test_whitespace_is_stripped(resume_dict):
    resume_dict["name"] = "  Riya Sharma  "
    assert Resume.model_validate(resume_dict).name == "Riya Sharma"


# ---- missing / empty ----

def test_missing_key_is_rejected(resume_dict):
    del resume_dict["email"]
    assert error_types(resume_dict) == ["missing"]


def test_nullable_key_must_still_be_present(resume_dict):
    del resume_dict["phone"]
    assert error_types(resume_dict) == ["missing"]


def test_null_phone_is_allowed(resume_dict):
    resume_dict["phone"] = None
    assert Resume.model_validate(resume_dict).phone is None


def test_empty_name_is_rejected(resume_dict):
    resume_dict["name"] = "   "
    assert error_types(resume_dict) == ["empty_field"]


def test_empty_lists_are_allowed(resume_dict):
    resume_dict["projects"] = []
    resume_dict["experience"] = []
    Resume.model_validate(resume_dict)


# ---- dates ----

@pytest.mark.parametrize("bad", ["Jan 2023", "2023/01", "2023-1", "01-2023", "2023-13", "2023-00", "1800-05"])
def test_bad_dates_are_rejected(resume_dict, bad):
    resume_dict["education"][0]["start_date"] = bad
    assert error_types(resume_dict) == ["date_format"]


@pytest.mark.parametrize("present", ["Present", "present", "PRESENT"])
def test_present_end_date_is_normalised(resume_dict, present):
    resume_dict["experience"][0]["end_date"] = present
    assert Resume.model_validate(resume_dict).experience[0].end_date == "Present"


def test_present_not_allowed_as_start_date(resume_dict):
    resume_dict["experience"][0]["start_date"] = "Present"
    assert error_types(resume_dict) == ["date_format"]


def test_end_before_start_is_rejected(resume_dict):
    resume_dict["experience"][0]["start_date"] = "2024-08"
    resume_dict["experience"][0]["end_date"] = "2024-06"
    assert error_types(resume_dict) == ["date_order"]


def test_same_month_start_and_end_is_fine(resume_dict):
    resume_dict["experience"][0]["start_date"] = "2024-06"
    resume_dict["experience"][0]["end_date"] = "2024-06"
    Resume.model_validate(resume_dict)


def test_order_check_skipped_when_start_missing(resume_dict):
    resume_dict["education"][0]["start_date"] = None
    Resume.model_validate(resume_dict)


# ---- email / phone / cgpa ----

@pytest.mark.parametrize("bad", ["riya.gmail.com", "riya@", "riya@gmail", "riya sharma@gmail.com"])
def test_bad_email_is_rejected(resume_dict, bad):
    resume_dict["email"] = bad
    assert error_types(resume_dict) == ["email_format"]


@pytest.mark.parametrize("bad", ["12345", "call me", "+91 98765"])
def test_bad_phone_is_rejected(resume_dict, bad):
    resume_dict["phone"] = bad
    assert error_types(resume_dict) == ["phone_format"]


def test_cgpa_out_of_range_is_rejected(resume_dict):
    resume_dict["education"][0]["cgpa"] = 84.0  # a percentage, not a CGPA
    assert error_types(resume_dict) == ["cgpa_range"]


def test_cgpa_numeric_string_is_coerced(resume_dict):
    resume_dict["education"][0]["cgpa"] = "8.4"
    assert Resume.model_validate(resume_dict).education[0].cgpa == 8.4


# ---- types / extras ----

def test_skills_as_string_is_type_error(resume_dict):
    resume_dict["skills"] = "Python, SQL, Docker"
    assert error_types(resume_dict) == ["list_type"]


def test_name_as_number_is_type_error(resume_dict):
    resume_dict["name"] = 123
    assert error_types(resume_dict) == ["string_type"]


def test_invented_field_is_rejected(resume_dict):
    resume_dict["linkedin"] = "linkedin.com/in/riya"
    assert error_types(resume_dict) == ["extra_forbidden"]


def test_invented_nested_field_is_rejected(resume_dict):
    resume_dict["experience"][0]["salary"] = "10 LPA"
    assert error_types(resume_dict) == ["extra_forbidden"]
