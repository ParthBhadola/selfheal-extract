"""
Pydantic v2 schema for one parsed resume.

This file is the "contract". Whatever the LLM returns has to fit these
classes exactly, or validation fails and the repair loop kicks in.

Design choices (worth knowing for the viva):
- Every key is REQUIRED. A value may be null, but the key must exist.
  That way a dropped key is always caught as a "missing field" error.
- extra="forbid": any key we didn't define (an invented field) is an error.
- Custom checks raise PydanticCustomError with our own error type names
  (date_format, email_format, date_order ...). validator.py maps those
  names onto the failure taxonomy.
"""

import re
from typing import Annotated, Optional

from pydantic import AfterValidator, BaseModel, ConfigDict, field_validator, model_validator
from pydantic_core import PydanticCustomError

DATE_RE = re.compile(r"^(\d{4})-(\d{2})$")
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
PRESENT = "Present"
MIN_YEAR, MAX_YEAR = 1950, 2100


# ---------- small reusable checks ----------

def _not_empty(value: str) -> str:
    if not value.strip():
        raise PydanticCustomError("empty_field", "Field must not be empty")
    return value


def _check_date(value: Optional[str]) -> Optional[str]:
    """Dates must be YYYY-MM with a real month and a sane year. None is allowed."""
    if value is None:
        return value
    match = DATE_RE.match(value)
    if not match:
        raise PydanticCustomError(
            "date_format", "Date '{value}' must be in YYYY-MM format", {"value": value}
        )
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise PydanticCustomError(
            "date_format", "Month in '{value}' must be between 01 and 12", {"value": value}
        )
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise PydanticCustomError(
            "date_format",
            "Year in '{value}' must be between {lo} and {hi}",
            {"value": value, "lo": MIN_YEAR, "hi": MAX_YEAR},
        )
    return value


def _check_end_date(value: Optional[str]) -> Optional[str]:
    """End dates can also be 'Present' (any casing gets normalised)."""
    if value is not None and value.lower() == "present":
        return PRESENT
    return _check_date(value)


def _check_email(value: str) -> str:
    if not EMAIL_RE.match(value):
        raise PydanticCustomError(
            "email_format", "'{value}' is not a valid email address", {"value": value}
        )
    return value


def _check_phone(value: Optional[str]) -> Optional[str]:
    """Keep the phone as written, but it must contain 10 to 15 digits."""
    if value is None:
        return value
    digits = re.sub(r"[\s\-().+]", "", value)
    if not digits.isdigit() or not 10 <= len(digits) <= 15:
        raise PydanticCustomError(
            "phone_format", "Phone '{value}' must contain 10 to 15 digits", {"value": value}
        )
    return value


def _check_order(start: Optional[str], end: Optional[str]) -> None:
    """YYYY-MM strings sort correctly as plain strings, so '<' works here."""
    if start and end and end != PRESENT and end < start:
        raise PydanticCustomError(
            "date_order",
            "end_date {end} is before start_date {start}",
            {"start": start, "end": end},
        )


# Annotated types = a type plus the check that runs after Pydantic parses it
NonEmptyStr = Annotated[str, AfterValidator(_not_empty)]
YearMonth = Annotated[Optional[str], AfterValidator(_check_date)]
EndDate = Annotated[Optional[str], AfterValidator(_check_end_date)]
Email = Annotated[str, AfterValidator(_check_email)]
Phone = Annotated[Optional[str], AfterValidator(_check_phone)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------- the actual schema ----------

class Education(StrictModel):
    degree: NonEmptyStr
    institution: NonEmptyStr
    start_date: YearMonth
    end_date: EndDate
    cgpa: Optional[float]

    @field_validator("cgpa")
    @classmethod
    def cgpa_in_range(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not 0 <= value <= 10:
            raise PydanticCustomError(
                "cgpa_range", "CGPA {value} must be on a 0 to 10 scale", {"value": value}
            )
        return value

    @model_validator(mode="after")
    def dates_in_order(self) -> "Education":
        _check_order(self.start_date, self.end_date)
        return self


class Experience(StrictModel):
    role: NonEmptyStr
    company: NonEmptyStr
    start_date: YearMonth
    end_date: EndDate
    description: Optional[str]

    @model_validator(mode="after")
    def dates_in_order(self) -> "Experience":
        _check_order(self.start_date, self.end_date)
        return self


class Project(StrictModel):
    title: NonEmptyStr
    description: Optional[str]
    technologies: list[NonEmptyStr]


class Resume(StrictModel):
    name: NonEmptyStr
    email: Email
    phone: Phone
    education: list[Education]
    experience: list[Experience]
    skills: list[NonEmptyStr]
    projects: list[Project]
