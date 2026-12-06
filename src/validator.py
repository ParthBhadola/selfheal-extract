"""
Turns raw LLM text into either a valid Resume or a list of classified issues.

Pipeline for one LLM output:
    raw text -> parse_json -> Resume.model_validate -> grounding check
Each stage can add Issues. No issues means the output is valid.

Failure taxonomy (FailureType):
    json_parse_error  output isn't a JSON object at all
    missing_field     a required key is absent or a required value is empty
    type_error        wrong type (e.g. skills given as one string, not a list)
    format_error      right type, wrong shape (bad date, email, phone, CGPA scale)
    logical_error     each field is fine alone but they contradict (end < start)
    hallucination     value doesn't appear in the source resume text
    extra_field       key that isn't in the schema (invented field)
"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from pydantic import ValidationError
from rapidfuzz import fuzz

from src.schema import Resume


class FailureType(str, Enum):
    JSON_PARSE = "json_parse_error"
    MISSING_FIELD = "missing_field"
    TYPE_ERROR = "type_error"
    FORMAT_ERROR = "format_error"
    LOGICAL_ERROR = "logical_error"
    HALLUCINATION = "hallucination"
    EXTRA_FIELD = "extra_field"


# Pydantic error type -> our category. Anything not listed is a type error
# (string_type, list_type, float_parsing, model_type ...).
_PYDANTIC_TO_FAILURE = {
    "missing": FailureType.MISSING_FIELD,
    "empty_field": FailureType.MISSING_FIELD,
    "date_format": FailureType.FORMAT_ERROR,
    "email_format": FailureType.FORMAT_ERROR,
    "phone_format": FailureType.FORMAT_ERROR,
    "cgpa_range": FailureType.FORMAT_ERROR,
    "date_order": FailureType.LOGICAL_ERROR,
    "extra_forbidden": FailureType.EXTRA_FIELD,
}

DEFAULT_FUZZY_THRESHOLD = 85


@dataclass
class Issue:
    type: FailureType
    loc: str          # e.g. "education[0].end_date"
    message: str
    value: Any = None


@dataclass
class ValidationResult:
    is_valid: bool
    resume: Optional[Resume]
    issues: list[Issue] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """How many issues of each type, e.g. {'format_error': 2}."""
        return dict(Counter(issue.type.value for issue in self.issues))


# ---------- stage 1: JSON parsing ----------

def parse_json(raw: str) -> tuple[Optional[dict], Optional[Issue]]:
    """
    LLMs often wrap JSON in ```json fences or add a sentence around it.
    We strip that packaging (it isn't a content error), then json.loads.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, Issue(FailureType.JSON_PARSE, "<root>", f"Invalid JSON: {exc}")
    if not isinstance(data, dict):
        return None, Issue(FailureType.JSON_PARSE, "<root>", "Top-level JSON must be an object")
    return data, None


# ---------- stage 2: schema validation ----------

def _format_loc(loc: tuple) -> str:
    """('education', 0, 'end_date') -> 'education[0].end_date'"""
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out or "<root>"


def schema_issues(data: dict) -> tuple[Optional[Resume], list[Issue]]:
    try:
        return Resume.model_validate(data), []
    except ValidationError as exc:
        issues = []
        for err in exc.errors():
            value = err.get("input")
            if isinstance(value, (dict, list)):
                value = None  # don't drag whole objects into the feedback
            issues.append(
                Issue(
                    type=_PYDANTIC_TO_FAILURE.get(err["type"], FailureType.TYPE_ERROR),
                    loc=_format_loc(err["loc"]),
                    message=err["msg"],
                    value=value,
                )
            )
        return None, issues


# ---------- stage 3: grounding (hallucination) check ----------

def _normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w@.+\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _grounded_fields(data: dict) -> list[tuple[str, str]]:
    """
    (loc, value) pairs that should be copied verbatim from the resume.
    We skip dates, CGPA and descriptions on purpose: the LLM is *supposed*
    to reformat or summarise those, so string matching would give false alarms.
    Walks the raw dict defensively because the schema may have failed.
    """
    pairs = []
    for key in ("name", "email", "phone"):
        if isinstance(data.get(key), str):
            pairs.append((key, data[key]))
    for section, sub_key in (("education", "institution"), ("experience", "company"), ("projects", "title")):
        items = data.get(section)
        if isinstance(items, list):
            for i, item in enumerate(items):
                if isinstance(item, dict) and isinstance(item.get(sub_key), str):
                    pairs.append((f"{section}[{i}].{sub_key}", item[sub_key]))
    skills = data.get("skills")
    if isinstance(skills, list):
        for i, skill in enumerate(skills):
            if isinstance(skill, str):
                pairs.append((f"skills[{i}]", skill))
    return pairs


def _is_grounded(loc: str, value: str, source_norm: str, source_digits: str, threshold: int) -> bool:
    if not value.strip():
        return True  # emptiness is the schema's job, not ours
    if loc == "email":
        compact = source_norm.replace(" ", "")
        return value.lower() in source_norm or value.lower() in compact
    if loc == "phone":
        digits = re.sub(r"\D", "", value)
        return digits[-10:] in source_digits
    return fuzz.partial_ratio(_normalise(value), source_norm) >= threshold


def grounding_issues(data: dict, source_text: str, threshold: int = DEFAULT_FUZZY_THRESHOLD) -> list[Issue]:
    source_norm = _normalise(source_text)
    source_digits = re.sub(r"\D", "", source_text)
    return [
        Issue(FailureType.HALLUCINATION, loc, "Value not found in the source resume text", value)
        for loc, value in _grounded_fields(data)
        if not _is_grounded(loc, value, source_norm, source_digits, threshold)
    ]


# ---------- public entry point ----------

def validate_output(
    raw: str,
    source_text: Optional[str] = None,
    check_grounding: bool = True,
    threshold: int = DEFAULT_FUZZY_THRESHOLD,
) -> ValidationResult:
    data, parse_issue = parse_json(raw)
    if parse_issue:
        return ValidationResult(False, None, [parse_issue])

    resume, issues = schema_issues(data)
    if check_grounding and source_text:
        issues += grounding_issues(data, source_text, threshold)

    return ValidationResult(is_valid=not issues, resume=resume if not issues else None, issues=issues)


def format_issues_for_llm(issues: list[Issue]) -> str:
    """The exact text the repair loop (Phase 3) will send back to the LLM."""
    lines = []
    for issue in issues:
        line = f"- [{issue.type.value}] {issue.loc}: {issue.message}"
        if issue.value is not None:
            line += f" (got: {issue.value!r})"
        lines.append(line)
    return "\n".join(lines)
