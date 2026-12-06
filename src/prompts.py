"""
Prompt text lives here, separate from logic, so you can read and change it
in one place. The repair prompt gets added in Phase 3.

We deliberately do NOT use the provider's native JSON / structured-output mode.
The whole point of the project is to measure how often free-form output breaks
the schema and how well feedback repairs it. Native structured output is a
fair comparison for the report's "future work", not the baseline.
"""

import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

# The shape we show the LLM. tests/test_prompts.py checks these keys match
# src/schema.py exactly, so the prompt and the schema can't drift apart.
JSON_SKELETON = {
    "name": "string",
    "email": "string",
    "phone": "string or null",
    "education": [
        {
            "degree": "string",
            "institution": "string",
            "start_date": "YYYY-MM or null",
            "end_date": "YYYY-MM, \"Present\" or null",
            "cgpa": "number on a 0-10 scale or null",
        }
    ],
    "experience": [
        {
            "role": "string",
            "company": "string",
            "start_date": "YYYY-MM or null",
            "end_date": "YYYY-MM, \"Present\" or null",
            "description": "string or null",
        }
    ],
    "skills": ["string"],
    "projects": [
        {
            "title": "string",
            "description": "string or null",
            "technologies": ["string"],
        }
    ],
}

SYSTEM_PROMPT = f"""You extract structured data from resumes.

Return ONLY one JSON object with exactly this shape:
{json.dumps(JSON_SKELETON, indent=2)}

Rules:
1. Include every key shown, even if the value is null or an empty list.
2. Do not add any keys that are not shown.
3. Dates must be YYYY-MM. Use "Present" for an ongoing end date. Use null if a date is not given.
4. cgpa must be a number from 0 to 10. If only a percentage is given, use null.
5. Copy names, companies, institutions, project titles and skills exactly as written in the resume.
6. Never invent information that is not in the resume. If something is missing, use null or [].
7. No markdown, no code fences and no explanation. Only the JSON object."""


def build_extraction_messages(resume_text: str) -> list[BaseMessage]:
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Resume text:\n<resume>\n{resume_text}\n</resume>"),
    ]


# ---------- repair prompts (Phase 3) ----------

# SPECIFIC feedback: the exact validator errors go back to the model.
REPAIR_PROMPT_SPECIFIC = """Your previous JSON failed validation with these problems:
{issues}

How to fix them:
- format_error / logical_error: correct the value using the resume text.
- missing_field: add the key. Use null or [] if the resume doesn't have it.
- type_error: use the type shown in the original shape.
- extra_field: remove the key.
- hallucination: the value is not in the resume. Copy it exactly as written there, or remove it / use null.

Fix only these problems and keep everything else the same.
Return the full corrected JSON object only."""

# BLIND feedback (ablation baseline): the model learns it failed, but not why.
# We still keep the conversation history. A blind retry that just resent the
# original prompt at temperature 0 would return the same output and prove nothing.
REPAIR_PROMPT_BLIND = """Your previous JSON was invalid.
Return the full corrected JSON object only."""


def build_repair_feedback(issues_text: str, specific: bool = True) -> HumanMessage:
    if specific:
        return HumanMessage(content=REPAIR_PROMPT_SPECIFIC.format(issues=issues_text))
    return HumanMessage(content=REPAIR_PROMPT_BLIND)
