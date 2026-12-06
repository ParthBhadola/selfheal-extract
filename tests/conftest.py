import copy

import pytest

SOURCE_TEXT = """
Riya Sharma
riya.sharma@gmail.com | +91 98765 43210

EDUCATION
B.Tech Computer Science, UPES Dehradun (Aug 2021 - May 2025)   CGPA: 8.4

EXPERIENCE
Data Science Intern, Infosys Limited (Jun 2024 - Aug 2024)
Built churn prediction models for telecom clients.

SKILLS: Python, SQL, Docker

PROJECTS
Resume Parser - extracts fields from PDFs using FastAPI
"""

VALID_RESUME = {
    "name": "Riya Sharma",
    "email": "riya.sharma@gmail.com",
    "phone": "+91 98765 43210",
    "education": [
        {
            "degree": "B.Tech Computer Science",
            "institution": "UPES Dehradun",
            "start_date": "2021-08",
            "end_date": "2025-05",
            "cgpa": 8.4,
        }
    ],
    "experience": [
        {
            "role": "Data Science Intern",
            "company": "Infosys Limited",
            "start_date": "2024-06",
            "end_date": "2024-08",
            "description": "Built churn prediction models for telecom clients.",
        }
    ],
    "skills": ["Python", "SQL", "Docker"],
    "projects": [
        {
            "title": "Resume Parser",
            "description": "Extracts fields from PDFs",
            "technologies": ["FastAPI"],
        }
    ],
}


@pytest.fixture
def resume_dict():
    """Fresh deep copy per test so one test's edits can't leak into another."""
    return copy.deepcopy(VALID_RESUME)


@pytest.fixture
def source_text():
    return SOURCE_TEXT
