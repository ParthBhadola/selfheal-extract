"""Field-level scoring against ground truth."""

import copy

import pytest

from experiments.metrics import compare, match_items, score_resume, set_scores


def acc(result, field):
    rows = [r for r in result["fields"] if r["field"] == field]
    return sum(r["exact"] for r in rows) / len(rows), sum(r["fuzzy"] for r in rows) / len(rows)


def test_perfect_prediction_scores_one(resume_dict):
    s = score_resume(resume_dict, copy.deepcopy(resume_dict))
    assert all(r["exact"] and r["fuzzy"] for r in s["fields"])
    assert s["sets"]["skills"]["exact"]["f1"] == 1.0


def test_unparseable_output_scores_zero(resume_dict):
    s = score_resume(resume_dict, None)
    assert not any(r["fuzzy"] for r in s["fields"] if r["field"] != "phone" or resume_dict["phone"])
    assert s["sets"]["skills"]["fuzzy"]["f1"] == 0.0


def test_fuzzy_forgives_small_drift_exact_does_not(resume_dict):
    pred = copy.deepcopy(resume_dict)
    pred["experience"][0]["company"] = "Infosys Ltd."
    pred["name"] = "Sharma Riya"
    s = score_resume(resume_dict, pred)
    assert acc(s, "name") == (0.0, 1.0)              # word order forgiven by fuzzy
    assert acc(s, "experience.company")[0] == 0.0


def test_dates_are_exact_only():
    assert compare("start_date", "2021-08", "2021-09") == (False, False)
    assert compare("end_date", "Present", "present") == (True, True)


def test_phone_compares_digits():
    assert compare("phone", "+91 98765 43210", "9876543210") == (True, True)


def test_cgpa_numeric_tolerance():
    assert compare("cgpa", 8.4, "8.40") == (True, True)
    assert compare("cgpa", 8.4, 8.5) == (False, False)


def test_null_vs_null_is_correct():
    assert compare("cgpa", None, None) == (True, True)
    assert compare("cgpa", None, 8.0) == (False, False)


def test_items_matched_regardless_of_order():
    gt = [{"company": "Zomato"}, {"company": "Infosys Limited"}]
    pred = [{"company": "Infosys Limited"}, {"company": "Zomato"}]
    pairs, extra = match_items(gt, pred, "company")
    assert [p["company"] for _, p in pairs] == ["Zomato", "Infosys Limited"] and extra == 0


def test_missing_item_scores_zero_on_all_its_fields(resume_dict):
    pred = copy.deepcopy(resume_dict)
    pred["experience"] = []
    s = score_resume(resume_dict, pred)
    assert acc(s, "experience.role") == (0.0, 0.0)
    assert s["items"]["experience"] == {"gt": 1, "matched": 0, "extra": 0}


def test_extra_item_counted(resume_dict):
    pred = copy.deepcopy(resume_dict)
    pred["experience"].append({"role": "Intern", "company": "Google", "start_date": None, "end_date": None, "description": None})
    assert score_resume(resume_dict, pred)["items"]["experience"]["extra"] == 1


def test_skill_set_scores():
    s = set_scores(["Python", "SQL", "Docker"], ["python", "SQL", "Kubernetes"])
    assert s["exact"]["precision"] == pytest.approx(2 / 3)
    assert s["exact"]["recall"] == pytest.approx(2 / 3)


def test_skills_as_string_counts_as_nothing():
    assert set_scores(["Python"], "Python")["exact"]["f1"] == 0.0
