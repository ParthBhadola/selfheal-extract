"""
Field-level accuracy: compare one predicted resume dict against its ground truth.

Two scores per field:
  exact  normalised string equality (lowercase, punctuation and extra spaces removed)
  fuzzy  rapidfuzz token_sort_ratio >= threshold (forgives word order and small typos)
Dates, CGPA, email and phone are only meaningful as exact, so their fuzzy = exact.

Lists (education, experience, projects) are matched item-by-item first, because the
LLM may return them in a different order. We pair each ground-truth item with the
most similar unused predicted item (by institution / company / title). A ground-truth
item with no partner scores 0 on all its fields: missing data is an error.

Skills and project technologies are sets, so they get precision / recall / F1.
"""

import re
from typing import Any, Optional

from rapidfuzz import fuzz

from experiments.config import DESCRIPTION_THRESHOLD, FUZZY_THRESHOLD, ITEM_MATCH_THRESHOLD

LIST_FIELDS = {
    "education": ("institution", ["degree", "institution", "start_date", "end_date", "cgpa"]),
    "experience": ("company", ["role", "company", "start_date", "end_date", "description"]),
    "projects": ("title", ["title", "description"]),
}
EXACT_ONLY = {"start_date", "end_date", "cgpa", "email", "phone"}


def norm(value: Any) -> str:
    text = str(value).lower()
    text = re.sub(r"[^\w+#.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _digits(value) -> str:
    return re.sub(r"\D", "", str(value))[-10:]


def compare(field: str, gt: Any, pred: Any) -> tuple[bool, bool]:
    """(exact, fuzzy) for one field value."""
    if gt is None or pred is None:
        same = gt is None and pred is None
        return same, same
    if field == "cgpa":
        try:
            ok = abs(float(gt) - float(pred)) < 0.05
        except (TypeError, ValueError):
            ok = False
        return ok, ok
    if field == "phone":
        ok = _digits(gt) == _digits(pred)
        return ok, ok
    exact = norm(gt) == norm(pred)
    if field in EXACT_ONLY:
        return exact, exact
    threshold = DESCRIPTION_THRESHOLD if field == "description" else FUZZY_THRESHOLD
    scorer = fuzz.token_set_ratio if field == "description" else fuzz.token_sort_ratio
    return exact, exact or scorer(norm(gt), norm(pred)) >= threshold


def match_items(gt_items: list, pred_items: list, key: str) -> tuple[list[tuple[dict, Optional[dict]]], int]:
    """Greedy best-first pairing. Returns (pairs, number of unmatched predicted items)."""
    pred_items = [p for p in pred_items if isinstance(p, dict)]
    candidates = []
    for gi, g in enumerate(gt_items):
        for pi, p in enumerate(pred_items):
            score = fuzz.token_sort_ratio(norm(g.get(key, "")), norm(p.get(key, "") or ""))
            if score >= ITEM_MATCH_THRESHOLD:
                candidates.append((score, gi, pi))
    used_g, used_p, partner = set(), set(), {}
    for score, gi, pi in sorted(candidates, reverse=True):
        if gi not in used_g and pi not in used_p:
            used_g.add(gi), used_p.add(pi)
            partner[gi] = pred_items[pi]
    pairs = [(g, partner.get(i)) for i, g in enumerate(gt_items)]
    return pairs, len(pred_items) - len(used_p)


def set_scores(gt: list, pred: Any) -> dict:
    gt_set = {norm(x) for x in gt}
    pred_set = {norm(x) for x in pred} if isinstance(pred, list) else set()
    out = {}
    for mode in ("exact", "fuzzy"):
        if mode == "exact":
            hit_p = {p for p in pred_set if p in gt_set}
            hit_g = {g for g in gt_set if g in pred_set}
        else:
            ok = lambda a, b: a == b or fuzz.ratio(a, b) >= FUZZY_THRESHOLD
            hit_p = {p for p in pred_set if any(ok(p, g) for g in gt_set)}
            hit_g = {g for g in gt_set if any(ok(g, p) for p in pred_set)}
        precision = len(hit_p) / len(pred_set) if pred_set else float(not gt_set)
        recall = len(hit_g) / len(gt_set) if gt_set else float(not pred_set)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[mode] = {"precision": precision, "recall": recall, "f1": f1}
    return out


def score_resume(gt: dict, pred: Optional[dict]) -> dict:
    """
    pred may be None (unparseable output) or malformed. Everything is read defensively.
    Returns {"fields": [{"field", "exact", "fuzzy"}...], "sets": {...}, "items": {...}}
    """
    pred = pred if isinstance(pred, dict) else {}
    fields = []
    for f in ("name", "email", "phone"):
        e, z = compare(f, gt[f], pred.get(f))
        fields.append({"field": f, "exact": e, "fuzzy": z})

    items = {}
    for section, (key, sub_fields) in LIST_FIELDS.items():
        pred_list = pred.get(section) if isinstance(pred.get(section), list) else []
        pairs, extra = match_items(gt[section], pred_list, key)
        items[section] = {"gt": len(gt[section]), "matched": sum(p is not None for _, p in pairs), "extra": extra}
        for g, p in pairs:
            for f in sub_fields:
                e, z = (False, False) if p is None else compare(f, g[f], p.get(f))
                fields.append({"field": f"{section}.{f}", "exact": e, "fuzzy": z})

    tech_gt = [t for p in gt["projects"] for t in p["technologies"]]
    tech_pred = []
    for p in pred.get("projects") or []:
        if isinstance(p, dict) and isinstance(p.get("technologies"), list):
            tech_pred += p["technologies"]
    sets = {"skills": set_scores(gt["skills"], pred.get("skills")),
            "projects.technologies": set_scores(tech_gt, tech_pred)}
    return {"fields": fields, "sets": sets, "items": items}
