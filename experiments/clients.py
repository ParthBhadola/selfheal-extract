"""
Wrappers that sit around the real LLMClient during benchmarks.
Each one has the same .invoke(messages) / .model_name interface, so the repair loop
doesn't know or care that it's wrapped.

    CachedClient(ThrottledClient(LLMClient))   <- what run_benchmark builds

CachedClient    same prompt seen before -> answer from disk, no API call.
                Saves quota on reruns, and specific/blind runs share attempt 1 (identical prompt).
ThrottledClient waits between calls so we stay under the free tier's requests-per-minute.
SimulatedClient FAKE model for --dry-run only. It corrupts the ground truth on purpose
                so the whole pipeline (runner, scoring, charts, MLflow) can be checked
                without an API key. Its numbers mean nothing. Never report them.
"""

import copy
import hashlib
import json
import random
import sqlite3
import time
from pathlib import Path

from src.llm_client import LLMResponse


class CachedClient:
    def __init__(self, client, db_path: Path):
        self.client = client
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, text TEXT, input_tokens INT,"
            " output_tokens INT, latency_s REAL, model TEXT)"
        )
        self.hits = self.misses = 0

    @property
    def model_name(self) -> str:
        return self.client.model_name

    def _key(self, messages) -> str:
        payload = json.dumps([self.model_name] + [[m.type, m.content] for m in messages], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def invoke(self, messages) -> LLMResponse:
        key = self._key(messages)
        row = self.db.execute(
            "SELECT text, input_tokens, output_tokens, latency_s, model FROM calls WHERE key = ?", (key,)
        ).fetchone()
        if row:
            self.hits += 1
            return LLMResponse(*row)   # original latency kept, so latency stats stay honest
        self.misses += 1
        response = self.client.invoke(messages)
        self.db.execute(
            "INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?)",
            (key, response.text, response.input_tokens, response.output_tokens, response.latency_s, response.model),
        )
        self.db.commit()
        return response


class ThrottledClient:
    def __init__(self, client, rpm: float, clock=time.monotonic, sleep=time.sleep):
        self.client = client
        self.min_gap = 60.0 / rpm if rpm > 0 else 0.0
        self.clock, self.sleep = clock, sleep
        self._last = None

    @property
    def model_name(self) -> str:
        return self.client.model_name

    def invoke(self, messages) -> LLMResponse:
        if self._last is not None:
            wait = self.min_gap - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()
        return self.client.invoke(messages)


# ---------------- dry-run simulator ----------------

HARD_STYLES = {"two_column", "dense_paragraph", "odd_dates", "hinglish", "noisy"}
MON = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _corrupt(data: dict, kind: str) -> dict:
    """Apply one deliberate mistake. Returns data unchanged if it doesn't apply."""
    d = copy.deepcopy(data)
    if kind == "format_error" and d["education"] and d["education"][0]["start_date"]:
        y, m = d["education"][0]["start_date"].split("-")
        d["education"][0]["start_date"] = f"{MON[int(m)]} {y}"
    elif kind == "missing_field":
        d.pop("phone", None)
    elif kind == "type_error":
        d["skills"] = ", ".join(d["skills"])
    elif kind == "hallucination" and d["experience"]:
        d["experience"][0]["company"] = "Google India"
    elif kind == "extra_field":
        d["linkedin"] = "linkedin.com/in/someone"
    elif kind == "logical_error":
        for x in d["experience"]:
            if x["end_date"] not in (None, "Present") and x["start_date"] and x["start_date"] != x["end_date"]:
                x["start_date"], x["end_date"] = x["end_date"], x["start_date"]
                break
    elif kind == "content_slip" and d["skills"]:
        d["skills"] = d["skills"][:-1]      # silent error: passes validation, only field accuracy sees it
    return d


class SimulatedClient:
    KINDS = ["json_parse_error", "format_error", "missing_field", "type_error",
             "hallucination", "extra_field", "logical_error", "content_slip"]

    def __init__(self, cases: dict, seed: int = 0, p_error: float = 0.12,
                 p_fix_specific: float = 0.85, p_fix_blind: float = 0.35, p_new_error: float = 0.05):
        """cases: resume_text -> (ground_truth_dict, style)"""
        self.cases, self.seed = cases, seed
        self.p_error, self.p_fix_specific, self.p_fix_blind, self.p_new = p_error, p_fix_specific, p_fix_blind, p_new_error
        self.state = {}  # resume_text -> set of active mistakes
        self.model_name = "simulated/dry-run"

    def _rng(self, text: str, turn: int) -> random.Random:
        h = hashlib.sha256(f"{self.seed}|{turn}|{text}".encode()).hexdigest()
        return random.Random(int(h[:16], 16))

    def invoke(self, messages) -> LLMResponse:
        human = [m for m in messages if m.type == "human"]
        text = human[0].content.split("<resume>\n", 1)[1].rsplit("\n</resume>", 1)[0]
        gt, style = self.cases[text]
        turn = len(human)
        rng = self._rng(text, turn)

        if turn == 1:
            p = self.p_error * (2 if style in HARD_STYLES else 1)
            active = {k for k in self.KINDS if rng.random() < p}
        else:
            specific = "failed validation" in human[-1].content
            p_fix = self.p_fix_specific if specific else self.p_fix_blind
            active = {k for k in self.state[text] if k == "content_slip" or rng.random() > p_fix}
            if rng.random() < self.p_new:
                active.add(rng.choice(self.KINDS[1:]))
        self.state[text] = active

        data = gt
        for kind in sorted(active - {"json_parse_error"}):
            data = _corrupt(data, kind)
        out = json.dumps(data, ensure_ascii=False)
        if "json_parse_error" in active:
            out = out[: len(out) // 2]
        tokens_in = sum(len(m.content) for m in messages) // 4
        return LLMResponse(out, tokens_in, len(out) // 4, round(0.8 + rng.random(), 3), self.model_name)
