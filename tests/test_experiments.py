"""Benchmark runner, client wrappers, truncation, statistics and the analysis pipeline."""

import json

import pytest
from langchain_core.messages import HumanMessage

from experiments import analysis
from experiments.analysis import mcnemar_exact, truncate, wilson
from experiments.clients import CachedClient, ThrottledClient
from experiments.run_benchmark import load_rows, run_benchmark, simulated_client
from src.llm_client import LLMResponse


class CountingClient:
    model_name = "count/test"

    def __init__(self, replies=None, error=None):
        self.calls, self.replies, self.error = 0, replies, error

    def invoke(self, messages):
        self.calls += 1
        if self.error:
            raise RuntimeError(self.error)
        return LLMResponse(f"reply {self.calls}", 10, 5, 0.1, self.model_name)


# ---- wrappers ----

def test_cache_avoids_repeat_calls(tmp_path):
    inner = CountingClient()
    client = CachedClient(inner, tmp_path / "c.sqlite")
    msgs = [HumanMessage(content="hello")]
    first, second = client.invoke(msgs), client.invoke(msgs)
    assert inner.calls == 1 and first == second and client.hits == 1
    client.invoke([HumanMessage(content="different")])
    assert inner.calls == 2


def test_cache_survives_restart(tmp_path):
    msgs = [HumanMessage(content="hello")]
    CachedClient(CountingClient(), tmp_path / "c.sqlite").invoke(msgs)
    inner = CountingClient()
    CachedClient(inner, tmp_path / "c.sqlite").invoke(msgs)
    assert inner.calls == 0


def test_throttle_waits_between_calls():
    now = [0.0]
    slept = []
    client = ThrottledClient(CountingClient(), rpm=6, clock=lambda: now[0],
                             sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    client.invoke([]); now[0] += 4
    client.invoke([])
    assert slept == [pytest.approx(6.0)]   # 6 rpm = one call per 10 s, 4 s already passed


# ---- statistics ----

def test_wilson_matches_known_value():
    lo, hi = wilson(40, 50)
    assert (round(lo, 3), round(hi, 3)) == (0.670, 0.888)


def test_mcnemar():
    a = [True] * 10 + [False] * 2
    b = [False] * 10 + [True] * 2
    t = mcnemar_exact(a, b)
    assert (t["only_a"], t["only_b"]) == (10, 2)
    assert t["p_value"] == pytest.approx(0.0386, abs=1e-3)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


# ---- truncation (bounds 0..2 read from a bound-3 run) ----

RUN = {"model": "m", "feedback_mode": "specific", "resume_id": "r1", "source": "synthetic", "style": "clean",
       "max_retries": 3,
       "attempts": [{"is_valid": False, "input_tokens": 100, "output_tokens": 50, "latency_s": 1.0, "raw_output": "a"},
                    {"is_valid": False, "input_tokens": 200, "output_tokens": 50, "latency_s": 1.0, "raw_output": "b"},
                    {"is_valid": True, "input_tokens": 300, "output_tokens": 50, "latency_s": 1.0, "raw_output": "c"}]}


@pytest.mark.parametrize("k, success, attempts, tokens, raw", [
    (0, False, 1, 100, "a"), (1, False, 2, 300, "b"), (2, True, 3, 600, "c"), (3, True, 3, 600, "c")])
def test_truncate(k, success, attempts, tokens, raw):
    t = truncate(RUN, k)
    assert (t["success"], t["attempts"], t["input_tokens"], t["final_raw"]) == (success, attempts, tokens, raw)


# ---- runner ----

def test_runner_resumes_and_skips_done(tmp_path):
    rows = load_rows("synthetic")[:3]
    client = simulated_client(rows)
    first = run_benchmark(rows, client, tmp_path, log=lambda *_: None)
    again = run_benchmark(rows, client, tmp_path, log=lambda *_: None)
    assert first["done"] == 6 and again == {"done": 0, "skipped": 6, "errors": 0, "stopped_on_quota": False}
    saved = json.loads(next((tmp_path / "runs").rglob("syn_001.json")).read_text())
    assert saved["style"] == "clean" and saved["max_retries"] == 3


def test_runner_stops_on_quota_without_saving(tmp_path):
    rows = load_rows("synthetic")[:3]
    stats = run_benchmark(rows, CountingClient(error="429 RESOURCE_EXHAUSTED"), tmp_path, log=lambda *_: None)
    assert stats["stopped_on_quota"] and stats["done"] == 0
    assert not list(tmp_path.rglob("*.json"))


# ---- full analysis on a small simulated run ----

def test_analysis_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # MLflow writes artifacts to ./mlruns; keep them out of the repo
    rows = load_rows("synthetic")[:8]
    run_benchmark(rows, simulated_client(rows), tmp_path, log=lambda *_: None)
    result = analysis.analyse(tmp_path / "runs", tmp_path / "out", stamp="TEST",
                              mlflow_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", experiment="test")
    t1 = result["tables"]["exp1_retry_bound"]
    assert set(t1.bound) == {0, 1, 2, 3}
    assert (t1.groupby("feedback").validity.apply(lambda v: v.is_monotonic_increasing)).all()  # more retries never hurts
    assert len(list((tmp_path / "out").glob("*.png"))) == 5
    assert "Exp 2" in (tmp_path / "out" / "summary.md").read_text()

    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == len(t1) + 1
