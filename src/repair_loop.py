"""
The self-healing part: extract -> validate -> if invalid, send the errors back -> retry.

The loop is a plain for-loop on purpose. LangChain gives us the message types
and the model call. The control flow stays visible so you can trace any run
line by line.

Conversation for a run that needs one repair:
    [System: rules + JSON shape]
    [Human : resume text]
    [AI    : attempt 1 output]          <- invalid
    [Human : "these problems: ..."]     <- repair feedback
    [AI    : attempt 2 output]          <- valid, stop

max_retries = how many REPAIRS are allowed after the first attempt.
So max_retries=3 means up to 4 LLM calls in total, and max_retries=0 is single pass.

Run from the repo root:
    python -m src.repair_loop tests/fixtures/sample_resume.pdf --max-retries 3
    python -m src.repair_loop resume.pdf --feedback blind
"""

import argparse
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

from langchain_core.messages import AIMessage

from src.prompts import build_extraction_messages, build_repair_feedback
from src.schema import Resume
from src.validator import Issue, format_issues_for_llm, validate_output

DEFAULT_MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
DEFAULT_LOG_PATH = Path("logs/runs.jsonl")


class FeedbackMode(str, Enum):
    SPECIFIC = "specific"   # send the exact validation errors
    BLIND = "blind"         # only say "invalid, try again"


@dataclass
class AttemptLog:
    attempt: int                 # 1-based
    raw_output: str
    is_valid: bool
    issues: list[Issue]
    error_counts: dict[str, int]
    latency_s: float
    input_tokens: int
    output_tokens: int
    fixed: list[str] = field(default_factory=list)       # issues gone since the previous attempt
    introduced: list[str] = field(default_factory=list)  # issues that are new in this attempt


@dataclass
class RunResult:
    run_id: str
    timestamp: str
    model: str
    feedback_mode: str
    max_retries: int
    attempts: list[AttemptLog]
    success: bool
    resume: Optional[Resume]
    error: Optional[str] = None  # set if the LLM call itself crashed

    # ---- summary numbers the experiments will use ----
    @property
    def n_attempts(self) -> int:
        return len(self.attempts)

    @property
    def first_attempt_valid(self) -> bool:
        return bool(self.attempts) and self.attempts[0].is_valid

    @property
    def total_latency_s(self) -> float:
        return round(sum(a.latency_s for a in self.attempts), 3)

    @property
    def total_input_tokens(self) -> int:
        return sum(a.input_tokens for a in self.attempts)

    @property
    def total_output_tokens(self) -> int:
        return sum(a.output_tokens for a in self.attempts)

    @property
    def initial_error_counts(self) -> dict[str, int]:
        return self.attempts[0].error_counts if self.attempts else {}

    @property
    def final_error_counts(self) -> dict[str, int]:
        return self.attempts[-1].error_counts if self.attempts else {}

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "model": self.model,
            "feedback_mode": self.feedback_mode,
            "max_retries": self.max_retries,
            "success": self.success,
            "error": self.error,
            "n_attempts": self.n_attempts,
            "first_attempt_valid": self.first_attempt_valid,
            "total_latency_s": self.total_latency_s,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "initial_error_counts": self.initial_error_counts,
            "final_error_counts": self.final_error_counts,
            "attempts": [
                {
                    "attempt": a.attempt,
                    "is_valid": a.is_valid,
                    "error_counts": a.error_counts,
                    "issues": [
                        {"type": i.type.value, "loc": i.loc, "message": i.message, "value": i.value}
                        for i in a.issues
                    ],
                    "fixed": a.fixed,
                    "introduced": a.introduced,
                    "latency_s": a.latency_s,
                    "input_tokens": a.input_tokens,
                    "output_tokens": a.output_tokens,
                    "raw_output": a.raw_output,
                }
                for a in self.attempts
            ],
            "resume": self.resume.model_dump() if self.resume else None,
        }


def _issue_key(issue: Issue) -> str:
    """Identity of an issue across attempts, e.g. 'format_error @ education[0].end_date'."""
    return f"{issue.type.value} @ {issue.loc}"


def diff_issues(previous: list[Issue], current: list[Issue]) -> tuple[list[str], list[str]]:
    """(fixed, introduced). Fixed = was there before, gone now. Introduced = new this attempt."""
    before = {_issue_key(i) for i in previous}
    after = {_issue_key(i) for i in current}
    return sorted(before - after), sorted(after - before)


def run_with_repair(
    resume_text: str,
    client,
    max_retries: int = DEFAULT_MAX_RETRIES,
    feedback_mode: FeedbackMode = FeedbackMode.SPECIFIC,
    check_grounding: bool = True,
) -> RunResult:
    """
    client is anything with .invoke(messages) -> LLMResponse and .model_name
    (the real LLMClient, or a scripted fake in tests).
    """
    if max_retries < 0:
        raise ValueError("max_retries must be 0 or more")
    feedback_mode = FeedbackMode(feedback_mode)

    messages = build_extraction_messages(resume_text)
    attempts: list[AttemptLog] = []
    previous_issues: list[Issue] = []
    resume, error = None, None

    for attempt_no in range(1, max_retries + 2):   # first try + max_retries repairs
        try:
            response = client.invoke(messages)
        except Exception as exc:  # network / quota failure after the client's own retries
            error = f"{type(exc).__name__}: {exc}"
            break

        validation = validate_output(response.text, source_text=resume_text, check_grounding=check_grounding)
        fixed, introduced = diff_issues(previous_issues, validation.issues) if attempt_no > 1 else ([], [])

        attempts.append(
            AttemptLog(
                attempt=attempt_no,
                raw_output=response.text,
                is_valid=validation.is_valid,
                issues=validation.issues,
                error_counts=validation.counts(),
                latency_s=response.latency_s,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                fixed=fixed,
                introduced=introduced,
            )
        )

        if validation.is_valid:
            resume = validation.resume
            break

        # Not valid: add the model's own answer and our feedback to the conversation, then go round again.
        # (On the last allowed attempt these lines run too, but the loop ends, so nothing is sent.)
        feedback = build_repair_feedback(
            format_issues_for_llm(validation.issues), specific=feedback_mode == FeedbackMode.SPECIFIC
        )
        messages = messages + [AIMessage(content=response.text), feedback]
        previous_issues = validation.issues

    return RunResult(
        run_id=uuid.uuid4().hex[:8],
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model=getattr(client, "model_name", "unknown"),
        feedback_mode=feedback_mode.value,
        max_retries=max_retries,
        attempts=attempts,
        success=resume is not None,
        resume=resume,
        error=error,
    )


def save_run(result: RunResult, path: Path = DEFAULT_LOG_PATH, **extra) -> None:
    """
    Append one run as one line of JSON (JSONL). Easy to grep, easy to load
    with pandas.read_json(path, lines=True). extra = tags like resume_id.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**extra, **result.to_dict()}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_timeline(result: RunResult) -> None:
    print(f"run {result.run_id} | {result.model} | feedback={result.feedback_mode} | max_retries={result.max_retries}")
    for a in result.attempts:
        status = "VALID" if a.is_valid else f"INVALID {a.error_counts}"
        print(f"\nAttempt {a.attempt}: {status}  ({a.latency_s}s, {a.input_tokens}+{a.output_tokens} tokens)")
        for key in a.fixed:
            print(f"  fixed      {key}")
        for key in a.introduced:
            print(f"  new        {key}")
        if not a.is_valid:
            print("  " + format_issues_for_llm(a.issues).replace("\n", "\n  "))
    print(f"\nResult: {'SUCCESS' if result.success else 'FAILED'} after {result.n_attempts} attempt(s)")
    if result.error:
        print(f"LLM error: {result.error}")


def main() -> None:
    from src.extractor import load_resume_text
    from src.llm_client import LLMClient

    parser = argparse.ArgumentParser(description="Extraction with self-repair")
    parser.add_argument("path")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--feedback", choices=[m.value for m in FeedbackMode], default="specific")
    parser.add_argument("--no-grounding", action="store_true")
    parser.add_argument("--log", default=str(DEFAULT_LOG_PATH))
    args = parser.parse_args()

    text = load_resume_text(args.path)
    client = LLMClient.from_env(args.provider, args.model)
    result = run_with_repair(text, client, args.max_retries, FeedbackMode(args.feedback), not args.no_grounding)
    print_timeline(result)
    if result.success:
        print(json.dumps(result.resume.model_dump(), indent=2, ensure_ascii=False))
    save_run(result, Path(args.log), source_file=args.path)
    print(f"\nLogged to {args.log}")


if __name__ == "__main__":
    main()
