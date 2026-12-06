"""
Runs the repair loop over the dataset and saves one JSON file per run:
    results/runs/<model>/<feedback_mode>/<resume_id>.json

Key ideas:
- RESUMABLE. A run whose file already exists is skipped. When the free-tier quota
  runs out we stop cleanly. Run the same command tomorrow and it carries on.
- Runs that crashed (API error) are NOT saved, so they get retried next time.
- Only max_retries=3 is run. Bounds 0, 1 and 2 are read off its first attempts
  later (analysis.truncate). That is exact, not an approximation: the loop's
  decision at attempt i depends only on attempts before i.

Examples (from the repo root):
    python -m experiments.run_benchmark --dry-run                  # no API key, fake LLM
    python -m experiments.run_benchmark --limit 3                  # 3 real resumes, sanity check
    python -m experiments.run_benchmark --rpm 8                    # full run on Gemini free tier
    python -m experiments.run_benchmark --provider groq --rpm 25   # second model (Experiment 5)
"""

import argparse
import csv
import json
import re
from pathlib import Path

from experiments.clients import CachedClient, SimulatedClient, ThrottledClient
from experiments.config import DATA_DIR, FEEDBACK_MODES, MAX_RETRIES, RESULTS_DIR
from src.extractor import load_resume_text
from src.repair_loop import FeedbackMode, run_with_repair

QUOTA_MARKERS = ("429", "RESOURCE_EXHAUSTED", "quota", "rate limit", "Rate limit")


def load_rows(source: str = "all") -> list[dict]:
    with (DATA_DIR / "manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows if source == "all" else [r for r in rows if r["source"] == source]


def safe_name(model: str) -> str:
    return re.sub(r"[^\w.-]+", "_", model)


def run_path(out_dir: Path, model: str, mode: str, resume_id: str) -> Path:
    return Path(out_dir) / "runs" / safe_name(model) / mode / f"{resume_id}.json"


def is_quota_error(error: str) -> bool:
    return any(marker in error for marker in QUOTA_MARKERS)


def run_benchmark(rows, client, out_dir, feedback_modes=FEEDBACK_MODES, max_retries=MAX_RETRIES,
                  check_grounding=True, log=print) -> dict:
    stats = {"done": 0, "skipped": 0, "errors": 0, "stopped_on_quota": False}
    total = len(rows) * len(feedback_modes)
    for row in rows:
        text = None
        for mode in feedback_modes:
            path = run_path(out_dir, client.model_name, mode, row["id"])
            if path.exists():
                stats["skipped"] += 1
                continue
            text = text or load_resume_text(DATA_DIR / row["file"])
            result = run_with_repair(text, client, max_retries, FeedbackMode(mode), check_grounding)

            if result.error:
                stats["errors"] += 1
                log(f"  ! {row['id']} [{mode}] {result.error[:120]}")
                if is_quota_error(result.error):
                    stats["stopped_on_quota"] = True
                    log("Quota/rate limit hit. Progress is saved. Run the same command later to continue.")
                    return stats
                continue

            record = {"resume_id": row["id"], "source": row["source"], "style": row["style"], **result.to_dict()}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            stats["done"] += 1
            n = stats["done"] + stats["skipped"]
            log(f"[{n}/{total}] {row['id']} {mode:8s} {'OK ' if result.success else 'FAIL'} "
                f"attempts={result.n_attempts} {result.final_error_counts or ''}")
    return stats


def simulated_client(rows) -> SimulatedClient:
    cases = {}
    for row in rows:
        text = load_resume_text(DATA_DIR / row["file"])
        gt = json.loads((DATA_DIR / "ground_truth" / f"{row['id']}.json").read_text(encoding="utf-8"))
        cases[text] = (gt, row["style"])
    return SimulatedClient(cases)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SelfHeal-Extract benchmark")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--modes", default=",".join(FEEDBACK_MODES), help="comma list: specific,blind")
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--source", choices=["all", "synthetic", "real"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="only the first N resumes")
    parser.add_argument("--rpm", type=float, default=8, help="max requests per minute (free tiers are low)")
    parser.add_argument("--no-grounding", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="fake LLM, writes to results/dry_run/")
    args = parser.parse_args()

    rows = load_rows(args.source)[: args.limit]
    modes = [m.strip() for m in args.modes.split(",")]

    if args.dry_run:
        out_dir = RESULTS_DIR / "dry_run"
        client = simulated_client(rows)
        print("DRY RUN: simulated LLM. These numbers are NOT results.")
    else:
        from src.llm_client import LLMClient
        out_dir = RESULTS_DIR
        base = LLMClient.from_env(args.provider, args.model)
        client = CachedClient(ThrottledClient(base, args.rpm), RESULTS_DIR / "cache" / "llm_cache.sqlite")

    print(f"Model {client.model_name} | {len(rows)} resumes x {modes} | max_retries={args.max_retries}")
    stats = run_benchmark(rows, client, out_dir, modes, args.max_retries, not args.no_grounding)
    if isinstance(client, CachedClient):
        stats["cache_hits"], stats["api_calls"] = client.hits, client.misses
    print(stats)


if __name__ == "__main__":
    main()
