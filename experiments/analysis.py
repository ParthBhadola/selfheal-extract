"""
Turns saved runs into the report's tables, charts and MLflow entries.

    python -m experiments.analysis              # real runs in results/runs
    python -m experiments.analysis --dry-run    # simulated runs in results/dry_run/runs

Statistics used (keep these straight for the viva):
- Wilson 95% interval for every validity rate. With n=50 the interval is about +/-11 points,
  so small differences between settings are NOT real by themselves.
- Exact McNemar test for paired comparisons (same resumes, two settings).
  It only looks at discordant resumes: b = fixed by A only, c = fixed by B only.
  Paired testing is far more sensitive than comparing two independent rates.
"""

import argparse
import json
from collections import Counter
from math import comb, sqrt
from pathlib import Path

import pandas as pd

from experiments.config import DATA_DIR, PRICE_PER_1M, RESULTS_DIR, RETRY_BOUNDS
from experiments.metrics import score_resume
from src.validator import FailureType, parse_json

FAILURE_ORDER = [t.value for t in FailureType]

# ---------------- statistics ----------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Two-sided exact McNemar on paired booleans."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return {"only_a": only_a, "only_b": only_b, "p_value": min(1.0, 2 * tail)}


# ---------------- loading & truncation ----------------

def load_runs(runs_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(runs_dir).glob("*/*/*.json"))]


def truncate(run: dict, k: int) -> dict:
    """
    What this run would have looked like with max_retries = k.
    Exact because attempt i only depends on attempts before it.
    """
    attempts = run["attempts"][: k + 1]
    tok_in = sum(a["input_tokens"] for a in attempts)
    tok_out = sum(a["output_tokens"] for a in attempts)
    price = PRICE_PER_1M.get(run["model"])
    return {
        "model": run["model"], "feedback": run["feedback_mode"], "resume_id": run["resume_id"],
        "source": run["source"], "style": run["style"], "bound": k,
        "success": attempts[-1]["is_valid"],
        "attempts": len(attempts),
        "latency_s": sum(a["latency_s"] for a in attempts),
        "input_tokens": tok_in, "output_tokens": tok_out,
        "cost_usd": (tok_in * price[0] + tok_out * price[1]) / 1e6 if price else float("nan"),
        "final_raw": attempts[-1]["raw_output"],
    }


def runs_frame(runs: list[dict], bounds=RETRY_BOUNDS) -> pd.DataFrame:
    max_bound = min(r["max_retries"] for r in runs)
    return pd.DataFrame([truncate(r, k) for r in runs for k in bounds if k <= max_bound])


def load_ground_truth() -> dict:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (DATA_DIR / "ground_truth").glob("*.json")}


# ---------------- experiment tables ----------------

def exp1_retry_bound(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, fb, k), g in df.groupby(["model", "feedback", "bound"]):
        lo, hi = wilson(int(g.success.sum()), len(g))
        rows.append({"model": model, "feedback": fb, "bound": k, "n": len(g),
                     "validity": g.success.mean(), "ci_low": lo, "ci_high": hi,
                     "avg_attempts": g.attempts.mean(), "avg_latency_s": g.latency_s.mean(),
                     "avg_input_tokens": g.input_tokens.mean(), "avg_output_tokens": g.output_tokens.mean(),
                     "avg_cost_usd": g.cost_usd.mean()})
    out = pd.DataFrame(rows)
    # paired test: does bound k beat bound k-1 on the same resumes?
    out["p_vs_prev_bound"] = float("nan")
    for (model, fb), g in df.groupby(["model", "feedback"]):
        pivot = g.pivot(index="resume_id", columns="bound", values="success")
        for k in pivot.columns[1:]:
            p = mcnemar_exact(pivot[k].tolist(), pivot[k - 1].tolist())["p_value"]
            out.loc[(out.model == model) & (out.feedback == fb) & (out.bound == k), "p_vs_prev_bound"] = p
    return out


def exp2_feedback_ablation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, k), g in df.groupby(["model", "bound"]):
        pivot = g.pivot(index="resume_id", columns="feedback", values="success").dropna()
        if not {"specific", "blind"} <= set(pivot.columns):
            continue
        t = mcnemar_exact(pivot["specific"].astype(bool).tolist(), pivot["blind"].astype(bool).tolist())
        rows.append({"model": model, "bound": k, "n_paired": len(pivot),
                     "validity_specific": pivot["specific"].mean(), "validity_blind": pivot["blind"].mean(),
                     "fixed_only_by_specific": t["only_a"], "fixed_only_by_blind": t["only_b"],
                     "p_value": t["p_value"]})
    return pd.DataFrame(rows)


def field_scores(df: pd.DataFrame, gts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the final output at each bound. Unparseable output scores 0 everywhere."""
    field_rows, set_rows = [], []
    for r in df.itertuples():
        pred, _ = parse_json(r.final_raw)
        s = score_resume(gts[r.resume_id], pred)
        base = {"model": r.model, "feedback": r.feedback, "bound": r.bound, "source": r.source, "resume_id": r.resume_id}
        field_rows += [{**base, **f} for f in s["fields"]]
        for name, scores in s["sets"].items():
            set_rows += [{**base, "set": name, "mode": m, **v} for m, v in scores.items()]
    return pd.DataFrame(field_rows), pd.DataFrame(set_rows)


def exp3_field_accuracy(fields: pd.DataFrame, sets: pd.DataFrame, bounds: list[int]) -> pd.DataFrame:
    f = fields[(fields.feedback == "specific") & fields.bound.isin(bounds)]
    acc = f.groupby(["model", "bound", "field"])[["exact", "fuzzy"]].mean().reset_index()
    s = sets[(sets.feedback == "specific") & sets.bound.isin(bounds)]
    f1 = s.pivot_table(index=["model", "bound", "set"], columns="mode", values="f1").reset_index()
    f1 = f1.rename(columns={"set": "field"}).assign(field=lambda x: x.field + " (F1)")
    return pd.concat([acc, f1], ignore_index=True).sort_values(["model", "field", "bound"])


def exp4_failure_distribution(runs: list[dict], max_bound: int) -> pd.DataFrame:
    """Issue counts on the first attempt vs the last attempt allowed (specific feedback)."""
    rows = []
    for model in sorted({r["model"] for r in runs}):
        rs = [r for r in runs if r["model"] == model and r["feedback_mode"] == "specific"]
        before, after = Counter(), Counter()
        res_before, res_after = Counter(), Counter()
        for r in rs:
            first, last = r["attempts"][0], r["attempts"][: max_bound + 1][-1]
            before.update(first["error_counts"])
            after.update(last["error_counts"])
            res_before.update(first["error_counts"].keys())
            res_after.update(last["error_counts"].keys())
        for t in FAILURE_ORDER:
            rows.append({"model": model, "failure_type": t, "issues_before": before[t], "issues_after": after[t],
                         "resumes_before": res_before[t], "resumes_after": res_after[t], "n_resumes": len(rs)})
    return pd.DataFrame(rows)


def by_group(df: pd.DataFrame, column: str, bounds: list[int]) -> pd.DataFrame:
    g = df[(df.feedback == "specific") & df.bound.isin(bounds)]
    out = g.groupby(["model", column, "bound"]).success.agg(["mean", "count"]).reset_index()
    return out.rename(columns={"mean": "validity", "count": "n"})


# ---------------- charts ----------------

BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1-2 of the validated palette
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _legend(ax, fontsize=9):
    """Legend in one row between the title and the plot, so it never covers data."""
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=fontsize,
              handlelength=1.5, borderaxespad=0.2)


def _style(ax, title: str, ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=26)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path, stamp: str):
    if stamp:
        fig.text(0.01, 0.005, stamp, fontsize=8, color="#c0392b", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if stamp else 0, 1, 1))
    fig.savefig(path, dpi=160)
    import matplotlib.pyplot as plt
    plt.close(fig)


def make_charts(t1, t3, t4, style_t, out: Path, stamp: str = "") -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    paths = []
    colors = {"specific": BLUE, "blind": ORANGE}
    labels = {"specific": "Specific error feedback", "blind": "Blind retry"}

    for model in t1.model.unique():
        m = t1[t1.model == model]
        tag = model.replace("/", "_")

        # 1. validity vs retry bound, with Wilson intervals
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for fb in ("specific", "blind"):
            d = m[m.feedback == fb]
            if d.empty:
                continue
            ax.errorbar(d.bound, d.validity * 100, yerr=[(d.validity - d.ci_low) * 100, (d.ci_high - d.validity) * 100],
                        color=colors[fb], lw=2, marker="o", ms=8, capsize=4, label=labels[fb])
            last = d.iloc[-1]
            ax.annotate(f"{last.validity * 100:.0f}%", (last.bound, last.validity * 100), xytext=(8, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        _style(ax, f"Final validity rate by retry bound ({model})", "Valid outputs (%)")
        ax.set_xlabel("Max retries (repairs after the first attempt)", color=INK_2)
        ax.set_xticks(sorted(m.bound.unique()))
        ax.set_ylim(0, 105)
        _legend(ax)
        p = out / f"exp1_validity_vs_bound_{tag}.png"
        _save(fig, p, stamp)
        paths.append(p)

        # 2. what retries cost: small multiples, one measure per panel (no dual axis)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        for ax, (col, title) in zip(axes, [("avg_attempts", "LLM calls per resume"),
                                           ("avg_latency_s", "Latency per resume (s)"),
                                           ("avg_input_tokens", "Input tokens per resume")]):
            for fb in ("specific", "blind"):
                d = m[m.feedback == fb]
                if not d.empty:
                    ax.plot(d.bound, d[col], color=colors[fb], lw=2, marker="o", ms=8, label=labels[fb])
            _style(ax, title)
            ax.set_xticks(sorted(m.bound.unique()))
            ax.set_xlabel("Max retries", color=INK_2)
        _legend(axes[0], 8)
        p = out / f"exp1_cost_vs_bound_{tag}.png"
        _save(fig, p, stamp)
        paths.append(p)

        # 3. failure types before vs after repair
        d4 = t4[t4.model == model]
        fig, ax = plt.subplots(figsize=(7.5, 4))
        y = np.arange(len(d4))
        h = 0.38
        ax.barh(y - h / 2, d4.issues_before, h, color=BLUE, label="First attempt", edgecolor="white", linewidth=2)
        ax.barh(y + h / 2, d4.issues_after, h, color=ORANGE, label="After repair (max bound)", edgecolor="white", linewidth=2)
        for yi, (b, a) in enumerate(zip(d4.issues_before, d4.issues_after)):
            ax.text(b + 0.3, yi - h / 2, str(b), va="center", fontsize=8, color=INK)
            ax.text(a + 0.3, yi + h / 2, str(a), va="center", fontsize=8, color=INK)
        ax.set_yticks(y, d4.failure_type)
        ax.invert_yaxis()
        _style(ax, f"Failure types before and after repair ({model})")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel("Issues across all resumes", color=INK_2)
        _legend(ax)
        p = out / f"exp4_failure_types_{tag}.png"
        _save(fig, p, stamp)
        paths.append(p)

        # 4. field accuracy (fuzzy) at bound 0 vs max bound
        d3 = t3[t3.model == model]
        bounds = sorted(d3.bound.unique())
        lo_b, hi_b = bounds[0], bounds[-1]
        pivot = d3.pivot_table(index="field", columns="bound", values="fuzzy").sort_values(lo_b)
        fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(pivot) + 1.4))
        y = np.arange(len(pivot))
        ax.barh(y - h / 2, pivot[lo_b] * 100, h, color=BLUE, label=f"Single pass (bound {lo_b})", edgecolor="white", linewidth=2)
        ax.barh(y + h / 2, pivot[hi_b] * 100, h, color=ORANGE, label=f"With repair (bound {hi_b})", edgecolor="white", linewidth=2)
        ax.set_yticks(y, pivot.index, fontsize=8)
        ax.invert_yaxis()
        _style(ax, f"Field-level accuracy, fuzzy match ({model})")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Accuracy (%)", color=INK_2)
        _legend(ax, 8)
        p = out / f"exp3_field_accuracy_{tag}.png"
        _save(fig, p, stamp)
        paths.append(p)

        # 5. validity by resume style
        ds = style_t[style_t.model == model]
        sb = sorted(ds.bound.unique())
        pv = ds.pivot_table(index="style", columns="bound", values="validity").sort_values(sb[0])
        fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(pv) + 1.4))
        y = np.arange(len(pv))
        ax.barh(y - h / 2, pv[sb[0]] * 100, h, color=BLUE, label=f"Single pass (bound {sb[0]})", edgecolor="white", linewidth=2)
        ax.barh(y + h / 2, pv[sb[-1]] * 100, h, color=ORANGE, label=f"With repair (bound {sb[-1]})", edgecolor="white", linewidth=2)
        ax.set_yticks(y, pv.index, fontsize=9)
        ax.invert_yaxis()
        _style(ax, f"Validity by resume style, n=5 per style ({model})")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Valid outputs (%)", color=INK_2)
        _legend(ax, 8)
        p = out / f"validity_by_style_{tag}.png"
        _save(fig, p, stamp)
        paths.append(p)
    return paths


# ---------------- markdown summary ----------------

def md_table(df: pd.DataFrame, pct=(), dec=()) -> str:
    def fmt(col, v):
        if isinstance(v, float) and pd.isna(v):
            return "–"
        if col in pct:
            return f"{v * 100:.1f}%"
        if col in dec or isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1 else f"{v:.2f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(c, v) for c, v in zip(df.columns, row)) + " |" for row in df.itertuples(index=False))


# ---------------- MLflow ----------------

def log_mlflow(t1: pd.DataFrame, t3: pd.DataFrame, files: list[Path], experiment: str, tracking_uri: str):
    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    for r in t1.itertuples():
        with mlflow.start_run(run_name=f"{r.model}|{r.feedback}|bound={r.bound}"):
            mlflow.log_params({"model": r.model, "feedback": r.feedback, "max_retries": r.bound, "n_resumes": r.n})
            metrics = {"validity": r.validity, "validity_ci_low": r.ci_low, "validity_ci_high": r.ci_high,
                       "avg_attempts": r.avg_attempts, "avg_latency_s": r.avg_latency_s,
                       "avg_input_tokens": r.avg_input_tokens, "avg_output_tokens": r.avg_output_tokens}
            if not pd.isna(r.avg_cost_usd):
                metrics["avg_cost_usd"] = r.avg_cost_usd
            if r.feedback == "specific":
                acc = t3[(t3.model == r.model) & (t3.bound == r.bound)]
                if not acc.empty:
                    metrics["mean_field_accuracy_fuzzy"] = acc.fuzzy.mean()
                    metrics["mean_field_accuracy_exact"] = acc.exact.mean()
            mlflow.log_metrics(metrics)
    with mlflow.start_run(run_name="summary_artifacts"):
        for f in files:
            mlflow.log_artifact(str(f))


# ---------------- main ----------------

def analyse(runs_dir: Path, out_dir: Path, stamp: str = "", mlflow_uri=None, experiment="selfheal-extract") -> dict:
    runs = load_runs(runs_dir)
    if not runs:
        raise SystemExit(f"No runs found in {runs_dir}. Run experiments.run_benchmark first.")
    df = runs_frame(runs)
    bounds = sorted(df.bound.unique())
    edge_bounds = [bounds[0], bounds[-1]]
    gts = load_ground_truth()
    fields, sets = field_scores(df, gts)

    t1 = exp1_retry_bound(df)
    t2 = exp2_feedback_ablation(df)
    t3 = exp3_field_accuracy(fields, sets, edge_bounds)
    t4 = exp4_failure_distribution(runs, bounds[-1])
    t_style = by_group(df, "style", edge_bounds)
    t_source = by_group(df, "source", edge_bounds)

    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"exp1_retry_bound": t1, "exp2_feedback_ablation": t2, "exp3_field_accuracy": t3,
              "exp4_failure_distribution": t4, "validity_by_style": t_style, "validity_by_source": t_source}
    files = []
    for name, t in tables.items():
        path = out_dir / f"{name}.csv"
        t.to_csv(path, index=False)
        files.append(path)
    files += make_charts(t1, t3, t4, t_style, out_dir, stamp)

    summary = [f"# Benchmark summary\n", f"> {stamp}\n" if stamp else "",
               f"Runs: {len(runs)} | models: {', '.join(sorted(df.model.unique()))} | bounds: {bounds}\n",
               "## Exp 1: retry bound\n",
               md_table(t1[["model", "feedback", "bound", "n", "validity", "ci_low", "ci_high", "avg_attempts",
                            "avg_latency_s", "avg_input_tokens", "avg_cost_usd", "p_vs_prev_bound"]],
                        pct=("validity", "ci_low", "ci_high")),
               "\n\n## Exp 2: specific vs blind feedback (paired McNemar)\n",
               md_table(t2, pct=("validity_specific", "validity_blind")) if not t2.empty else "Only one feedback mode run.",
               "\n\n## Exp 3: field accuracy (specific feedback)\n",
               md_table(t3, pct=("exact", "fuzzy")),
               "\n\n## Exp 4: failure types, first attempt vs after repair\n", md_table(t4),
               "\n\n## Validity by source\n", md_table(t_source, pct=("validity",)), "\n"]
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    files.append(summary_path)

    if mlflow_uri:
        log_mlflow(t1, t3, files, experiment, mlflow_uri)
    return {"tables": tables, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse benchmark runs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    base = RESULTS_DIR / "dry_run" if args.dry_run else RESULTS_DIR
    stamp = "DRY RUN: simulated LLM, pipeline check only. Not real results." if args.dry_run else ""
    uri = None if args.no_mlflow else f"sqlite:///{(RESULTS_DIR.parent / 'mlflow.db').as_posix()}"
    name = "selfheal-extract-dryrun" if args.dry_run else "selfheal-extract"
    result = analyse(base / "runs", base, stamp, uri, name)
    print("\n".join(str(f) for f in result["files"]))
    if uri:
        print(f"\nMLflow: mlflow ui --backend-store-uri {uri}")


if __name__ == "__main__":
    main()
