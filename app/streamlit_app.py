"""
SelfHeal-Extract demo app.

    streamlit run app/streamlit_app.py

Tabs:
  Extract    upload a resume (or pick a sample) -> final JSON + attempt-by-attempt timeline
  Benchmark  tables and charts produced by experiments/analysis.py (real runs only)
  About      how the pipeline works, failure taxonomy

API keys, in order of preference:
  1. the key a visitor pastes in the sidebar (passed straight to the client, never stored globally)
  2. Streamlit secrets (on Streamlit Community Cloud) or .env (locally)
When the server's own key is used, each browser session gets a capped number of runs
so one visitor can't drain the free-tier quota.
"""

import csv
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # Streamlit puts app/ on the path, our code lives one level up

from src.extractor import load_resume_text  # noqa: E402
from src.llm_client import API_KEY_ENV, DEFAULT_MODELS, LLMClient  # noqa: E402
from src.service import MAX_RETRIES_ALLOWED, InputError, extract_text, run_extraction  # noqa: E402
from src.validator import FailureType  # noqa: E402

RESULTS = ROOT / "results"
DATA = ROOT / "data"
SERVER_KEY_RUN_LIMIT = 10

# Streamlit Cloud secrets -> environment, so LLMClient.from_env finds them. These are the
# server's own settings (same for every visitor), so copying them into os.environ is safe.
try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:  # no secrets file locally: .env is used instead
    pass

st.set_page_config(page_title="SelfHeal-Extract", page_icon="🩹", layout="wide")


# ---------------- helpers ----------------

@st.cache_resource(show_spinner=False)
def get_client(provider: str, model: str, api_key: str):
    return LLMClient.from_env(provider, model or None, api_key=api_key or None)


@st.cache_data(show_spinner=False)
def load_samples() -> list[dict]:
    manifest = DATA / "manifest.csv"
    if not manifest.exists():
        return []
    with manifest.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render_timeline(result) -> None:
    for a in result.attempts:
        icon = "✅" if a.is_valid else "❌"
        label = "valid" if a.is_valid else f"{len(a.issues)} issue(s)"
        with st.container(border=True):
            st.markdown(f"**{icon} Attempt {a.attempt}: {label}**  "
                        f"<span style='color:#666'>· {a.latency_s:.2f}s · {a.input_tokens}+{a.output_tokens} tokens</span>",
                        unsafe_allow_html=True)
            if a.fixed:
                st.markdown("Fixed since last attempt: " + ", ".join(f"`{k}`" for k in a.fixed))
            if a.introduced:
                st.markdown("Newly broken: " + ", ".join(f"`{k}`" for k in a.introduced))
            for i in a.issues:
                got = "" if i.value is None else f" (got `{str(i.value)[:60]}`)"
                st.markdown(f"- `{i.type.value}` **{i.loc}**: {i.message}{got}")
            with st.expander("Raw model output"):
                st.code(a.raw_output, language="json")


# ---------------- sidebar ----------------

with st.sidebar:
    st.header("Settings")
    # Start on whatever .env / Streamlit secrets configure, not always the first provider in the list
    providers = list(DEFAULT_MODELS)
    env_provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    provider = st.selectbox("Provider", providers,
                            index=providers.index(env_provider) if env_provider in providers else 0)
    env_model = os.getenv("LLM_MODEL", "") if provider == env_provider else ""
    model = st.text_input("Model", value=env_model, placeholder=DEFAULT_MODELS[provider],
                          key=f"model_{provider}")   # per-provider key: switching provider clears a stale model name
    user_key = st.text_input(f"Your {API_KEY_ENV[provider]} (optional)", type="password",
                             help="Used only for your session. Leave blank to use the app's key.")
    max_retries = st.slider("Max retries (repairs)", 0, MAX_RETRIES_ALLOWED, 3,
                            help="0 = single pass. 3 = up to 4 LLM calls.")
    feedback = st.radio("Repair feedback", ["specific", "blind"],
                        help="specific: send the exact validation errors. blind: only say 'invalid'.")
    check_grounding = st.checkbox("Hallucination check", value=True,
                                  help="Flag values that don't appear in the resume text")

st.title("SelfHeal-Extract")
st.caption("Schema-validated, self-correcting resume extraction. Every attempt is logged and auditable.")

tab_extract, tab_bench, tab_about = st.tabs(["Extract", "Benchmark", "About"])

# ---------------- Extract tab ----------------

with tab_extract:
    source = st.radio("Input", ["Upload a resume", "Use a sample from the dataset"], horizontal=True)
    text, source_name = None, None

    try:
        if source == "Upload a resume":
            upload = st.file_uploader("PDF or .txt, max 5 MB", type=["pdf", "txt"])
            if upload:
                text, source_name = extract_text(upload.getvalue(), upload.name), upload.name
        else:
            samples = load_samples()
            if samples:
                labels = {f"{s['id']} · {s['style']}": s for s in samples}
                choice = st.selectbox("Sample", list(labels))
                row = labels[choice]
                text, source_name = load_resume_text(DATA / row["file"]), row["id"]
            else:
                st.info("No dataset found. Run `python data/generate_synthetic.py`.")
    except InputError as exc:
        st.error(str(exc))

    if text:
        with st.expander(f"Extracted text from {source_name} ({len(text)} characters)"):
            st.text(text)

    using_server_key = not user_key
    runs_used = st.session_state.get("runs_used", 0)
    over_limit = using_server_key and runs_used >= SERVER_KEY_RUN_LIMIT
    if over_limit:
        st.warning(f"This session used its {SERVER_KEY_RUN_LIMIT} free runs on the app's key. "
                   "Paste your own API key in the sidebar to continue.")

    if st.button("Extract", type="primary", disabled=not text or over_limit):
        try:
            client = get_client(provider, model, user_key)
        except RuntimeError as exc:
            st.error(f"{exc} Add it in the sidebar, in .env locally, or in Streamlit secrets when deployed.")
            st.stop()
        with st.spinner("Extracting, validating and repairing..."):
            try:
                result = run_extraction(text, client, max_retries, feedback, check_grounding)
            except InputError as exc:
                st.error(str(exc))
                st.stop()
        if using_server_key:
            st.session_state["runs_used"] = runs_used + 1
        st.session_state["last"] = {"result": result, "source": source_name}

    last = st.session_state.get("last")
    if last:
        result = last["result"]
        if result.error:
            st.error(f"The LLM provider failed mid-run: {result.error}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Result", "Valid" if result.success else "Failed")
        c2.metric("Attempts", result.n_attempts)
        c3.metric("Total latency", f"{result.total_latency_s:.1f}s")
        c4.metric("Tokens (in + out)", f"{result.total_input_tokens + result.total_output_tokens:,}")

        left, right = st.columns([2, 3])
        with left:
            st.subheader("Final JSON")
            if result.success:
                data = result.resume.model_dump()
                st.json(data, expanded=2)
                st.download_button("Download JSON", json.dumps(data, indent=2, ensure_ascii=False),
                                   file_name=f"{last['source']}_extracted.json", mime="application/json")
            else:
                st.warning("No valid output within the retry budget. The last attempt is shown in the timeline. "
                           "Don't trust it downstream.")
            st.download_button("Download full audit log", json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
                               file_name=f"{last['source']}_audit_log.json", mime="application/json")
        with right:
            st.subheader("Attempt timeline")
            render_timeline(result)

# ---------------- Benchmark tab ----------------

with tab_bench:
    exp1 = RESULTS / "exp1_retry_bound.csv"
    if not exp1.exists():
        st.info("No benchmark results yet. Run `python -m experiments.run_benchmark` and then "
                "`python -m experiments.analysis`. Dry-run output is never shown here.")
    else:
        t1 = pd.read_csv(exp1)
        st.subheader("Headline: specific feedback, single pass vs full repair")
        for model_name, g in t1[t1.feedback == "specific"].groupby("model"):
            g = g.sort_values("bound")
            first, last_row = g.iloc[0], g.iloc[-1]
            cols = st.columns(4)
            cols[0].metric(f"{model_name} · validity, bound {int(first.bound)}", f"{first.validity:.0%}")
            cols[1].metric(f"Validity, bound {int(last_row.bound)}", f"{last_row.validity:.0%}",
                           delta=f"{(last_row.validity - first.validity) * 100:+.0f} pts")
            cols[2].metric("Avg LLM calls at max bound", f"{last_row.avg_attempts:.2f}")
            cols[3].metric("95% CI at max bound", f"{last_row.ci_low:.0%} to {last_row.ci_high:.0%}")

        charts = sorted(RESULTS.glob("*.png"))
        for i in range(0, len(charts), 2):
            cols = st.columns(2)
            for col, chart in zip(cols, charts[i:i + 2]):
                col.image(str(chart), use_container_width=True)

        for name, title in [("exp1_retry_bound", "Exp 1: retry bound"), ("exp2_feedback_ablation", "Exp 2: feedback ablation"),
                            ("exp3_field_accuracy", "Exp 3: field accuracy"), ("exp4_failure_distribution", "Exp 4: failure types"),
                            ("validity_by_source", "Synthetic vs real")]:
            path = RESULTS / f"{name}.csv"
            if path.exists():
                with st.expander(title):
                    st.dataframe(pd.read_csv(path), hide_index=True, use_container_width=True)

# ---------------- About tab ----------------

with tab_about:
    st.markdown("""
**Problem.** Single-pass LLM extraction from messy resumes often breaks the schema: missing keys, malformed
dates, wrong types and invented values. In a hiring pipeline those errors are silent and spread downstream.

**Pipeline.**
1. Extract text (pdfplumber for PDFs).
2. The LLM returns JSON for a strict Pydantic v2 schema.
3. Validate: schema, custom checks (YYYY-MM dates, email, phone, CGPA scale, end ≥ start) and a grounding check
   that every name, company and skill actually appears in the resume.
4. If invalid, send the exact errors back to the LLM and retry, up to the retry bound.
5. Log every attempt: raw output, issues, what got fixed, latency and tokens.
""")
    st.markdown("**Failure taxonomy**")
    descriptions = {
        "json_parse_error": "output isn't a JSON object",
        "missing_field": "required key absent or value empty",
        "type_error": "wrong type, e.g. skills as one string",
        "format_error": "bad date, email, phone or CGPA scale",
        "logical_error": "fields contradict, e.g. end before start",
        "hallucination": "value not found in the source text",
        "extra_field": "key that isn't in the schema",
    }
    st.dataframe(pd.DataFrame([{"type": t.value, "meaning": descriptions[t.value]} for t in FailureType]),
                 hide_index=True, use_container_width=True)
    st.caption("API: POST /extract and /extract/text. See the README for the FastAPI endpoint.")
