# SelfHeal-Extract

A schema-validated, self-correcting LLM pipeline for pulling structured JSON out of messy resumes.

Single-pass LLM extraction breaks the schema more often than you'd think. Keys go missing, dates come back as "Aug '21", skills arrive as one comma-separated string and sometimes a company shows up that was never on the resume. In a hiring pipeline these errors are silent and they spread. SelfHeal-Extract validates every output against a strict Pydantic schema, sorts each failure into a taxonomy and feeds the exact errors back to the LLM so it can fix them. Every attempt is logged, which makes the pipeline auditable.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Repo setup, schema, validators, tests | done |
| 2 | LLM client + single-pass extraction | done |
| 3 | Repair loop + logging | done |
| 4 | Synthetic dataset + ground truth | done |
| 5 | Experiments, MLflow, charts | done (needs your real run) |
| 6 | Streamlit app, FastAPI, deployment | done (deploy from your GitHub) |
| 7 | Report | draft done (results pending the benchmark run) |

## Failure taxonomy

| Type | Meaning | Example |
|---|---|---|
| `json_parse_error` | Output isn't a JSON object | truncated output, a list instead of an object |
| `missing_field` | Required key absent or value empty | no `email` key, `name: ""` |
| `type_error` | Wrong type | `skills: "Python, SQL"` |
| `format_error` | Right type, wrong shape | `"Jan 2023"`, bad email, CGPA 84 |
| `logical_error` | Fields contradict each other | end date before start date |
| `hallucination` | Value not found in the source text | company the resume never mentions |
| `extra_field` | Key not in the schema | `linkedin`, `salary` |

## Structure

```
src/          schema.py, validator.py, llm_client.py, prompts.py, extractor.py, repair_loop.py, service.py
api/          FastAPI endpoint (main.py)
app/          Streamlit app (streamlit_app.py)
data/         50 synthetic resumes + ground truth, manifest.csv, generator, validator (see data/README.md)
experiments/  run_benchmark.py, analysis.py, metrics.py, clients.py, config.py
results/      tables and charts
tests/        pytest suite
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # requirements.txt alone is the lean runtime set
cp .env.example .env    # add your API key
pytest                  # runs offline, no API key needed
```

## Try one resume

```bash
python -m src.extractor tests/fixtures/sample_resume.pdf
python -m src.extractor my_resume.pdf --provider groq
```

It prints the model, latency and token counts, then either the validated JSON or the list of issues plus the raw output.

## Run with self-repair

```bash
python -m src.repair_loop tests/fixtures/sample_resume.pdf --max-retries 3
python -m src.repair_loop my_resume.pdf --feedback blind    # ablation: no error details
```

It prints an attempt-by-attempt timeline (errors found, what got fixed, what was newly broken) and appends the full run to `logs/runs.jsonl`.

## Benchmark

```bash
# 1. check the pipeline end to end without an API key (fake LLM, output stamped DRY RUN)
python -m experiments.run_benchmark --dry-run
python -m experiments.analysis --dry-run

# 2. sanity check on 3 real resumes, then the full run
python -m experiments.run_benchmark --limit 3
python -m experiments.run_benchmark --rpm 8

# 3. tables, charts and MLflow entries
python -m experiments.analysis
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The runner is resumable. When the free-tier quota runs out it stops and saves progress, so you just rerun the same command later. Every LLM call is cached in `results/cache/`, so reruns cost nothing. Only `max_retries=3` is run; bounds 0 to 2 are read off the first attempts of the same run, which is exact because the loop never looks ahead.

Outputs go to `results/`: one CSV per experiment, five PNG charts and `summary.md`.

## Web app and API

```bash
streamlit run app/streamlit_app.py      # http://localhost:8501
uvicorn api.main:app --reload           # http://127.0.0.1:8000/docs
```

Both call the same `src/service.py`, so they can't behave differently.

| Endpoint | What it does |
|---|---|
| `GET /health` | liveness check and configured provider |
| `GET /schema` | the JSON Schema outputs are validated against |
| `POST /extract` | multipart upload (PDF or .txt) plus `max_retries`, `feedback`, `check_grounding` and `include_raw` |
| `POST /extract/text` | the same, with plain text in a JSON body |

The response is the full run: `success`, the validated `resume` and every attempt with its issues, fixes, latency and tokens. Status codes: 415 or 422 for bad input, 502 if the LLM provider fails mid-run and 503 if no API key is configured.

```bash
curl -F "file=@data/raw/syn_015.pdf" -F "max_retries=3" http://127.0.0.1:8000/extract
```

## Deployment

**Streamlit Community Cloud (the app)**
1. Push the repo to GitHub. Check that `.env` and `.streamlit/secrets.toml` aren't committed.
2. On share.streamlit.io choose *Create app*, pick the repo, set the main file to `app/streamlit_app.py` and pick Python 3.12 under advanced settings.
3. Paste the contents of `.streamlit/secrets.toml.example` with your real key into *Secrets*.
4. Commit the files in `results/` so the Benchmark tab has data to show.

When the app uses its own key, each browser session is capped at 10 runs, so one visitor can't drain the free quota. Visitors can paste their own key in the sidebar. That key is used only for their session and is never written to the server's environment.

**FastAPI (the endpoint)**
The `Dockerfile` builds the API alone. Any free container host that accepts a Dockerfile works, for example a Hugging Face Docker Space or Render's free web service. Check their current free-tier terms. Set `GEMINI_API_KEY` (and optionally `LLM_PROVIDER` and `LLM_MODEL`) as environment variables on the host.

```bash
docker build -t selfheal-extract-api .
docker run -p 8000:8000 --env-file .env selfheal-extract-api
```

## Switching providers

Set `LLM_PROVIDER` (gemini, groq, mistral or openai) and the matching API key in `.env`. `LLM_MODEL` is optional. Each provider has a default in `src/llm_client.py`. Gemini's free tier is the default because the project budget is zero.
