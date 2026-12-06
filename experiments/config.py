"""Settings shared by the benchmark runner and the analysis."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

FEEDBACK_MODES = ["specific", "blind"]
MAX_RETRIES = 3                 # we only RUN bound 3; bounds 0-2 are read off its prefix (see analysis.truncate)
RETRY_BOUNDS = [0, 1, 2, 3]

# Paid-tier USD per 1M tokens (input, output). The free tier really costs $0;
# these turn token counts into "what this would cost at scale".
# Gemini 2.5 Flash: Google Cloud Vertex AI pricing page, checked Nov 2026. Verify before the report.
PRICE_PER_1M = {
    "gemini/gemini-2.5-flash": (0.30, 2.50),
}

# Field-scoring thresholds (rapidfuzz scores, 0-100)
FUZZY_THRESHOLD = 90            # names, companies, titles: small spelling/format drift allowed
DESCRIPTION_THRESHOLD = 70      # descriptions: the LLM may reword, so a looser bar
ITEM_MATCH_THRESHOLD = 60       # pairing predicted list items with ground-truth items
