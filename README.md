# Sentiment Analysis Agent

A Python CLI that classifies customer reviews by sentiment and extracts recurring themes using the Claude API.

## What It Does

Reads a CSV of customer reviews, classifies each one as `positive`, `neutral`, or `negative` via Claude (Haiku 4.5), then makes a second Claude call to identify the top recurring themes across the batch. The result is a single structured JSON report containing per-review sentiments, a summary count, and the theme list with example quotes and per-theme review IDs. Designed for batches of up to ~100 reviews per run (hard-capped at 200).

## Architecture

Single file, `sentiment.py`. Sequential execution, no async. Two Claude API passes:

1. **Pass 1 — Classification.** Reviews are split into small batches (default 15). For each batch one Claude call is made using forced tool use (`record_classifications`) so the response is strictly typed JSON. The system prompt is cached (`cache_control: ephemeral`) so subsequent batches in the same run get a cache hit.
2. **Pass 2 — Theme extraction.** One Claude call over all reviews + their sentiment labels, again with forced tool use (`record_themes`). Returns the top N themes with `name`, `description`, `sentiment_skew`, `review_ids`, and `example_quote`.

Errors are partitioned by source: user/config problems raise `InputError` and exit `1`; runtime/API problems raise `APIError` and exit `2`. If Pass 1 succeeds but Pass 2 fails, a partial report is still written with a `theme_extraction_error` field.

Tests mock the Anthropic client at its boundary — no real API calls run in CI.

## Setup

**Prerequisites:** Python 3.10+ and a Claude API key.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your API key
cp .env.example .env
# Edit .env and replace `your_key_here` with your real ANTHROPIC_API_KEY
```

The script reads `ANTHROPIC_API_KEY` from the process environment. `.env` is not auto-loaded — export it before running, e.g.:

```bash
# bash / WSL
export $(grep -v '^#' .env | xargs)

# PowerShell
$env:ANTHROPIC_API_KEY = (Select-String -Path .env -Pattern '^ANTHROPIC_API_KEY=(.+)$').Matches.Groups[1].Value
```

**Run the tests:**

```bash
pytest -v
```

## Usage

**Input CSV** (`reviews.csv`) — at minimum needs a column with review text:

```csv
id,text
r1,Loved the fast shipping and packaging was perfect.
r2,Item arrived broken and customer service never replied.
r3,Works as advertised. Nothing exciting but fine for the price.
```

**Run the agent:**

```bash
python sentiment.py \
    --input reviews.csv \
    --output report.json \
    --id-column id \
    --batch-size 15 \
    --themes 5
```

Flags:
- `--input` (required) — path to the input CSV
- `--output` (required) — path to write the JSON report
- `--text-column` (default `text`) — column holding the review text
- `--id-column` (optional) — column to use as the review ID; auto-assigned as `r0`, `r1`, … if omitted
- `--batch-size` (default `15`) — reviews per classification call
- `--themes` (default `5`) — number of themes to extract

**Output** (`report.json`):

```json
{
  "metadata": {
    "input_file": "reviews.csv",
    "review_count": 3,
    "model": "claude-haiku-4-5-20251001",
    "generated_at": "2026-05-20T14:23:11Z"
  },
  "summary": {
    "positive": 1,
    "neutral": 1,
    "negative": 1
  },
  "classifications": [
    {"id": "r1", "text": "Loved the fast shipping and packaging was perfect.", "sentiment": "positive"},
    {"id": "r2", "text": "Item arrived broken and customer service never replied.", "sentiment": "negative"},
    {"id": "r3", "text": "Works as advertised. Nothing exciting but fine for the price.", "sentiment": "neutral"}
  ],
  "themes": [
    {
      "name": "Shipping experience",
      "description": "Customers comment on shipping speed and packaging condition.",
      "sentiment_skew": "mixed",
      "review_ids": ["r1", "r2"],
      "example_quote": "Loved the fast shipping and packaging was perfect."
    }
  ]
}
```

**Exit codes:** `0` success, `1` user/config error (missing API key, bad CSV, missing column, over the 200-review cap), `2` API/runtime failure. Progress is logged to stderr (`Classified batch 1/3...`).

## Project Structure

```
ml-agent/
├── sentiment.py              # The CLI: argparse, two-pass pipeline, JSON writer
├── test_sentiment.py         # pytest suite (18 tests) — mocks the Anthropic client
├── requirements.txt          # anthropic, pytest
├── fixtures/
│   └── sample_reviews.csv    # 10 reviews used by the end-to-end test
├── .env.example              # Template — copy to .env and fill in your key
├── .gitignore                # Ignores .env, *.csv, build/cache dirs
├── SPECS.md                  # Design spec (locked-in decisions and out-of-scope list)
├── PLAN.md                   # Step-by-step TDD implementation plan
├── CLAUDE.md                 # Behavioral guidance for Claude when editing this repo
└── docs/
    └── superpowers/          # Original spec + plan under their canonical paths
```
