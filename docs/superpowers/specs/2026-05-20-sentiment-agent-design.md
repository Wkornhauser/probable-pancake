# Sentiment Analysis Agent — Design

**Date:** 2026-05-20
**Status:** Approved for implementation planning

## Overview

A single-file Python CLI script that reads a CSV of customer reviews, classifies each review's sentiment via the Claude API, extracts the top recurring themes across the batch via a second Claude call, and writes a structured JSON report.

Scope target: up to ~100 reviews per run (hard cap 200).

## CLI Contract

Invocation:

```
python sentiment.py --input reviews.csv --output report.json \
    [--text-column text] [--id-column id] \
    [--batch-size 15] [--themes 5]
```

Arguments:

- `--input` (required): path to the input CSV.
- `--output` (required): path to write the JSON report.
- `--text-column` (default `text`): name of the column containing review text.
- `--id-column` (optional): column to use as the review ID. If omitted, IDs are auto-assigned as `r0`, `r1`, …
- `--batch-size` (default `15`): number of reviews to classify per Claude call.
- `--themes` (default `5`): how many top themes to extract.

Environment:

- `ANTHROPIC_API_KEY` (required): API key for the Anthropic SDK. The script exits 1 with a clear message if missing.

Exit codes:

- `0` — success.
- `1` — user/config error (missing key, bad CSV, missing column, oversized input).
- `2` — API or runtime failure after SDK retries.

## Architecture

A single file, `sentiment.py`, organized into small functions with clean dict/list-based signatures so they are independently testable. Sequential execution; no async or concurrency.

Top-level flow inside `main()`:

```
load_reviews(csv_path, text_col, id_col)
    -> reviews: list[{"id": str, "text": str}]

for batch in chunks(reviews, batch_size):
    classify_batch(client, batch)
        -> list[{"id": str, "sentiment": "positive"|"neutral"|"negative"}]

extract_themes(client, reviews_with_sentiment, n_themes)
    -> list[{"name", "description", "sentiment_skew", "review_ids", "example_quote"}]

write_report(output_path, metadata, classifications, themes)
```

## Claude API Strategy

Both passes use `claude-haiku-4-5-20251001`.

### Pass 1 — Classification

For each batch of reviews:

- **System prompt** (cached with `cache_control: {"type": "ephemeral"}` so subsequent batches in the same run hit the cache): explains the task — classify each numbered review as `positive`, `neutral`, or `negative`.
- **User message:** a numbered list of the batch's reviews.
- **Tool use for structured output:** declare a single tool `record_classifications` with input schema:

  ```json
  {
    "classifications": [
      {"index": <int>, "sentiment": "positive" | "neutral" | "negative"}
    ]
  }
  ```

  Use `tool_choice` to force the model to call this tool. Parse classifications from the resulting `tool_use` content block. No free-text parsing.

### Pass 2 — Theme Extraction

A single call with all reviews and their sentiment labels:

- **System prompt:** explains the task — read all reviews (with their sentiment labels) and identify the top `N` recurring themes.
- **User message:** the full list of reviews formatted as `[sentiment] <id>: <text>` lines.
- **Tool use:** a single tool `record_themes` with input schema:

  ```json
  {
    "themes": [
      {
        "name": "<short label>",
        "description": "<one-sentence description>",
        "sentiment_skew": "positive" | "neutral" | "negative" | "mixed",
        "review_ids": ["<id>", ...],
        "example_quote": "<short verbatim quote>"
      }
    ]
  }
  ```

  Forced via `tool_choice`.

## Output Schema

Written as pretty-printed JSON to `--output`:

```json
{
  "metadata": {
    "input_file": "reviews.csv",
    "review_count": 87,
    "model": "claude-haiku-4-5-20251001",
    "generated_at": "2026-05-20T14:23:11Z"
  },
  "summary": {
    "positive": 52,
    "neutral": 18,
    "negative": 17
  },
  "classifications": [
    {"id": "r0", "text": "Loved the fast shipping!", "sentiment": "positive"}
  ],
  "themes": [
    {
      "name": "Shipping speed",
      "description": "Customers frequently mention how quickly orders arrived.",
      "sentiment_skew": "positive",
      "review_ids": ["r0", "r4", "r12"],
      "example_quote": "Loved the fast shipping!"
    }
  ]
}
```

If Pass 2 fails after Pass 1 succeeded, the script writes a partial report containing `metadata`, `summary`, and `classifications`, plus a top-level `theme_extraction_error` string, then exits 2.

## Error Handling

- **Missing `ANTHROPIC_API_KEY`** → print clear message; exit 1 before any API call.
- **Bad CSV / missing text column / empty file** → exit 1 with a message naming the file and column.
- **Input exceeds hard cap (200 reviews)** → exit 1 instructing the user to chunk the input.
- **Empty / whitespace-only rows** → skipped with a stderr warning; not sent to the API.
- **Per-batch classify failure** (after the Anthropic SDK's built-in retries) → log which batch failed, re-raise, exit 2. No partial-results mode in v1.
- **Pass 2 failure** → write partial report (see Output Schema), exit 2.
- **Tool-use schema mismatch** → trust the SDK's structured-output enforcement; surface any mismatch as a failure (exit 2). No defensive re-parsing.

## Progress / Logging

Single-line progress to stderr for each classify batch (e.g., `Classified batch 2/6...`). No verbose mode in v1.

## Testing

Tests live in `test_sentiment.py`, run via `pytest`. The Anthropic client is mocked at its boundary — no real API calls are made in tests.

Required coverage:

- `test_load_reviews_*` — happy path, missing column, empty file, whitespace-only rows skipped, ID auto-assignment.
- `test_classify_batch_*` — given a mocked `client.messages.create` returning a fake `tool_use` response, the parser yields the expected list. One negative case where the mock returns sentiments for fewer indices than were sent (assert a clear error is raised).
- `test_extract_themes_*` — same pattern, asserting themes are parsed correctly.
- `test_write_report_*` — given fixture classifications and themes, the written JSON matches an expected structure (deterministic, sorted keys).
- `test_cli_*` — at least one end-to-end test that invokes `main()` with arg lists, mocks the Anthropic client, runs against a small fixture CSV, and asserts the output JSON shape.

A fixture CSV (`fixtures/sample_reviews.csv`, ~10 reviews) is included to support the end-to-end test. No automated smoke-test step — manual verification is owned by the user.

## File Layout

```
ml-agent/
  sentiment.py           # the script — all logic
  test_sentiment.py      # pytest tests
  requirements.txt       # anthropic, pytest
  fixtures/
    sample_reviews.csv   # ~10 reviews for the end-to-end test
```

No README.md.

## Out of Scope (v1)

- Concurrency / async API calls.
- Partial-results / continue-on-error mode.
- Multiple input formats (CSV only).
- Multiple output formats (JSON only).
- Verbose / debug logging mode.
- Multiple models or configurable model via flag.
- Smoke-test automation.
