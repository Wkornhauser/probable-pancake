"""Sentiment analysis agent — classifies customer reviews and extracts themes via Claude."""
import argparse
import csv
import datetime as _dt
import json
import os
import sys


class InputError(Exception):
    """User/config error — exits with code 1."""


def load_reviews(csv_path: str, text_col: str = "text", id_col: str | None = None) -> list[dict]:
    """Load reviews from a CSV file.

    Returns a list of {"id": str, "text": str} dicts. Whitespace-only rows are
    skipped with a stderr warning. If `id_col` is None, IDs are auto-assigned
    as r0, r1, ...

    Raises InputError if the file is empty, has no header, or is missing
    `text_col`.
    """
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise InputError(f"CSV file is empty: {csv_path}")
        if text_col not in reader.fieldnames:
            raise InputError(
                f"CSV {csv_path} is missing required column '{text_col}'. "
                f"Found columns: {reader.fieldnames}"
            )

        reviews: list[dict] = []
        for i, row in enumerate(reader):
            text = (row.get(text_col) or "").strip()
            if not text:
                print(f"warning: skipping empty row {i}", file=sys.stderr)
                continue
            rid = row.get(id_col) if id_col else f"r{i}"
            reviews.append({"id": rid, "text": text})
    return reviews


def chunks(items: list, size: int):
    """Yield successive `size`-sized lists from `items`."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


MODEL = "claude-haiku-4-5-20251001"
SENTIMENTS = ["positive", "neutral", "negative"]


class APIError(Exception):
    """Runtime / API error — exits with code 2."""


CLASSIFY_TOOL = {
    "name": "record_classifications",
    "description": "Record the sentiment of each numbered review.",
    "input_schema": {
        "type": "object",
        "properties": {
            "classifications": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {"type": "integer"},
                        "sentiment": {"type": "string", "enum": SENTIMENTS},
                    },
                    "required": ["index", "sentiment"],
                },
            }
        },
        "required": ["classifications"],
    },
}

CLASSIFY_SYSTEM_PROMPT = (
    "You classify customer reviews by sentiment. For each numbered review in "
    "the user message, decide whether it is positive, neutral, or negative. "
    "Call the record_classifications tool exactly once with one entry per "
    "review index. Do not omit any review."
)


def _extract_tool_input(response, expected_tool_name: str) -> dict:
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == expected_tool_name:
            return block.input
    raise APIError(f"Model did not call expected tool '{expected_tool_name}'")


def classify_batch(client, batch: list[dict]) -> list[dict]:
    """Classify a single batch of reviews. Returns list of {id, sentiment}."""
    user_text = "\n".join(f"{i}. {r['text']}" for i, r in enumerate(batch))
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": CLASSIFY_SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        tools=[CLASSIFY_TOOL],
        tool_choice={"type": "tool", "name": "record_classifications"},
        messages=[{"role": "user", "content": user_text}],
    )
    tool_input = _extract_tool_input(response, "record_classifications")

    by_index = {c["index"]: c["sentiment"] for c in tool_input["classifications"]}
    if set(by_index.keys()) != set(range(len(batch))):
        raise APIError(
            f"Model returned classifications for indices {sorted(by_index.keys())}, "
            f"expected 0..{len(batch) - 1}"
        )

    return [{"id": batch[i]["id"], "sentiment": by_index[i]} for i in range(len(batch))]


THEMES_TOOL = {
    "name": "record_themes",
    "description": "Record the top recurring themes across all reviews.",
    "input_schema": {
        "type": "object",
        "properties": {
            "themes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "description": {"type": "string"},
                        "sentiment_skew": {
                            "type": "string",
                            "enum": ["positive", "neutral", "negative", "mixed"],
                        },
                        "review_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "example_quote": {"type": "string"},
                    },
                    "required": [
                        "name",
                        "description",
                        "sentiment_skew",
                        "review_ids",
                        "example_quote",
                    ],
                },
            }
        },
        "required": ["themes"],
    },
}


def extract_themes(client, reviews_with_sentiment: list[dict], n_themes: int) -> list[dict]:
    """Single Claude call: read all reviews + sentiments, return top N themes."""
    system_prompt = (
        f"You read customer reviews and identify the top {n_themes} recurring "
        f"themes. Each review is shown as `[sentiment] <id>: <text>`. Call the "
        f"record_themes tool exactly once with at most {n_themes} themes. For "
        f"each theme, list the review_ids that mention it and pick a short "
        f"verbatim example_quote from one of them."
    )
    lines = [
        f"[{r['sentiment']}] {r['id']}: {r['text']}" for r in reviews_with_sentiment
    ]
    user_content = "\n".join(lines)

    response = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        system=system_prompt,
        tools=[THEMES_TOOL],
        tool_choice={"type": "tool", "name": "record_themes"},
        messages=[{"role": "user", "content": user_content}],
    )
    tool_input = _extract_tool_input(response, "record_themes")
    return tool_input["themes"]


def build_report(
    *,
    reviews: list[dict],
    classifications: list[dict],
    themes: list[dict] | None,
    input_file: str,
    generated_at: str,
) -> dict:
    """Assemble the final report dict."""
    sentiment_by_id = {c["id"]: c["sentiment"] for c in classifications}
    summary = {s: 0 for s in SENTIMENTS}
    for c in classifications:
        summary[c["sentiment"]] += 1

    report = {
        "metadata": {
            "input_file": input_file,
            "review_count": len(reviews),
            "model": MODEL,
            "generated_at": generated_at,
        },
        "summary": summary,
        "classifications": [
            {"id": r["id"], "text": r["text"], "sentiment": sentiment_by_id[r["id"]]}
            for r in reviews
        ],
    }
    if themes is not None:
        report["themes"] = themes
    return report


MAX_REVIEWS = 200


def _make_client():
    """Lazy import so tests can monkeypatch without needing the SDK installed."""
    import anthropic

    return anthropic.Anthropic()


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sentiment.py",
        description="Classify customer reviews and extract themes via Claude.",
    )
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument("--output", required=True, help="Path to write JSON report.")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--themes", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "error: ANTHROPIC_API_KEY environment variable is not set.",
            file=sys.stderr,
        )
        return 1

    try:
        reviews = load_reviews(
            args.input, text_col=args.text_column, id_col=args.id_column
        )
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if not reviews:
        print(f"error: no reviews loaded from {args.input}", file=sys.stderr)
        return 1
    if len(reviews) > MAX_REVIEWS:
        print(
            f"error: {len(reviews)} reviews exceeds hard cap of {MAX_REVIEWS}. "
            f"Chunk the input and re-run.",
            file=sys.stderr,
        )
        return 1

    client = _make_client()

    batches = list(chunks(reviews, args.batch_size))
    all_classifications: list[dict] = []
    for i, batch in enumerate(batches, start=1):
        print(f"Classified batch {i}/{len(batches)}...", file=sys.stderr)
        try:
            all_classifications.extend(classify_batch(client, batch))
        except APIError as e:
            print(f"error: classification failed on batch {i}: {e}", file=sys.stderr)
            return 2

    reviews_with_sentiment = [
        {**r, "sentiment": c["sentiment"]}
        for r, c in zip(reviews, all_classifications)
    ]

    themes: list[dict] | None = None
    theme_error: str | None = None
    try:
        themes = extract_themes(client, reviews_with_sentiment, n_themes=args.themes)
    except APIError as e:
        theme_error = str(e)

    report = build_report(
        reviews=reviews,
        classifications=all_classifications,
        themes=themes,
        input_file=args.input,
        generated_at=_now_iso(),
    )
    if theme_error is not None:
        report["theme_extraction_error"] = theme_error

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)

    return 2 if theme_error is not None else 0


if __name__ == "__main__":
    sys.exit(main())
