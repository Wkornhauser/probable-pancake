# Sentiment Analysis Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single-file Python CLI script that reads a CSV of customer reviews, classifies each via the Claude API, extracts top recurring themes via a second Claude call, and writes a structured JSON report.

**Architecture:** Single file `sentiment.py` with small, testable functions wired together inside `main()`. Sequential execution. Two Claude (Haiku 4.5) passes — per-review classification (batched) and one theme-extraction call — using forced tool use for structured output. Tests live in `test_sentiment.py` and mock the Anthropic client at its boundary.

**Tech Stack:** Python 3, `anthropic` SDK, `pytest`, stdlib `csv` / `json` / `argparse`.

**Spec:** [docs/superpowers/specs/2026-05-20-sentiment-agent-design.md](../specs/2026-05-20-sentiment-agent-design.md)

---

## Conventions

- Working directory: `C:\Users\Wil\Desktop\ml-agent` (already exists, empty).
- All file paths in this plan are relative to that directory unless noted.
- Constants used across tasks:
  - `MODEL = "claude-haiku-4-5-20251001"`
  - `MAX_REVIEWS = 200`
  - `SENTIMENTS = ["positive", "neutral", "negative"]`
- All test code uses this fake-content-block pattern to mock the Anthropic SDK without depending on its internal types:

  ```python
  from unittest.mock import MagicMock

  class FakeToolUse:
      def __init__(self, name, input):
          self.type = "tool_use"
          self.name = name
          self.input = input

  class FakeResponse:
      def __init__(self, blocks):
          self.content = blocks

  def make_mock_client(tool_name, tool_input):
      client = MagicMock()
      client.messages.create.return_value = FakeResponse(
          [FakeToolUse(tool_name, tool_input)]
      )
      return client
  ```

  Re-declare this pattern at the top of `test_sentiment.py` once (Task 1, Step 1). Other tests reuse it.

---

### Task 0: Scaffold project

**Files:**
- Create: `requirements.txt`
- Create: `sentiment.py` (empty stub)
- Create: `test_sentiment.py` (empty stub)
- Create: `fixtures/sample_reviews.csv`

- [ ] **Step 1: Create `requirements.txt`**

`requirements.txt`:
```
anthropic
pytest
```

- [ ] **Step 2: Create empty stubs `sentiment.py` and `test_sentiment.py`**

`sentiment.py`:
```python
"""Sentiment analysis agent — classifies customer reviews and extracts themes via Claude."""
```

`test_sentiment.py`:
```python
"""Tests for sentiment.py."""
```

- [ ] **Step 3: Create `fixtures/sample_reviews.csv`**

`fixtures/sample_reviews.csv`:
```
id,text
r1,Loved the fast shipping and packaging was perfect.
r2,Item arrived broken and customer service never replied.
r3,Works as advertised. Nothing exciting but fine for the price.
r4,Shipping was quick but the product itself feels cheap.
r5,Best purchase I've made all year — fantastic quality.
r6,Took three weeks to ship and arrived dented.
r7,It's okay. Not great not terrible.
r8,Customer support was incredibly helpful when I had questions.
r9,The build quality is excellent and it works exactly as expected.
r10,Returned it the next day. Useless.
```

- [ ] **Step 4: Verify pytest runs (zero tests)**

Run: `pytest`
Expected: `no tests ran in ...s` and exit code 0 (or 5; either is fine — we will add tests next).

---

### Task 1: `load_reviews` — happy path with explicit ID column

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Add fake-mock pattern + write failing test for happy-path load**

Add to top of `test_sentiment.py`:

```python
"""Tests for sentiment.py."""
import csv
import io
import os
import tempfile
from unittest.mock import MagicMock

import pytest

import sentiment


class FakeToolUse:
    def __init__(self, name, input):
        self.type = "tool_use"
        self.name = name
        self.input = input


class FakeResponse:
    def __init__(self, blocks):
        self.content = blocks


def make_mock_client(tool_name, tool_input):
    client = MagicMock()
    client.messages.create.return_value = FakeResponse(
        [FakeToolUse(tool_name, tool_input)]
    )
    return client


def write_csv(tmp_path, rows, fieldnames):
    path = tmp_path / "reviews.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return str(path)


def test_load_reviews_with_id_column(tmp_path):
    path = write_csv(
        tmp_path,
        rows=[
            {"id": "r1", "text": "Great product"},
            {"id": "r2", "text": "Bad product"},
        ],
        fieldnames=["id", "text"],
    )
    reviews = sentiment.load_reviews(path, text_col="text", id_col="id")
    assert reviews == [
        {"id": "r1", "text": "Great product"},
        {"id": "r2", "text": "Bad product"},
    ]
```

- [ ] **Step 2: Run test, verify it fails**

Run: `pytest test_sentiment.py::test_load_reviews_with_id_column -v`
Expected: FAIL with `AttributeError: module 'sentiment' has no attribute 'load_reviews'`.

- [ ] **Step 3: Implement `load_reviews` (minimum to pass)**

Add to `sentiment.py`:

```python
"""Sentiment analysis agent — classifies customer reviews and extracts themes via Claude."""
import csv


def load_reviews(csv_path: str, text_col: str = "text", id_col: str | None = None) -> list[dict]:
    """Load reviews from a CSV file.

    Returns a list of {"id": str, "text": str} dicts. If `id_col` is None, IDs
    are auto-assigned as r0, r1, ...
    """
    reviews: list[dict] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            text = (row.get(text_col) or "").strip()
            if not text:
                continue
            rid = row.get(id_col) if id_col else f"r{i}"
            reviews.append({"id": rid, "text": text})
    return reviews
```

- [ ] **Step 4: Run test, verify it passes**

Run: `pytest test_sentiment.py::test_load_reviews_with_id_column -v`
Expected: PASS.

---

### Task 2: `load_reviews` — auto-assigned IDs

**Files:**
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test for auto-assigned IDs**

Append to `test_sentiment.py`:

```python
def test_load_reviews_auto_ids(tmp_path):
    path = write_csv(
        tmp_path,
        rows=[{"text": "Great"}, {"text": "Bad"}],
        fieldnames=["text"],
    )
    reviews = sentiment.load_reviews(path, text_col="text", id_col=None)
    assert reviews == [
        {"id": "r0", "text": "Great"},
        {"id": "r1", "text": "Bad"},
    ]
```

- [ ] **Step 2: Run test, verify it passes**

Run: `pytest test_sentiment.py::test_load_reviews_auto_ids -v`
Expected: PASS (implementation already handles `id_col=None`).

---

### Task 3: `load_reviews` — skip whitespace-only rows; error on missing text column / empty file

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write three failing tests**

Append to `test_sentiment.py`:

```python
def test_load_reviews_skips_whitespace_rows(tmp_path, capsys):
    path = write_csv(
        tmp_path,
        rows=[
            {"text": "Great"},
            {"text": "   "},
            {"text": ""},
            {"text": "Fine"},
        ],
        fieldnames=["text"],
    )
    reviews = sentiment.load_reviews(path, text_col="text", id_col=None)
    assert [r["text"] for r in reviews] == ["Great", "Fine"]


def test_load_reviews_missing_text_column_raises(tmp_path):
    path = write_csv(
        tmp_path,
        rows=[{"body": "Great"}],
        fieldnames=["body"],
    )
    with pytest.raises(sentiment.InputError) as exc:
        sentiment.load_reviews(path, text_col="text", id_col=None)
    assert "text" in str(exc.value)


def test_load_reviews_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(sentiment.InputError):
        sentiment.load_reviews(str(path), text_col="text", id_col=None)
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest test_sentiment.py -k load_reviews -v`
Expected: the three new tests fail (the first two for `InputError` not existing or column not checked; the third for empty file not raising).

- [ ] **Step 3: Update `load_reviews` and add `InputError`**

Replace the body of `sentiment.py`'s `load_reviews` (and add the exception class) with:

```python
"""Sentiment analysis agent — classifies customer reviews and extracts themes via Claude."""
import csv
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
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest test_sentiment.py -k load_reviews -v`
Expected: all four load_reviews tests PASS.

---

### Task 4: `chunks` helper

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test**

Append to `test_sentiment.py`:

```python
def test_chunks_basic():
    assert list(sentiment.chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_chunks_exact_division():
    assert list(sentiment.chunks([1, 2, 3, 4], 2)) == [[1, 2], [3, 4]]


def test_chunks_empty():
    assert list(sentiment.chunks([], 3)) == []
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest test_sentiment.py -k chunks -v`
Expected: FAIL — `chunks` not defined.

- [ ] **Step 3: Implement `chunks`**

Append to `sentiment.py`:

```python
def chunks(items: list, size: int):
    """Yield successive `size`-sized lists from `items`."""
    for i in range(0, len(items), size):
        yield items[i : i + size]
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest test_sentiment.py -k chunks -v`
Expected: PASS.

---

### Task 5: `classify_batch` — happy path

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test**

Append to `test_sentiment.py`:

```python
def test_classify_batch_returns_id_sentiment_pairs():
    batch = [
        {"id": "r1", "text": "Great!"},
        {"id": "r2", "text": "Awful."},
        {"id": "r3", "text": "It's fine."},
    ]
    client = make_mock_client(
        "record_classifications",
        {
            "classifications": [
                {"index": 0, "sentiment": "positive"},
                {"index": 1, "sentiment": "negative"},
                {"index": 2, "sentiment": "neutral"},
            ]
        },
    )

    result = sentiment.classify_batch(client, batch)

    assert result == [
        {"id": "r1", "sentiment": "positive"},
        {"id": "r2", "sentiment": "negative"},
        {"id": "r3", "sentiment": "neutral"},
    ]
    # Verify the SDK was called with the right tool and forced tool_choice.
    args, kwargs = client.messages.create.call_args
    assert kwargs["model"] == "claude-haiku-4-5-20251001"
    tool_names = [t["name"] for t in kwargs["tools"]]
    assert "record_classifications" in tool_names
    assert kwargs["tool_choice"] == {"type": "tool", "name": "record_classifications"}
```

- [ ] **Step 2: Run test, verify it fails**

Run: `pytest test_sentiment.py::test_classify_batch_returns_id_sentiment_pairs -v`
Expected: FAIL — `classify_batch` not defined.

- [ ] **Step 3: Implement `classify_batch`**

Append to `sentiment.py`:

```python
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
```

- [ ] **Step 4: Run test, verify it passes**

Run: `pytest test_sentiment.py::test_classify_batch_returns_id_sentiment_pairs -v`
Expected: PASS.

---

### Task 6: `classify_batch` — schema/index mismatch raises clear error

**Files:**
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test**

Append to `test_sentiment.py`:

```python
def test_classify_batch_raises_when_model_returns_fewer_indices():
    batch = [
        {"id": "r1", "text": "A"},
        {"id": "r2", "text": "B"},
    ]
    client = make_mock_client(
        "record_classifications",
        {"classifications": [{"index": 0, "sentiment": "positive"}]},
    )

    with pytest.raises(sentiment.APIError) as exc:
        sentiment.classify_batch(client, batch)
    assert "expected 0..1" in str(exc.value)


def test_classify_batch_raises_when_tool_not_called():
    batch = [{"id": "r1", "text": "A"}]
    client = MagicMock()
    # Response has no tool_use block at all.
    client.messages.create.return_value = FakeResponse([])

    with pytest.raises(sentiment.APIError) as exc:
        sentiment.classify_batch(client, batch)
    assert "record_classifications" in str(exc.value)
```

- [ ] **Step 2: Run tests, verify they pass**

Run: `pytest test_sentiment.py -k classify_batch -v`
Expected: PASS for all `classify_batch` tests (the validation is already in Task 5's implementation).

---

### Task 7: `extract_themes` — happy path

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test**

Append to `test_sentiment.py`:

```python
def test_extract_themes_returns_parsed_themes():
    reviews_with_sentiment = [
        {"id": "r1", "text": "Fast shipping!", "sentiment": "positive"},
        {"id": "r2", "text": "Slow shipping.", "sentiment": "negative"},
    ]
    fake_themes = [
        {
            "name": "Shipping speed",
            "description": "Customers comment on how fast or slow shipping was.",
            "sentiment_skew": "mixed",
            "review_ids": ["r1", "r2"],
            "example_quote": "Fast shipping!",
        }
    ]
    client = make_mock_client("record_themes", {"themes": fake_themes})

    result = sentiment.extract_themes(client, reviews_with_sentiment, n_themes=5)

    assert result == fake_themes
    args, kwargs = client.messages.create.call_args
    assert kwargs["model"] == "claude-haiku-4-5-20251001"
    assert kwargs["tool_choice"] == {"type": "tool", "name": "record_themes"}
    # User message should embed each review's id, sentiment, and text.
    user_content = kwargs["messages"][0]["content"]
    assert "r1" in user_content and "positive" in user_content
    assert "r2" in user_content and "negative" in user_content
```

- [ ] **Step 2: Run test, verify it fails**

Run: `pytest test_sentiment.py::test_extract_themes_returns_parsed_themes -v`
Expected: FAIL — `extract_themes` not defined.

- [ ] **Step 3: Implement `extract_themes`**

Append to `sentiment.py`:

```python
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
```

- [ ] **Step 4: Run test, verify it passes**

Run: `pytest test_sentiment.py::test_extract_themes_returns_parsed_themes -v`
Expected: PASS.

---

### Task 8: `build_report` — assembles output JSON shape

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test**

Append to `test_sentiment.py`:

```python
def test_build_report_assembles_full_shape():
    reviews = [
        {"id": "r1", "text": "Great!"},
        {"id": "r2", "text": "Bad."},
        {"id": "r3", "text": "Fine."},
    ]
    classifications = [
        {"id": "r1", "sentiment": "positive"},
        {"id": "r2", "sentiment": "negative"},
        {"id": "r3", "sentiment": "neutral"},
    ]
    themes = [
        {
            "name": "Quality",
            "description": "Mixed quality.",
            "sentiment_skew": "mixed",
            "review_ids": ["r1", "r2"],
            "example_quote": "Great!",
        }
    ]

    report = sentiment.build_report(
        reviews=reviews,
        classifications=classifications,
        themes=themes,
        input_file="reviews.csv",
        generated_at="2026-05-20T14:23:11Z",
    )

    assert report["metadata"] == {
        "input_file": "reviews.csv",
        "review_count": 3,
        "model": "claude-haiku-4-5-20251001",
        "generated_at": "2026-05-20T14:23:11Z",
    }
    assert report["summary"] == {"positive": 1, "neutral": 1, "negative": 1}
    assert report["classifications"] == [
        {"id": "r1", "text": "Great!", "sentiment": "positive"},
        {"id": "r2", "text": "Bad.", "sentiment": "negative"},
        {"id": "r3", "text": "Fine.", "sentiment": "neutral"},
    ]
    assert report["themes"] == themes
```

- [ ] **Step 2: Run test, verify it fails**

Run: `pytest test_sentiment.py::test_build_report_assembles_full_shape -v`
Expected: FAIL — `build_report` not defined.

- [ ] **Step 3: Implement `build_report`**

Append to `sentiment.py`:

```python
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
```

- [ ] **Step 4: Run test, verify it passes**

Run: `pytest test_sentiment.py::test_build_report_assembles_full_shape -v`
Expected: PASS.

---

### Task 9: `main` — CLI wiring and end-to-end happy path

**Files:**
- Modify: `sentiment.py`
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing end-to-end test**

Append to `test_sentiment.py`:

```python
import json


def _classify_then_themes_client(batch_responses, themes_payload):
    """Returns a client whose `messages.create` returns each entry in
    `batch_responses` in order, then `themes_payload` for the final call."""
    client = MagicMock()
    responses = []
    for payload in batch_responses:
        responses.append(
            FakeResponse([FakeToolUse("record_classifications", payload)])
        )
    responses.append(FakeResponse([FakeToolUse("record_themes", themes_payload)]))
    client.messages.create.side_effect = responses
    return client


def test_main_end_to_end_writes_report(tmp_path, monkeypatch):
    output_path = tmp_path / "report.json"
    fixture_path = os.path.join(
        os.path.dirname(__file__), "fixtures", "sample_reviews.csv"
    )

    # 10 reviews, batch size 15 -> one classify call + one themes call.
    classify_payload = {
        "classifications": [
            {"index": i, "sentiment": s}
            for i, s in enumerate(
                [
                    "positive",
                    "negative",
                    "neutral",
                    "neutral",
                    "positive",
                    "negative",
                    "neutral",
                    "positive",
                    "positive",
                    "negative",
                ]
            )
        ]
    }
    themes_payload = {
        "themes": [
            {
                "name": "Shipping",
                "description": "Comments on shipping speed and condition.",
                "sentiment_skew": "mixed",
                "review_ids": ["r1", "r4", "r6"],
                "example_quote": "Loved the fast shipping and packaging was perfect.",
            }
        ]
    }
    fake_client = _classify_then_themes_client([classify_payload], themes_payload)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(sentiment, "_make_client", lambda: fake_client)

    exit_code = sentiment.main(
        [
            "--input",
            fixture_path,
            "--output",
            str(output_path),
            "--id-column",
            "id",
            "--batch-size",
            "15",
            "--themes",
            "3",
        ]
    )

    assert exit_code == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["metadata"]["review_count"] == 10
    assert report["summary"]["positive"] == 4
    assert report["summary"]["negative"] == 3
    assert report["summary"]["neutral"] == 3
    assert len(report["classifications"]) == 10
    assert report["themes"] == themes_payload["themes"]


def test_main_missing_api_key_exits_1(tmp_path, monkeypatch, capsys):
    output_path = tmp_path / "report.json"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    fixture_path = os.path.join(
        os.path.dirname(__file__), "fixtures", "sample_reviews.csv"
    )

    exit_code = sentiment.main(
        ["--input", fixture_path, "--output", str(output_path)]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err
```

- [ ] **Step 2: Run tests, verify they fail**

Run: `pytest test_sentiment.py -k "main_end_to_end or main_missing" -v`
Expected: FAIL — `main` not defined.

- [ ] **Step 3: Implement `main` and supporting CLI helpers**

Append to `sentiment.py`:

```python
import argparse
import datetime as _dt
import json
import os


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
```

- [ ] **Step 4: Run tests, verify they pass**

Run: `pytest test_sentiment.py -v`
Expected: ALL tests PASS.

---

### Task 10: Pass 2 failure writes partial report and exits 2

**Files:**
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing test**

Append to `test_sentiment.py`:

```python
def test_main_pass2_failure_writes_partial_report(tmp_path, monkeypatch):
    output_path = tmp_path / "report.json"
    fixture_path = os.path.join(
        os.path.dirname(__file__), "fixtures", "sample_reviews.csv"
    )

    classify_payload = {
        "classifications": [
            {"index": i, "sentiment": "neutral"} for i in range(10)
        ]
    }
    client = MagicMock()
    client.messages.create.side_effect = [
        FakeResponse([FakeToolUse("record_classifications", classify_payload)]),
        FakeResponse([]),  # No tool_use -> _extract_tool_input raises APIError
    ]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(sentiment, "_make_client", lambda: client)

    exit_code = sentiment.main(
        [
            "--input",
            fixture_path,
            "--output",
            str(output_path),
            "--id-column",
            "id",
            "--batch-size",
            "15",
        ]
    )

    assert exit_code == 2
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert "themes" not in report
    assert "theme_extraction_error" in report
    assert len(report["classifications"]) == 10
    assert report["summary"]["neutral"] == 10
```

- [ ] **Step 2: Run test, verify it passes**

Run: `pytest test_sentiment.py::test_main_pass2_failure_writes_partial_report -v`
Expected: PASS (the failure handling was added in Task 9's `main`).

---

### Task 11: Hard-cap enforcement and CLI classification-failure exit code

**Files:**
- Modify: `test_sentiment.py`

- [ ] **Step 1: Write failing tests**

Append to `test_sentiment.py`:

```python
def test_main_rejects_oversized_input(tmp_path, monkeypatch):
    csv_path = tmp_path / "big.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        f.write("text\n")
        for i in range(sentiment.MAX_REVIEWS + 1):
            f.write(f"review number {i}\n")
    output_path = tmp_path / "out.json"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    exit_code = sentiment.main(
        ["--input", str(csv_path), "--output", str(output_path)]
    )
    assert exit_code == 1
    assert not output_path.exists()


def test_main_classification_failure_returns_2(tmp_path, monkeypatch):
    fixture_path = os.path.join(
        os.path.dirname(__file__), "fixtures", "sample_reviews.csv"
    )
    output_path = tmp_path / "out.json"

    client = MagicMock()
    client.messages.create.side_effect = [FakeResponse([])]  # No tool_use

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(sentiment, "_make_client", lambda: client)

    exit_code = sentiment.main(
        [
            "--input",
            fixture_path,
            "--output",
            str(output_path),
            "--id-column",
            "id",
            "--batch-size",
            "15",
        ]
    )
    assert exit_code == 2
```

- [ ] **Step 2: Run tests, verify they pass**

Run: `pytest test_sentiment.py -v`
Expected: ALL tests PASS (these behaviors are implemented in Task 9's `main`).

---

## Self-Review

Spec coverage check — every requirement in the spec maps to at least one task:

| Spec requirement | Task |
|---|---|
| CLI args (`--input`, `--output`, `--text-column`, `--id-column`, `--batch-size`, `--themes`) | 9 |
| `ANTHROPIC_API_KEY` required, exit 1 if missing | 9 |
| Hard cap of 200 reviews | 11 |
| CSV load with explicit ID column | 1 |
| CSV load with auto-assigned IDs | 2 |
| Skip whitespace-only rows | 3 |
| Error on missing text column / empty file | 3 |
| Pass 1: batched classify with forced tool use + cached system prompt | 5 |
| Pass 1: schema/index mismatch raises clear error | 6 |
| Pass 2: single themes call with forced tool use | 7 |
| Output JSON shape (metadata, summary, classifications, themes) | 8, 9 |
| Pass 2 failure → partial report with `theme_extraction_error`, exit 2 | 10 |
| Pass 1 failure after retries → exit 2 | 11 |
| Stderr progress per batch | 9 (`Classified batch i/N`) |
| Exit codes 0 / 1 / 2 | 9, 10, 11 |
| Tests via pytest, Anthropic client mocked at boundary | All test steps |
| File layout (`sentiment.py`, `test_sentiment.py`, `requirements.txt`, `fixtures/sample_reviews.csv`, no README) | 0 |

No gaps.

Placeholder scan — no TBDs, no "implement appropriate X", no "similar to Task N". All code blocks are concrete.

Type/name consistency:
- `InputError` (exit 1) defined in Task 3, used in Task 9. ✓
- `APIError` (exit 2) defined in Task 5, used in Tasks 6, 9, 10, 11. ✓
- `load_reviews(csv_path, text_col, id_col)` signature consistent across Tasks 1, 2, 3, 9. ✓
- `classify_batch(client, batch)` consistent across Tasks 5, 6, 9. ✓
- `extract_themes(client, reviews_with_sentiment, n_themes)` consistent across Tasks 7, 9. ✓
- `build_report` keyword-only args consistent between Tasks 8 and 9. ✓
- `MODEL` constant referenced by name in tests (`claude-haiku-4-5-20251001`) and defined in Task 5. ✓
- `_make_client` monkeypatched in Task 9/10/11 tests is defined in Task 9. ✓
- `chunks` signature `(items, size)` consistent in Tasks 4 and 9. ✓
- `_extract_tool_input` defined in Task 5, reused in Task 7. ✓

No issues found.
