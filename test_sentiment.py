"""Tests for sentiment.py."""
import csv
import io
import os
import tempfile
from unittest.mock import MagicMock

import json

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


def test_chunks_basic():
    assert list(sentiment.chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_chunks_exact_division():
    assert list(sentiment.chunks([1, 2, 3, 4], 2)) == [[1, 2], [3, 4]]


def test_chunks_empty():
    assert list(sentiment.chunks([], 3)) == []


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
