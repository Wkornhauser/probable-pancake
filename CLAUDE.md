# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" becomes "Write tests for invalid inputs, then make them pass"
- "Fix the bug" becomes "Write a test that reproduces it, then make it pass"
- "Refactor X" becomes "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
- Step 1 and what to verify
- Step 2 and what to verify
- Step 3 and what to verify

Strong success criteria let you loop independently. Weak criteria require constant clarification.

These guidelines are working if: fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

# Project-Specific Guidance

## Status

Pre-implementation. The repository currently contains only the design spec (`SPECS.md`) and implementation plan (`PLAN.md`). The script described below (`sentiment.py`) and its test file do not exist yet.

## Project

A single-file Python CLI tool (`sentiment.py`) that reads a CSV of customer reviews, classifies each review's sentiment via the Claude API (Haiku 4.5), extracts the top recurring themes across the batch via a second Claude call, and writes a structured JSON report. Target scale: up to ~100 reviews per run (hard cap 200).

## Commands

Once implemented, the following commands apply:

- Install deps: `pip install -r requirements.txt`
- Run the agent: `python sentiment.py --input reviews.csv --output report.json [--text-column text] [--id-column id] [--batch-size 15] [--themes 5]`
- Requires `ANTHROPIC_API_KEY` in the environment.
- Run all tests: `pytest`
- Run a single test: `pytest test_sentiment.py::test_name -v`
- Run tests matching a keyword: `pytest test_sentiment.py -k <keyword> -v`

## Architecture

Single file, `sentiment.py`, organized as small testable functions wired together inside `main()`. Sequential execution; no async/concurrency.

Pipeline inside `main()`:
1. `load_reviews(csv_path, text_col, id_col)` → list of `{"id", "text"}`. Validates the text column, skips whitespace-only rows, auto-assigns IDs when `--id-column` is omitted, and raises `InputError` on missing column / empty file.
2. `chunks(reviews, batch_size)` produces batches.
3. Pass 1 — `classify_batch(client, batch)` makes one Claude call per batch using a forced `record_classifications` tool (strict enum-typed JSON output). The system prompt is cached (`cache_control: ephemeral`) so subsequent batches hit the cache. Batch-local indices are mapped back to review IDs locally; a missing index raises `APIError`.
4. Pass 2 — `extract_themes(client, reviews_with_sentiment, n_themes)` makes a single Claude call with all reviews + their labels, using a forced `record_themes` tool.
5. `build_report(...)` assembles the final dict; `main()` writes it as pretty-printed JSON.

### Error handling and exit codes

- `0` success.
- `1` user/config error (missing `ANTHROPIC_API_KEY`, bad CSV, missing column, empty input, exceeding `MAX_REVIEWS`). Raised internally as `InputError`.
- `2` API/runtime failure (Pass 1 fails after SDK retries, or Pass 2 fails). Raised internally as `APIError`. If Pass 2 fails but Pass 1 succeeded, a partial report is still written with a top-level `theme_extraction_error` field.

### Testing approach

Tests live in `test_sentiment.py` and mock the Anthropic client at its boundary — no real API calls. Use the `FakeToolUse` / `FakeResponse` / `make_mock_client` helpers (declared once at the top of the test file) to construct fake tool-use responses. `main()` is testable end-to-end by monkeypatching `sentiment._make_client` to return a fake client whose `messages.create.side_effect` lists the per-call responses.

### Constants

- `MODEL = "claude-haiku-4-5-20251001"`
- `MAX_REVIEWS = 200`
- `SENTIMENTS = ["positive", "neutral", "negative"]`
- Theme `sentiment_skew` enum adds `"mixed"`.

## Key Decisions

These are settled and locked in by the spec — do not relitigate without explicit user instruction:

- **Single file.** All logic lives in `sentiment.py`. Do not split into a package or modules.
- **Two-pass Claude API.** Pass 1 classifies in small batches (default 15) with a cached system prompt. Pass 2 makes a single themes call over all reviews + labels. The two passes are not merged into one call.
- **Forced tool use for structured output.** Both passes declare a single tool and use `tool_choice` to force the model to call it. Do not parse free-text JSON from the model's prose.
- **Haiku 4.5 for both passes.** Model is the `MODEL` constant; not configurable via CLI flag in v1.
- **Sequential execution.** No async, no concurrency. At ≤100 reviews this completes in seconds.
- **Tests mock at the Anthropic client boundary.** No real API calls in tests. Use the `FakeToolUse` / `FakeResponse` / `make_mock_client` helpers; `main()` is tested by monkeypatching `sentiment._make_client`.
- **TDD.** The plan is written in red-green-refactor order: every task starts with a failing test, then minimal implementation. Follow that order during execution.
- **User owns git.** The plan deliberately contains no git commands. Do not run `git init`, write `.gitignore`, or create commits — the user handles version control.

## Out of Scope (v1)

Explicitly excluded from this project. If the user requests any of these, treat it as a spec change and confirm before implementing:

- Concurrency / async API calls.
- Partial-results / `--continue-on-error` mode.
- Multiple input formats (CSV only).
- Multiple output formats (JSON only).
- Verbose / debug logging mode.
- Configurable model via flag.
- README.md.
- Automated smoke-test step (manual verification is owned by the user).

## Reference

- Spec: `SPECS.md`
- Implementation plan: `PLAN.md`
