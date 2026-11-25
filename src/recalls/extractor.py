"""LLM extraction with validation, repair retries and error capture.

Works with any OpenAI-compatible client (in Databricks: the workspace's
Foundation Model API endpoints). The client is injected, so the logic is
unit-tested locally with a fake client.

Failure handling:
- Invalid JSON / schema violations -> the validation error is sent back to
  the model as a repair prompt (up to `max_attempts`).
- 429 / 5xx / timeouts -> exponential backoff, then retry.
- Other 4xx (bad endpoint name, bad request) -> fail fast, no retry.
- Anything that still fails is returned with ok=False so the caller can
  quarantine it instead of dropping it silently.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Optional

from pydantic import ValidationError

from .prompt import build_messages
from .schema import PROMPT_VERSION, RecallExtraction

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class ExtractionResult:
    recall_number: str
    reason_hash: str
    ok: bool
    extraction: Optional[dict]
    error: Optional[str]
    raw_response: Optional[str]
    attempts: int
    model: str
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


def parse_json(raw: str) -> Any:
    """Parse model output, tolerating markdown fences and leading/trailing prose."""
    text = _FENCE.sub("", raw.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def _short_error(e: Exception, limit: int = 600) -> str:
    if isinstance(e, ValidationError):
        msg = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'object'}: {err['msg']}" for err in e.errors())
    else:
        msg = str(e)
    return f"{type(e).__name__}: {msg}"[:limit]


def _is_retryable_api_error(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    if status is None:  # timeouts, connection errors
        return True
    return status == 429 or status >= 500


def extract_one(
    client,
    model: str,
    recall_number: str,
    reason_hash: str,
    reason_for_recall: str,
    product_description: Optional[str],
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> ExtractionResult:
    messages = build_messages(reason_for_recall, product_description)
    raw: Optional[str] = None
    last_error: Optional[str] = None

    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=0.0, max_tokens=500
            )
            raw = resp.choices[0].message.content or ""
        except Exception as e:  # API-level failure
            last_error = _short_error(e)
            if not _is_retryable_api_error(e) or attempt == max_attempts:
                return ExtractionResult(recall_number, reason_hash, False, None, last_error, raw, attempt, model)
            sleep(backoff_seconds * 2 ** (attempt - 1))
            continue

        try:
            data = parse_json(raw)
            parsed = RecallExtraction.model_validate(data, context={"source_text": reason_for_recall})
            return ExtractionResult(recall_number, reason_hash, True, parsed.model_dump(), None, raw, attempt, model)
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as e:
            last_error = _short_error(e)
            # Repair turn: show the model its own output and what was wrong with it.
            messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"Your output was invalid: {last_error}\nReturn only the corrected JSON object.",
                },
            ]

    return ExtractionResult(recall_number, reason_hash, False, None, last_error, raw, max_attempts, model)


def extract_batch(
    client,
    model: str,
    rows: Iterable[dict],
    max_workers: int = 4,
    progress_every: int = 25,
    **kwargs,
) -> list[ExtractionResult]:
    """Run extract_one concurrently. Each row needs recall_number, reason_hash,
    reason_for_recall and product_description."""
    rows = list(rows)
    results: list[ExtractionResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                extract_one,
                client,
                model,
                r["recall_number"],
                r["reason_hash"],
                r["reason_for_recall"],
                r.get("product_description"),
                **kwargs,
            )
            for r in rows
        ]
        for i, fut in enumerate(as_completed(futures), start=1):
            results.append(fut.result())
            if progress_every and i % progress_every == 0:
                n_ok = sum(r.ok for r in results)
                print(f"{i}/{len(rows)} done, {n_ok} valid")
    return results
