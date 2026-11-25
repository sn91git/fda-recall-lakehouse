import json
from types import SimpleNamespace

import pytest

from recalls.extractor import extract_batch, extract_one, parse_json
from recalls.schema import RecallExtraction

REASON = "CGMP Deviations: detection of N-Nitrosodimethylamine (NDMA) impurity above the acceptable intake limit."
PRODUCT = "Metformin Hydrochloride Extended-Release Tablets, 500 mg"

VALID = {
    "root_cause": "impurity_or_degradant",
    "contaminant": "NDMA",
    "dosage_form": "tablet",
    "is_sterile_product": False,
    "evidence": "detection of N-Nitrosodimethylamine (NDMA) impurity",
    "confidence": 0.93,
}


class APIError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class FakeClient:
    """Mimics openai.OpenAI().chat.completions.create with scripted replies.
    Each scripted item is either a string (model output) or an Exception to raise."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


def run(client, **kw):
    return extract_one(client, "test-model", "D-1", "hash", REASON, PRODUCT, sleep=lambda s: None, **kw)


def test_valid_first_try():
    res = run(FakeClient([json.dumps(VALID)]))
    assert res.ok and res.attempts == 1
    assert res.extraction["root_cause"] == "impurity_or_degradant"


def test_fenced_json_with_prose_is_parsed():
    raw = "Here you go:\n```json\n" + json.dumps(VALID) + "\n```"
    assert parse_json(raw)["contaminant"] == "NDMA"
    assert run(FakeClient([raw])).ok


def test_invalid_category_is_repaired_on_retry():
    bad = dict(VALID, root_cause="nitrosamine")
    client = FakeClient([json.dumps(bad), json.dumps(VALID)])
    res = run(client)
    assert res.ok and res.attempts == 2
    repair_turn = client.calls[1]["messages"][-1]["content"]
    assert "root_cause" in repair_turn  # the validation error was fed back to the model


def test_ungrounded_evidence_is_rejected():
    hallucinated = dict(VALID, evidence="tablets were found to contain glass particles")
    res = run(FakeClient([json.dumps(hallucinated)]), max_attempts=2)
    assert not res.ok
    assert "verbatim" in res.error
    assert res.raw_response is not None  # kept for the quarantine table


def test_sterility_contradiction_is_rejected():
    with pytest.raises(ValueError):
        RecallExtraction.model_validate(dict(VALID, root_cause="sterility_assurance", is_sterile_product=False))


def test_null_like_contaminant_becomes_none():
    parsed = RecallExtraction.model_validate(dict(VALID, contaminant="N/A"))
    assert parsed.contaminant is None


def test_extra_fields_are_forbidden():
    res = run(FakeClient([json.dumps(dict(VALID, severity="high"))]), max_attempts=1)
    assert not res.ok


def test_rate_limit_backs_off_then_succeeds():
    sleeps = []
    client = FakeClient([APIError(429), json.dumps(VALID)])
    res = extract_one(client, "m", "D-1", "h", REASON, PRODUCT, sleep=sleeps.append)
    assert res.ok and res.attempts == 2
    assert sleeps == [2.0]


def test_bad_request_fails_fast():
    client = FakeClient([APIError(404)])
    res = run(client)
    assert not res.ok and res.attempts == 1 and len(client.calls) == 1


def test_batch_keeps_failures():
    rows = [
        {"recall_number": f"D-{i}", "reason_hash": "h", "reason_for_recall": REASON, "product_description": PRODUCT}
        for i in range(5)
    ]
    results = extract_batch(FakeClient(["not json"]), "m", rows, max_workers=2, max_attempts=2,
                            sleep=lambda s: None, progress_every=0)
    assert len(results) == 5 and not any(r.ok for r in results)
