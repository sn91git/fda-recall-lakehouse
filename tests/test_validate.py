import json
import re

import pytest
from pydantic import ValidationError
from pyspark.sql import functions as F

from recalls.llm import ai_query_sql
from recalls.prompt import SYSTEM_PROMPT, prompt_column, repair_prompt_column
from recalls.schema import FIELDS, RecallExtraction, response_format
from recalls.validate import validate_responses

REASON = "CGMP Deviations: detection of N-Nitrosodimethylamine (NDMA) impurity above the acceptable intake limit."

VALID = {
    "root_cause": "impurity_or_degradant",
    "contaminant": "NDMA",
    "dosage_form": "tablet",
    "is_sterile_product": False,
    "evidence": "detection of N-Nitrosodimethylamine (NDMA) impurity",
    "confidence": 0.93,
}

# (name, raw model output, valid?)
CASES = [
    ("valid", json.dumps(VALID), True),
    ("fenced with prose", "Here you go:\n```json\n" + json.dumps(VALID) + "\n```", True),
    ("evidence differs only in case and spacing", json.dumps(dict(VALID, evidence="Detection of  N-Nitrosodimethylamine (NDMA)")), True),
    ("null-like contaminant", json.dumps(dict(VALID, contaminant="N/A")), True),
    ("null contaminant and sterility", json.dumps(dict(VALID, contaminant=None, is_sterile_product=None)), True),
    ("invalid category", json.dumps(dict(VALID, root_cause="nitrosamine")), False),
    ("invalid dosage form", json.dumps(dict(VALID, dosage_form="pill")), False),
    ("ungrounded evidence", json.dumps(dict(VALID, evidence="tablets were found to contain glass particles")), False),
    ("evidence too short", json.dumps(dict(VALID, evidence="NDMA")), False),
    ("confidence above 1", json.dumps(dict(VALID, confidence=1.5)), False),
    ("missing field", json.dumps({k: v for k, v in VALID.items() if k != "confidence"}), False),
    ("extra field", json.dumps(dict(VALID, severity="high")), False),
    ("sterility contradiction", json.dumps(dict(VALID, root_cause="sterility_assurance", is_sterile_product=False)), False),
    ("contaminant too long", json.dumps(dict(VALID, contaminant="x" * 121)), False),
    ("not json", "I could not find a root cause.", False),
]


def pydantic_ok(raw: str) -> bool:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return False
    try:
        RecallExtraction.model_validate(json.loads(match.group(0)), context={"source_text": REASON})
        return True
    except (ValidationError, ValueError):
        return False


@pytest.fixture(scope="module")
def validated(spark):
    df = spark.createDataFrame([(name, raw, REASON) for name, raw, _ in CASES], "name STRING, raw_response STRING, reason_for_recall STRING")
    return {r["name"]: r for r in validate_responses(df).collect()}


@pytest.mark.parametrize("name,raw,expected", CASES, ids=[c[0] for c in CASES])
def test_spark_validator_agrees_with_pydantic(validated, name, raw, expected):
    assert pydantic_ok(raw) is expected
    row = validated[name]
    assert (row["validation_error"] is None) is expected, row["validation_error"]


def test_valid_row_fields_are_parsed(validated):
    row = validated["null-like contaminant"]
    assert row["root_cause"] == "impurity_or_degradant"
    assert row["contaminant"] is None
    assert row["confidence"] == pytest.approx(0.93)


def test_error_messages_name_the_problem(validated):
    assert "root_cause" in validated["invalid category"]["validation_error"]
    assert "verbatim" in validated["ungrounded evidence"]["validation_error"]
    assert "severity" in validated["extra field"]["validation_error"]


def test_prompts(spark):
    df = spark.createDataFrame([(" Glass found ", None, "{bad}", "root_cause: must be one of ...")],
                               "reason_for_recall STRING, product_description STRING, raw_response STRING, validation_error STRING")
    df = df.withColumn("prompt", prompt_column())
    row = df.withColumn("repair", repair_prompt_column()).first()
    assert row["prompt"].startswith(SYSTEM_PROMPT)
    assert "reason_for_recall:\nGlass found\n" in row["prompt"]
    assert row["repair"].startswith(row["prompt"])
    assert "{bad}" in row["repair"] and "must be one of" in row["repair"]
    # API error, no output: the original prompt is resent unchanged
    no_output = df.withColumn("raw_response", F.lit(None).cast("string"))
    assert no_output.select(repair_prompt_column().alias("r")).first()["r"] == row["prompt"]


def test_response_format_matches_schema():
    fmt = json.loads(response_format())
    schema = fmt["json_schema"]["schema"]
    assert tuple(schema["required"]) == FIELDS == tuple(schema["properties"])
    assert json.loads(response_format("json_object")) == {"type": "json_object"}


def test_ai_query_sql():
    sql = ai_query_sql("databricks-gpt-oss-20b", "request", "json_schema", 800)
    assert sql.startswith("ai_query('databricks-gpt-oss-20b', request, responseFormat => '{")
    assert "'max_tokens', 800" in sql and "failOnError => false" in sql
    assert "responseFormat" not in ai_query_sql("m", "request", None)
    with pytest.raises(ValueError):
        ai_query_sql("x'; DROP TABLE t; --", "request")
