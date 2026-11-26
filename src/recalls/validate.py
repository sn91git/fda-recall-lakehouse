"""The RecallExtraction rules as Spark column expressions.

Runs on the executors as plain SQL, so validating ai_query output scales with
the cluster and needs no Python UDF (and no access to this package on the
workers). tests/test_validate.py checks it agrees with the Pydantic model.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from .schema import CONTAMINANT_MAX, DOSAGE_FORMS, EVIDENCE_MAX, EVIDENCE_MIN, FIELDS, ROOT_CAUSES, _NULL_STRINGS

RESPONSE_DDL = (
    "root_cause STRING, contaminant STRING, dosage_form STRING, "
    "is_sterile_product BOOLEAN, evidence STRING, confidence DOUBLE"
)


def normalise(c: Column) -> Column:
    """Same as schema.normalise: collapse whitespace, lower-case, strip quotes/punctuation."""
    collapsed = F.lower(F.trim(F.regexp_replace(c, r"\s+", " ")))
    return F.regexp_replace(collapsed, r"""^[ "'.,;:]+|[ "'.,;:]+$""", "")


def _in(c: Column, values: tuple[str, ...]) -> Column:
    return F.coalesce(c.isin(*values), F.lit(False))


def validate_responses(df: DataFrame, raw: str = "raw_response", source: str = "reason_for_recall") -> DataFrame:
    """Parse and validate model output. Adds the extraction fields plus
    `validation_error`, which is null when the row is valid. Only the first
    failing rule is reported; that is enough for the repair prompt."""
    # Tolerates markdown fences and prose around the object.
    json_text = F.nullif(F.regexp_extract(F.col(raw), r"(?s)\{.*\}", 0), F.lit(""))
    parsed = F.from_json(json_text, RESPONSE_DDL)
    keys = F.json_object_keys(json_text)  # null when the text is not a JSON object
    extra = F.array_except(keys, F.array(*[F.lit(f) for f in FIELDS]))

    contaminant = parsed["contaminant"]
    contaminant = F.when(F.lower(F.trim(contaminant)).isin(*_NULL_STRINGS), None).otherwise(contaminant)
    root_cause, dosage_form = parsed["root_cause"], parsed["dosage_form"]
    evidence, confidence, sterile = parsed["evidence"], parsed["confidence"], parsed["is_sterile_product"]

    error = (
        F.when(keys.isNull(), "JSONDecodeError: no JSON object in response")
        .when(F.size(extra) > 0, F.concat(F.lit("extra fields not permitted: "), F.array_join(extra, ", ")))
        .when(~_in(root_cause, ROOT_CAUSES), f"root_cause: must be one of {', '.join(ROOT_CAUSES)}")
        .when(~_in(dosage_form, DOSAGE_FORMS), f"dosage_form: must be one of {', '.join(DOSAGE_FORMS)}")
        .when(
            evidence.isNull() | ~F.length(evidence).between(EVIDENCE_MIN, EVIDENCE_MAX),
            f"evidence: required, {EVIDENCE_MIN}-{EVIDENCE_MAX} characters",
        )
        .when(F.length(contaminant) > CONTAMINANT_MAX, f"contaminant: at most {CONTAMINANT_MAX} characters")
        .when(confidence.isNull() | ~confidence.between(0.0, 1.0), "confidence: required, a number from 0 to 1")
        .when(
            ~normalise(F.col(source)).contains(normalise(evidence)),
            "evidence: must be copied verbatim from reason_for_recall",
        )
        .when(
            (root_cause == "sterility_assurance") & (sterile == F.lit(False)),
            "root_cause 'sterility_assurance' contradicts is_sterile_product=false",
        )
    )

    return df.select(
        "*",
        root_cause.alias("root_cause"),
        contaminant.alias("contaminant"),
        dosage_form.alias("dosage_form"),
        sterile.alias("is_sterile_product"),
        evidence.alias("evidence"),
        confidence.alias("confidence"),
        error.alias("validation_error"),
    )
