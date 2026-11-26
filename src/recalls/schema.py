"""Pydantic schema for LLM extraction from FDA drug recall reasons.

`RecallExtraction` is the contract for the model's JSON output. Validation is
stricter than "is it JSON": categories are closed sets, confidence is bounded,
and the evidence span must be copied verbatim from the source text (a cheap
hallucination check).

On Databricks the same rules run as Spark column expressions (validate.py), so
they scale with the data; tests check that both agree.
"""

from __future__ import annotations

import json
import re
from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

# v2: prompt sent as a single ai_query request instead of system + user messages.
PROMPT_VERSION = "v2"

RootCause = Literal[
    "microbial_contamination",
    "particulate_or_foreign_matter",
    "sterility_assurance",
    "cgmp_deviation",
    "impurity_or_degradant",
    "potency_or_assay",
    "dissolution",
    "labeling_or_packaging",
    "product_mix_up",
    "stability",
    "container_closure",
    "unapproved_drug",
    "other",
]

DosageForm = Literal[
    "tablet",
    "capsule",
    "injectable",
    "oral_liquid",
    "topical",
    "ophthalmic",
    "inhalation",
    "transdermal",
    "other",
    "unknown",
]

ROOT_CAUSES: tuple[str, ...] = get_args(RootCause)
DOSAGE_FORMS: tuple[str, ...] = get_args(DosageForm)

_NULL_STRINGS = {"", "none", "null", "n/a", "na", "unknown", "not specified"}

# Field limits, shared with the Spark validator in validate.py.
CONTAMINANT_MAX = 120
EVIDENCE_MIN, EVIDENCE_MAX = 5, 300


def normalise(text: str) -> str:
    """Lower-case, collapse whitespace, strip surrounding quotes/punctuation."""
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text.strip(" \"'.,;:")


class RecallExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root_cause: RootCause = Field(description="Primary reason category for the recall")
    contaminant: Optional[str] = Field(
        default=None,
        max_length=CONTAMINANT_MAX,
        description="Named organism or substance if one is stated (e.g. 'Burkholderia cepacia', 'NDMA'), else null",
    )
    dosage_form: DosageForm = Field(description="Dosage form of the recalled product")
    is_sterile_product: Optional[bool] = Field(
        default=None, description="True if the product is meant to be sterile (injectables, ophthalmics), null if unclear"
    )
    evidence: str = Field(
        min_length=EVIDENCE_MIN,
        max_length=EVIDENCE_MAX,
        description="Short span copied verbatim from reason_for_recall that supports root_cause",
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Self-reported confidence in root_cause, 0-1")

    @field_validator("contaminant", mode="before")
    @classmethod
    def null_like_to_none(cls, v):
        if isinstance(v, str) and v.strip().lower() in _NULL_STRINGS:
            return None
        return v

    @field_validator("evidence")
    @classmethod
    def evidence_is_grounded(cls, v: str, info: ValidationInfo) -> str:
        source = (info.context or {}).get("source_text")
        if source is not None and normalise(v) not in normalise(source):
            raise ValueError("evidence must be copied verbatim from reason_for_recall")
        return v

    @model_validator(mode="after")
    def sterility_consistency(self) -> "RecallExtraction":
        if self.root_cause == "sterility_assurance" and self.is_sterile_product is False:
            raise ValueError("root_cause 'sterility_assurance' contradicts is_sterile_product=false")
        return self


FIELDS: tuple[str, ...] = tuple(RecallExtraction.model_fields)


def response_format(kind: str = "json_schema") -> str:
    """`responseFormat` argument for ai_query. `json_schema` constrains decoding to the
    closed category sets; `json_object` only forces valid JSON, for endpoints that don't
    support schemas. Kept free of single quotes so it can be inlined as a SQL literal."""
    if kind == "json_object":
        return json.dumps({"type": "json_object"})
    if kind != "json_schema":
        raise ValueError(f"unknown response format: {kind}")
    schema = {
        "type": "object",
        "properties": {
            "root_cause": {"type": "string", "enum": list(ROOT_CAUSES)},
            "contaminant": {"type": ["string", "null"]},
            "dosage_form": {"type": "string", "enum": list(DOSAGE_FORMS)},
            "is_sterile_product": {"type": ["boolean", "null"]},
            "evidence": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": list(FIELDS),
        "additionalProperties": False,
    }
    return json.dumps({"type": "json_schema", "json_schema": {"name": "recall_extraction", "schema": schema, "strict": True}})
