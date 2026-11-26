"""Prompt for the silver-layer extraction step, built as Spark columns for ai_query."""

from __future__ import annotations

import json

from pyspark.sql import Column
from pyspark.sql import functions as F

from .schema import RecallExtraction

CATEGORY_GUIDE = """\
root_cause categories:
- microbial_contamination: bacteria, yeast, mould or other microbes found or suspected
- particulate_or_foreign_matter: particles, glass, metal, fibres or other foreign material
- sterility_assurance: lack of sterility assurance, failed sterility test, aseptic process issues
- cgmp_deviation: general Current Good Manufacturing Practice failures not covered elsewhere
- impurity_or_degradant: impurities, nitrosamines (e.g. NDMA, NDEA), benzene, degradation products
- potency_or_assay: superpotent, subpotent, out-of-spec assay results
- dissolution: failed dissolution specifications
- labeling_or_packaging: wrong or missing labels, incorrect strength on label, packaging errors
- product_mix_up: wrong product or strength in the container, tablets of another drug
- stability: failed or missing stability data, short expiry
- container_closure: leaking, cracked or defective containers, seals or closures
- unapproved_drug: marketed without an approved application, undeclared active ingredients
- other: none of the above
"""

SYSTEM_PROMPT = f"""You extract structured data from US FDA drug recall enforcement reports.
Return ONLY a JSON object, no prose and no markdown fences, matching this JSON schema:

{json.dumps(RecallExtraction.model_json_schema(), indent=2)}

{CATEGORY_GUIDE}
Rules:
- Base root_cause on reason_for_recall; use product_description only for dosage_form and sterility.
- evidence must be a short span copied character-for-character from reason_for_recall.
- If no specific organism or substance is named, contaminant is null.
- Pick the single most specific root_cause; use 'other' only as a last resort.
"""


def prompt_column(reason: str = "reason_for_recall", product: str = "product_description") -> Column:
    """ai_query takes one request string per row, so the instructions and the record
    are sent together."""
    return F.concat(
        F.lit(SYSTEM_PROMPT + "\nreason_for_recall:\n"),
        F.trim(F.col(reason)),
        F.lit("\n\nproduct_description:\n"),
        F.substring(F.trim(F.coalesce(F.col(product), F.lit(""))), 1, 1500),
    )


def repair_prompt_column(
    prompt: str = "prompt", raw: str = "raw_response", error: str = "validation_error"
) -> Column:
    """Repair request: the original prompt plus the model's invalid output and what
    was wrong with it. Rows with no output (API errors) just resend the prompt."""
    return F.when(F.col(raw).isNull(), F.col(prompt)).otherwise(
        F.concat(
            F.col(prompt),
            F.lit("\n\nYour previous output was:\n"),
            F.col(raw),
            F.lit("\n\nIt was invalid: "),
            F.col(error),
            F.lit("\nReturn only the corrected JSON object."),
        )
    )
