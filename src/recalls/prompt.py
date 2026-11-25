"""Prompt for the silver-layer extraction step."""

from __future__ import annotations

import json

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


def build_messages(reason_for_recall: str, product_description: str | None) -> list[dict]:
    user = (
        f"reason_for_recall:\n{reason_for_recall.strip()}\n\n"
        f"product_description:\n{(product_description or '').strip()[:1500]}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
