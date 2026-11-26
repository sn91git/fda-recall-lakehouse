"""Builds the ai_query call used by the extraction notebook.

ai_query is a Databricks SQL function: Spark sends each row's request to the
serving endpoint, in parallel across the cluster, and returns the responses as
a column. Its arguments must be literals, so the call is assembled as SQL text.
"""

from __future__ import annotations

import re

from .schema import response_format

_ENDPOINT = re.compile(r"^[A-Za-z0-9_.-]+$")


def ai_query_sql(endpoint: str, request_col: str, response_format_kind: str | None = "json_schema", max_tokens: int = 1000) -> str:
    """SQL expression returning STRUCT<result STRING, errorMessage STRING>.
    failOnError => false keeps one bad row (rate limit, timeout) from failing the
    whole query: its error lands in errorMessage instead."""
    if not _ENDPOINT.match(endpoint):
        raise ValueError(f"invalid endpoint name: {endpoint!r}")
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", request_col):
        raise ValueError(f"invalid column name: {request_col!r}")
    args = [
        f"'{endpoint}'",
        request_col,
        f"modelParameters => named_struct('max_tokens', {int(max_tokens)}, 'temperature', 0.0)",
        "failOnError => false",
    ]
    if response_format_kind:
        fmt = response_format(response_format_kind)
        assert "'" not in fmt and "\\" not in fmt
        args.insert(2, f"responseFormat => '{fmt}'")
    return f"ai_query({', '.join(args)})"
