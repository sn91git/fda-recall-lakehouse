"""PySpark transformations for the bronze and silver layers.

Kept free of Databricks-specific APIs (dbutils, Unity Catalog names) so they
run unchanged on local Spark for tests, and on any Spark + Delta lakehouse.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

STRING_COLUMNS = [
    "status",
    "recalling_firm",
    "city",
    "state",
    "country",
    "product_type",
    "product_description",
    "product_quantity",
    "reason_for_recall",
    "distribution_pattern",
    "code_info",
    "voluntary_mandated",
    "initial_firm_notification",
]

DATE_COLUMNS = ["recall_initiation_date", "center_classification_date", "report_date", "termination_date"]


def read_raw(spark: SparkSession, path: str) -> DataFrame:
    """Read openFDA JSON files (bulk download or API response: both have a top-level
    `results` array) and explode to one row per enforcement report."""
    raw = spark.read.option("multiLine", True).json(path)
    return (
        raw.select(F.explode("results").alias("r"), F.col("_metadata.file_path").alias("_source_file"))
        .select("r.*", "_source_file")
        .withColumn("_ingested_at", F.current_timestamp())
    )


def _col(df: DataFrame, name: str) -> Column:
    """Column if present, else typed null. openFDA omits fields that are empty everywhere."""
    return F.col(name) if name in df.columns else F.lit(None).cast("string")


def _clean_str(c: Column) -> Column:
    trimmed = F.trim(c)
    return F.when(trimmed == "", None).otherwise(trimmed)


def clean_recalls(bronze: DataFrame) -> DataFrame:
    """Type, clean and de-duplicate enforcement reports (one row per recall_number,
    latest report wins)."""
    cols = [
        _clean_str(_col(bronze, "recall_number")).alias("recall_number"),
        _col(bronze, "event_id").cast("bigint").alias("event_id"),
        _clean_str(_col(bronze, "classification")).alias("classification"),
        *[_clean_str(_col(bronze, c)).alias(c) for c in STRING_COLUMNS],
        *[F.to_date(_col(bronze, c), "yyyyMMdd").alias(c) for c in DATE_COLUMNS],
        _col(bronze, "_ingested_at").alias("_ingested_at"),
    ]
    typed = bronze.select(*cols).filter(F.col("recall_number").isNotNull())

    latest_first = Window.partitionBy("recall_number").orderBy(
        F.col("report_date").desc_nulls_last(), F.col("_ingested_at").desc_nulls_last()
    )
    deduped = (
        typed.withColumn("_rn", F.row_number().over(latest_first)).filter("_rn = 1").drop("_rn")
    )

    return (
        deduped.withColumn(
            "classification_level",
            F.when(F.col("classification") == "Class I", 1)
            .when(F.col("classification") == "Class II", 2)
            .when(F.col("classification") == "Class III", 3),
        )
        .withColumn("recall_year", F.year(F.coalesce("recall_initiation_date", "report_date")))
        # Lets the LLM step re-process a recall only when its reason text changes.
        .withColumn("reason_hash", F.sha2(F.coalesce(F.col("reason_for_recall"), F.lit("")), 256))
    )


def quality_report(silver: DataFrame) -> dict:
    """Basic data-quality counts; the silver notebook asserts on these."""
    row = silver.agg(
        F.count("*").alias("rows"),
        F.countDistinct("recall_number").alias("distinct_recall_numbers"),
        F.sum(F.col("classification_level").isNull().cast("int")).alias("unclassified"),
        F.sum(F.col("reason_for_recall").isNull().cast("int")).alias("missing_reason"),
        F.sum(F.col("report_date").isNull().cast("int")).alias("missing_report_date"),
    ).first()
    return row.asDict()
