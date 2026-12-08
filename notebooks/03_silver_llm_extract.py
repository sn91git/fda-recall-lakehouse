# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 · Silver: LLM extraction of recall root causes
# MAGIC Classifies `reason_for_recall` with `ai_query`, so Spark sends the requests to a Databricks-hosted LLM
# MAGIC in parallel across the cluster instead of one at a time from the driver.
# MAGIC
# MAGIC Every answer is validated in Spark SQL against the `RecallExtraction` rules (closed categories, bounded
# MAGIC confidence, evidence copied verbatim from the source). Rows that fail get a repair pass: the prompt plus
# MAGIC their invalid output and the error. Anything still failing goes to a quarantine table.
# MAGIC
# MAGIC Each pass's raw responses are written to `silver_extraction_attempts` before validation. `ai_query` is not
# MAGIC deterministic, so reading a DataFrame twice would call the model twice.
# MAGIC
# MAGIC **Incremental:** only recalls without an extraction for the current `reason_hash` + `prompt_version` + model
# MAGIC are sent, so re-running costs nothing unless the text, the prompt or the model changed.

# COMMAND ----------

# MAGIC %pip install -q "pydantic>=2.6"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

import time
import uuid

from pyspark.sql import Window
from pyspark.sql import functions as F

from recalls.llm import ai_query_sql
from recalls.prompt import prompt_column, repair_prompt_column
from recalls.schema import PROMPT_VERSION
from recalls.validate import validate_responses

dbutils.widgets.text("catalog", "fda_recall_analysis")
dbutils.widgets.text("schema", "fda_recalls")
dbutils.widgets.text("endpoint", "databricks-meta-llama-3-3-70b-instruct")
dbutils.widgets.text("limit", "200")  # 0 = every pending recall
dbutils.widgets.text("max_attempts", "3")
dbutils.widgets.text("max_tokens", "1000")
dbutils.widgets.dropdown("response_format", "json_schema", ["json_schema", "json_object", "none"])

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
ENDPOINT = dbutils.widgets.get("endpoint")
LIMIT = int(dbutils.widgets.get("limit"))
MAX_ATTEMPTS = int(dbutils.widgets.get("max_attempts"))
MAX_TOKENS = int(dbutils.widgets.get("max_tokens"))
RESPONSE_FORMAT = None if dbutils.widgets.get("response_format") == "none" else dbutils.widgets.get("response_format")

SILVER = f"{CATALOG}.{SCHEMA}.silver_recalls"
EXTRACTIONS = f"{CATALOG}.{SCHEMA}.silver_recall_extractions"
ERRORS = f"{CATALOG}.{SCHEMA}.silver_extraction_errors"
QUEUE = f"{CATALOG}.{SCHEMA}.silver_extraction_queue"
ATTEMPTS = f"{CATALOG}.{SCHEMA}.silver_extraction_attempts"

RUN_ID = str(uuid.uuid4())
AI_QUERY = ai_query_sql(ENDPOINT, "request", RESPONSE_FORMAT, MAX_TOKENS)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Tables

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {EXTRACTIONS} (
  recall_number      STRING NOT NULL,
  reason_hash        STRING,
  root_cause         STRING,
  contaminant        STRING,
  dosage_form        STRING,
  is_sterile_product BOOLEAN,
  evidence           STRING,
  confidence         DOUBLE,
  attempts           INT,
  model              STRING,
  prompt_version     STRING,
  extracted_at       TIMESTAMP
) COMMENT 'LLM-extracted recall root causes, schema-validated (silver)'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ERRORS} (
  recall_number  STRING,
  reason_hash    STRING,
  error          STRING,
  raw_response   STRING,
  attempts       INT,
  model          STRING,
  prompt_version STRING,
  failed_at      TIMESTAMP
) COMMENT 'Quarantine: extractions that failed validation or the API call'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {ATTEMPTS} (
  run_id        STRING,
  attempt       INT,
  recall_number STRING,
  reason_hash   STRING,
  raw_response  STRING,
  api_error     STRING,
  model         STRING,
  requested_at  TIMESTAMP
) COMMENT 'Every raw ai_query response, per run and attempt, before validation'
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Smoke test
# MAGIC One cheap call to check the endpoint name and the response format before sending the batch.
# MAGIC If it fails on `responseFormat`, set the `response_format` widget to `json_object` or `none`.

# COMMAND ----------

probe = spark.createDataFrame(
    [("D-SMOKE", "Lack of Assurance of Sterility", "Artificial tears eye drops, 15 mL")],
    "recall_number STRING, reason_for_recall STRING, product_description STRING",
).withColumn("request", prompt_column())
smoke = probe.select(F.expr(AI_QUERY).alias("r")).first()["r"]
print(ENDPOINT, "->", smoke)
assert smoke["errorMessage"] is None, smoke["errorMessage"]

# COMMAND ----------

# MAGIC %md
# MAGIC ### Queue: recalls not yet extracted (newest first)
# MAGIC Written to a table so every pass works on exactly the same rows.

# COMMAND ----------

# A recall is done only if it has an extraction for its current text, this prompt version and this model.
done = (
    spark.table(EXTRACTIONS)
    .filter((F.col("prompt_version") == PROMPT_VERSION) & (F.col("model") == ENDPOINT))
    .select("recall_number", "reason_hash")
)

todo = (
    spark.table(SILVER)
    .filter(F.col("reason_for_recall").isNotNull())
    .join(done, ["recall_number", "reason_hash"], "left_anti")
    .orderBy(F.col("report_date").desc(), "recall_number")
    .select("recall_number", "reason_hash", "reason_for_recall", "product_description")
)
if LIMIT > 0:
    todo = todo.limit(LIMIT)

todo.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(QUEUE)
queue = spark.table(QUEUE).withColumn("prompt", prompt_column())
print(f"{queue.count():,} recalls to extract")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Extract: one distributed `ai_query` pass per attempt

# COMMAND ----------


def checked(attempt: int):
    """Validated responses for one attempt of this run, joined back to their source text."""
    responses = spark.table(ATTEMPTS).filter((F.col("run_id") == RUN_ID) & (F.col("attempt") == attempt))
    joined = responses.join(queue.select("recall_number", "reason_for_recall", "prompt"), "recall_number")
    return validate_responses(joined).withColumn(
        "error", F.coalesce(F.concat(F.lit("API error: "), F.col("api_error")), F.col("validation_error"))
    )


pending = queue.withColumn("request", F.col("prompt"))
for attempt in range(1, MAX_ATTEMPTS + 1):
    n = pending.count()
    if n == 0:
        break
    start = time.time()
    (
        pending.select("recall_number", "reason_hash", F.expr(AI_QUERY).alias("resp"))
        .select(
            F.lit(RUN_ID).alias("run_id"),
            F.lit(attempt).alias("attempt"),
            "recall_number",
            "reason_hash",
            F.col("resp.result").alias("raw_response"),
            F.col("resp.errorMessage").alias("api_error"),
            F.lit(ENDPOINT).alias("model"),
            F.current_timestamp().alias("requested_at"),
        )
        .write.mode("append")
        .saveAsTable(ATTEMPTS)
    )
    failed = checked(attempt).filter(F.col("error").isNotNull())
    n_failed = failed.count()
    print(f"attempt {attempt}: {n:,} sent, {n - n_failed:,} valid, {n_failed:,} failed ({time.time() - start:.0f}s)")
    pending = failed.withColumn("request", repair_prompt_column(error="error")).select(
        "recall_number", "reason_hash", "request"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write: MERGE valid rows, append failures to quarantine
# MAGIC A recall stops at its first valid attempt, so its last attempt decides the outcome.

# COMMAND ----------

all_attempts = None
for attempt in range(1, MAX_ATTEMPTS + 1):
    c = checked(attempt)
    all_attempts = c if all_attempts is None else all_attempts.unionByName(c)

latest = Window.partitionBy("recall_number").orderBy(F.col("attempt").desc())
final = all_attempts.withColumn("_rn", F.row_number().over(latest)).filter("_rn = 1").drop("_rn")

(
    final.filter(F.col("error").isNull())
    .select(
        "recall_number", "reason_hash", "root_cause", "contaminant", "dosage_form", "is_sterile_product",
        "evidence", "confidence",
        F.col("attempt").alias("attempts"),
        "model",
        F.lit(PROMPT_VERSION).alias("prompt_version"),
        F.current_timestamp().alias("extracted_at"),
    )
    .createOrReplaceTempView("new_extractions")
)
spark.sql(f"""
    MERGE INTO {EXTRACTIONS} t
    USING new_extractions s
    ON t.recall_number = s.recall_number
    WHEN MATCHED THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")

(
    final.filter(F.col("error").isNotNull())
    .select(
        "recall_number", "reason_hash", "error", "raw_response",
        F.col("attempt").alias("attempts"),
        "model",
        F.lit(PROMPT_VERSION).alias("prompt_version"),
        F.current_timestamp().alias("failed_at"),
    )
    .write.mode("append")
    .saveAsTable(ERRORS)
)

summary = final.agg(
    F.count("*").alias("recalls"),
    F.sum(F.col("error").isNull().cast("int")).alias("valid"),
    F.sum(F.col("error").isNotNull().cast("int")).alias("failed"),
).first()
print(f"run {RUN_ID}: {summary['recalls']:,} recalls, {summary['valid']:,} valid, {summary['failed']:,} quarantined")

# COMMAND ----------

display(spark.table(EXTRACTIONS).orderBy(F.col("extracted_at").desc()).limit(20))

# COMMAND ----------

display(spark.table(ERRORS).filter(F.col("prompt_version") == PROMPT_VERSION).orderBy(F.col("failed_at").desc()).limit(20))
