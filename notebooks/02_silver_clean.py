# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 · Silver: typed, de-duplicated recalls
# MAGIC Trims strings, parses `YYYYMMDD` dates, keeps the latest report per `recall_number`,
# MAGIC derives `classification_level`, `recall_year` and a `reason_hash` used by the LLM step.

# COMMAND ----------

import os
import sys

sys.path.append(os.path.abspath("../src"))

from recalls.transforms import clean_recalls, quality_report

dbutils.widgets.text("catalog", "fda_recall_analysis")
dbutils.widgets.text("schema", "fda_recalls")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
BRONZE = f"{CATALOG}.{SCHEMA}.bronze_drug_enforcement"
SILVER = f"{CATALOG}.{SCHEMA}.silver_recalls"

# COMMAND ----------

silver = clean_recalls(spark.table(BRONZE))

(
    silver.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(SILVER)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data quality checks

# COMMAND ----------

q = quality_report(spark.table(SILVER))
print(q)

assert q["rows"] > 0, "silver is empty"
assert q["rows"] == q["distinct_recall_numbers"], "recall_number is not unique"
assert q["missing_reason"] / q["rows"] < 0.01, "more than 1% of recalls have no reason_for_recall"

# COMMAND ----------

display(
    spark.sql(f"""
        SELECT classification, count(*) AS n
        FROM {SILVER}
        GROUP BY classification
        ORDER BY n DESC
    """)
)