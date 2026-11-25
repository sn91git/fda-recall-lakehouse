from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from recalls.transforms import clean_recalls, quality_report, read_raw

FIXTURE = str(Path(__file__).parent / "fixtures" / "drug_enforcement_sample.json")


@pytest.fixture(scope="session")
def spark():
    s = (
        SparkSession.builder.master("local[1]")
        .appName("tests")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield s
    s.stop()


@pytest.fixture(scope="session")
def bronze(spark):
    return read_raw(spark, FIXTURE)


def test_bronze_explodes_results_and_tracks_source(bronze):
    assert bronze.count() == 5
    assert {"_source_file", "_ingested_at", "reason_for_recall"} <= set(bronze.columns)
    assert bronze.first()["_source_file"].endswith("drug_enforcement_sample.json")


def test_silver_dedupes_and_drops_blank_ids(bronze):
    silver = clean_recalls(bronze)
    rows = {r["recall_number"]: r for r in silver.collect()}
    assert set(rows) == {"D-0001-2026", "D-0002-2026", "D-0004-2026"}
    # latest report wins for the duplicated recall
    assert rows["D-0001-2026"]["status"] == "Terminated"


def test_silver_types_and_derived_columns(bronze):
    rows = {r["recall_number"]: r for r in clean_recalls(bronze).collect()}
    r1 = rows["D-0002-2026"]
    assert str(r1["recall_initiation_date"]) == "2026-03-02"
    assert r1["classification_level"] == 1
    assert r1["event_id"] == 90002
    assert len(r1["reason_hash"]) == 64
    r4 = rows["D-0004-2026"]
    assert r4["classification_level"] is None  # "Not Yet Classified"
    assert r4["recall_initiation_date"] is None  # empty string -> null
    assert r4["recall_year"] == 2026  # falls back to report_date
    assert r4["city"] is None  # column missing in record -> null


def test_quality_report(bronze):
    q = quality_report(clean_recalls(bronze))
    assert q["rows"] == q["distinct_recall_numbers"] == 3
    assert q["unclassified"] == 1
