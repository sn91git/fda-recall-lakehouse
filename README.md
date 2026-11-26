# FDA drug recall lakehouse

A small medallion pipeline on Databricks that turns US FDA drug recall enforcement reports into
analysis-ready Delta tables. The interesting step is in silver: free-text recall reasons are
classified by an LLM, and the output is accepted only if it passes a Pydantic schema, including a
check that the cited evidence really appears in the source text.

Personal learning project, built on Databricks Free Edition (November 2026).

```mermaid
flowchart LR
    A[openFDA bulk JSON<br/>UC volume] --> B[bronze_drug_enforcement<br/>raw reports]
    B --> C[silver_recalls<br/>typed, de-duplicated]
    C --> D{LLM extraction<br/>+ Pydantic validation}
    D -->|valid| E[silver_recall_extractions]
    D -->|invalid after retries| F[silver_extraction_errors<br/>quarantine]
    C --> G[gold tables]
    E --> G
    F --> G
```

## Tables

| Layer  | Table | What it holds |
|--------|-------|---------------|
| Bronze | `bronze_drug_enforcement` | One row per report as delivered, plus `_source_file` and `_ingested_at`. Full refresh: the bulk file is a complete snapshot. |
| Silver | `silver_recalls` | Trimmed strings, parsed dates, latest report per `recall_number`, `classification_level`, `recall_year`, `reason_hash`. |
| Silver | `silver_recall_extractions` | Root cause, contaminant, dosage form, sterility, evidence span, confidence, plus model, prompt version and attempt count. |
| Silver | `silver_extraction_errors` | Failed extractions with the error and the raw model response. |
| Silver | `silver_extraction_attempts` | Every raw `ai_query` response per run and attempt, written before validation. |
| Silver | `silver_extraction_queue` | The recalls selected for the current run. |
| Gold   | `gold_recalls_by_year` | Volume, severity, share voluntary, days from initiation to report. |
| Gold   | `gold_root_cause_trends` | Root causes per year and classification. |
| Gold   | `gold_firm_profile` | Per firm: recalls, Class I count, most common root cause. |
| Gold   | `gold_extraction_quality` | Success rate, average retries, confidence and share of `other`, per model and prompt version. |

## The extraction step

The LLM calls run through Databricks' `ai_query()` SQL function, so Spark sends them to the serving
endpoint in parallel across the cluster. `src/recalls/` holds the logic as plain PySpark and Pydantic,
unit-tested locally:

- **`schema.py`**: `RecallExtraction` with closed category sets (`Literal`), bounded confidence and
  `extra="forbid"`. A validator checks that `evidence` is a verbatim span of `reason_for_recall`.
  A cross-field rule rejects a sterility root cause on a product marked non-sterile. It also builds the
  JSON schema passed to `ai_query` as `responseFormat`.
- **`validate.py`**: the same rules as Spark column expressions, so validation runs distributed with no
  Python UDF. Tests check that it agrees with the Pydantic model case by case.
- **`llm.py`** and **`prompt.py`**: build the `ai_query` call and the prompt columns. `failOnError => false`
  keeps a single rate-limited or timed-out row from failing the whole query.
- **Repair passes**: rows that fail validation are sent again with their invalid output and the error,
  up to `max_attempts`. Anything still invalid goes to the quarantine table instead of being dropped.
- **Responses are stored before validation**: `ai_query` is not deterministic, so each pass is written to
  `silver_extraction_attempts` and read back, instead of re-evaluating a DataFrame and calling the model twice.
- **Incremental and versioned**: a recall is sent only if no extraction exists for its current
  `reason_hash` and `PROMPT_VERSION`. Re-runs are free unless the text or the prompt changes, and a prompt
  change re-processes everything under the new version.
- **No external API key**: the notebook uses the workspace's own Foundation Model API endpoints.

## Run it

1. Create a Databricks Free Edition workspace and add this repo under **Workspace → Create → Git folder**.
2. Run `notebooks/00_setup`. It creates `fda_recall_analysis.fda_recalls` and a `raw` volume, tries to download the
   openFDA file, and lists the serving endpoints. If the download is blocked, download
   `drug-enforcement-0001-of-0001.json.zip` from [openFDA](https://open.fda.gov/apis/drug/enforcement/download/),
   unzip it and upload the JSON to the volume.
3. Run `01_bronze_ingest` and then `02_silver_clean`.
4. Run `03_silver_llm_extract`. Set the `endpoint` widget to a chat model from the list in step 2.
   `limit` defaults to 200; set it to 0 to process every pending recall. If the smoke test fails on
   `responseFormat`, switch the `response_format` widget to `json_object` or `none`.
5. Run `04_gold_marts`.
6. Optional: chain notebooks 01 to 04 as a Databricks Job.

Local tests:

```bash
pip install -r requirements-dev.txt   # needs Java for PySpark
pytest
```

## Design notes and limits

- `ai_query` throughput is bounded by the serving endpoint. Pay-per-token endpoints are rate-limited; a
  provisioned-throughput endpoint is the lever for a full backfill. Many recalls share identical reason
  text, so classifying each distinct reason once would cut the number of calls further.
- Bronze is a full refresh because openFDA publishes complete snapshots. An incremental source would
  use Auto Loader and Lakeflow Declarative Pipelines with expectations instead of notebook asserts.
- The transforms use only PySpark and Delta, so they would port to a Microsoft Fabric lakehouse
  notebook. Only table names and the LLM client would need to change.
- Root-cause labels come from a model, not from FDA. They are useful for trends but are not an
  official classification. A small hand-labelled sample to measure accuracy is the obvious next step.

## Results

<!-- After running: add row counts, extraction success rate from gold_extraction_quality,
     and a screenshot of the root-cause chart. -->

## Data

[openFDA drug enforcement reports](https://open.fda.gov/apis/drug/enforcement/), public domain US
government data. `tests/fixtures/` contains synthetic records in the same shape, not real FDA data.
