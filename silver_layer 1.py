# Databricks notebook source
# MAGIC %md
# MAGIC # Silver Layer — Rossmann Store Sales
# MAGIC
# MAGIC ## Overview
# MAGIC This notebook implements the **Silver Layer** of the Rossmann Store Sales Medallion Architecture.
# MAGIC It reads raw data from the Bronze layer, applies data quality checks, null handling, deduplication,
# MAGIC categorical normalization, and SCD Type 2 logic before writing clean, enriched data to Silver.
# MAGIC
# MAGIC ## Pipeline Flow
# MAGIC ```
# MAGIC Bronze (Raw)
# MAGIC   → [Cell 1]  Configuration & Bronze Ingestion
# MAGIC   → [Cell 2]  Null Analysis (Store)
# MAGIC   → [Cell 3]  Schema Inspection
# MAGIC   → [Cell 4]  Categorical Value Profiling
# MAGIC   → [Cell 5]  CompetitionDistance Validation
# MAGIC   → [Cell 6]  Store Data Cleaning
# MAGIC   → [Cell 7]  Null Verification
# MAGIC   → [Cell 8]  Duplicate Analysis (Sales)
# MAGIC   → [Cell 9]  Invalid Value Detection (Sales)
# MAGIC   → [Cell 10] Sales Data Type Enforcement
# MAGIC   → [Cell 11] Deduplication (Sales)
# MAGIC   → [Cell 12] Quarantine — Invalid Sales
# MAGIC   → [Cell 13] Metadata Enrichment (Sales)
# MAGIC   → [Cell 14] Write silver_sales
# MAGIC   → [Cell 15] CompetitionDistance Imputation
# MAGIC   → [Cell 16] Promo2 Null Handling
# MAGIC   → [Cell 17] Store Validation & Quarantine
# MAGIC   → [Cell 18] Write silver_store_current (SCD Type 2)
# MAGIC   → [Cell 19] Write silver_store_history (SCD Type 2)
# MAGIC   → [Cell 20] Derived Columns + Broadcast Enrichment
# MAGIC   → [Cell 21] Write silver_sales_enriched
# MAGIC   → [Cell 22] Delta Optimize & ZOrder
# MAGIC   → [Cell 23] Data Quality Validation Gate
# MAGIC ```
# MAGIC
# MAGIC ## Source Tables
# MAGIC | Table | Database |
# MAGIC |-------|----------|
# MAGIC | bronze_sales | rossmann_bronze |
# MAGIC | bronze_store | rossmann_bronze |
# MAGIC
# MAGIC ## Output Tables
# MAGIC | Table | Description |
# MAGIC |-------|-------------|
# MAGIC | silver_sales | Cleaned, deduplicated sales records |
# MAGIC | silver_store_current | Latest store attributes (SCD Type 2 current) |
# MAGIC | silver_store_history | Full store change history (SCD Type 2 history) |
# MAGIC | silver_sales_enriched | Sales joined with store attributes + derived columns |
# MAGIC | quarantine_sales | Invalid sales records for investigation |
# MAGIC | quarantine_store | Invalid store records for investigation |
# MAGIC
# MAGIC ## Notes
# MAGIC - Databricks Free Edition compatible (no OPTIMIZE/ZORDER on serverless)
# MAGIC - Delta Lake used throughout for ACID guarantees
# MAGIC - SCD Type 2 implemented for store dimension
# MAGIC - All quarantined records preserved for audit
# MAGIC

# COMMAND ----------

# ============================================================
# ADLS Gen2 — Direct Access (abfss://)
# Storage Account : datalakedegroup3
# Container       : rossmann-sales
# ============================================================

spark.conf.set(
    "fs.azure.account.key.<STORAGE_ACCOUNT>.dfs.core.windows.net",
    "<REDACTED>"
)

# --- ADLS Base Path ---
ADLS_BASE = "abfss://rossmann-sales@<STORAGE_ACCOUNT>.dfs.core.windows.net"
print(f"ADLS Base : {ADLS_BASE}")

BRONZE_DB = "rossmann_bronze"
SILVER_DB  = "rossmann_silver"

spark.sql(f"""
    CREATE DATABASE IF NOT EXISTS {SILVER_DB}
    LOCATION '{ADLS_BASE}/silver'
""")
print(f"Database ready: {SILVER_DB}")

# Drop stale silver_sales_enriched if it is missing derived columns.
_required_cols = {"Sales_Per_Customer", "Weekend_Flag", "Quarter", "Month_Name"}
if spark.catalog.tableExists(f"{SILVER_DB}.silver_sales_enriched"):
    _existing_cols = set(spark.table(f"{SILVER_DB}.silver_sales_enriched").columns)
    if not _required_cols.issubset(_existing_cols):
        spark.sql(f"DROP TABLE IF EXISTS {SILVER_DB}.silver_sales_enriched")
        print("Dropped stale silver_sales_enriched — will be recreated with correct schema.")
    else:
        print("silver_sales_enriched schema is up to date.")
else:
    print("silver_sales_enriched does not exist yet — will be created fresh.")

# Load Bronze source tables
bronze_sales = spark.table(f"{BRONZE_DB}.bronze_sales")
bronze_store = spark.table(f"{BRONZE_DB}.bronze_store")

print(f"bronze_sales rows : {bronze_sales.count():,}")
print(f"bronze_store rows : {bronze_store.count():,}")

display(bronze_sales.limit(5))
display(bronze_store.limit(5))


# COMMAND ----------

# ============================================================
# CELL 2 | Null Analysis — Store Table
# Purpose: Profile null counts and null percentage for every
#          column in bronze_store using a single scan pass.
# ============================================================

from pyspark.sql.functions import col, sum as _sum

if 'bronze_store' not in dir():
    bronze_store = spark.table(f'{BRONZE_DB}.bronze_store')

total_rows = bronze_store.count()

null_counts = bronze_store.select(
    [_sum(col(c).isNull().cast("int")).alias(c) for c in bronze_store.columns]
).collect()[0]

store_nulls = [
    (c, int(null_counts[c]), round(null_counts[c] / total_rows * 100, 2))
    for c in bronze_store.columns
]

display(spark.createDataFrame(store_nulls, ["Column", "Null Count", "Null %"]))


# COMMAND ----------

# ============================================================
# CELL 3 | Schema Inspection
# Purpose: Print inferred schemas for both Bronze tables to
#          verify data types before applying cleaning transforms.
# ============================================================

if 'bronze_sales' not in dir():
    bronze_sales = spark.table(f'{BRONZE_DB}.bronze_sales')
if 'bronze_store' not in dir():
    bronze_store = spark.table(f'{BRONZE_DB}.bronze_store')

print("bronze_sales schema:")
bronze_sales.printSchema()

print("bronze_store schema:")
bronze_store.printSchema()


# COMMAND ----------

# ============================================================
# CELL 4 | Categorical Value Profiling
# Purpose: Inspect distinct values for StoreType and Assortment
#          to detect mixed casing and trailing whitespace.
# ============================================================

print("Distinct StoreType values:")
display(bronze_store.select("StoreType").distinct().orderBy("StoreType"))

print("Distinct Assortment values:")
display(bronze_store.select("Assortment").distinct().orderBy("Assortment"))


# COMMAND ----------

# ============================================================
# CELL 5 | CompetitionDistance — Format Validation
# Purpose: Identify rows where CompetitionDistance is null
#          or contains non-numeric characters (e.g. ~ or m).
# ============================================================

from pyspark.sql.functions import col

dirty = bronze_store.filter(
    bronze_store["CompetitionDistance"].rlike("[^0-9\\.]") |
    bronze_store["CompetitionDistance"].isNull()
)

print(f"Rows with null or non-numeric CompetitionDistance: {dirty.count()}")
display(dirty.select("Store", "CompetitionDistance").limit(20))


# COMMAND ----------

# ============================================================
# CELL 6 | Store Data Cleaning
# Purpose: Apply transformations to bronze_store:
#   1. Strip non-numeric chars from CompetitionDistance
#   2. Cast CompetitionDistance to DoubleType
#   3. Normalise StoreType and Assortment to lowercase + trim
# ============================================================

from pyspark.sql.functions import col, regexp_replace, lower, trim

store_df = (
    bronze_store
    .withColumn(
        "CompetitionDistance",
        regexp_replace(col("CompetitionDistance").cast("string"), "[^0-9\.]", "")
    )
    .withColumn("CompetitionDistance", col("CompetitionDistance").cast("double"))
    .withColumn("StoreType",  lower(trim(col("StoreType"))))
    .withColumn("Assortment", lower(trim(col("Assortment"))))
)

print("Store cleaning applied.")
display(store_df.select("Store", "StoreType", "Assortment", "CompetitionDistance").limit(10))


# COMMAND ----------

# ============================================================
# CELL 7 | Null Verification — CompetitionDistance
# Purpose: Confirm nulls persist after regex clean.
#          These are genuine missing values (no competitor nearby),
#          not dirty input. They will be imputed in Cell 15.
# ============================================================

remaining = store_df.filter(col("CompetitionDistance").isNull()).count()
print(f"CompetitionDistance nulls remaining after clean: {remaining}")
display(
    store_df.filter(col("CompetitionDistance").isNull())
    .select("Store", "CompetitionDistance")
    .limit(10)
)


# COMMAND ----------

# ============================================================
# CELL 8 | Duplicate Analysis — Sales
# Purpose: Check for duplicate Store + Date combinations in
#          bronze_sales and report the percentage.
#          Duplicates are resolved in Cell 11 via window.
# ============================================================

total  = bronze_sales.count()
unique = bronze_sales.dropDuplicates(["Store", "Date"]).count()
dupe_pct = (1 - unique / float(total)) * 100

print(f"Total sales rows       : {total:,}")
print(f"Unique Store+Date rows : {unique:,}")
print(f"Duplicate %            : {dupe_pct:.4f}%")


# COMMAND ----------

# ============================================================
# CELL 9 | Invalid Value Detection — Sales
# Purpose: Flag records violating business rules:
#   - Negative Sales or Customers
#   - Open or Promo outside valid set {0, 1}
# Invalid records are quarantined in Cell 12.
# ============================================================

from pyspark.sql.functions import col

invalid_sales = bronze_sales.filter(
    (col("Sales")     < 0) |
    (col("Customers") < 0) |
    ~col("Open").isin(0, 1) |
    ~col("Promo").isin(0, 1)
)

print(f"Invalid sales records detected: {invalid_sales.count()}")
display(invalid_sales.limit(10))


# COMMAND ----------

# ============================================================
# CELL 10 | Sales Data Type Enforcement
# Purpose: Enforce correct types on sales columns.
#   Date is already DateType from Bronze — no re-parsing needed.
#   Cast Sales, Customers, Open, Promo to IntegerType defensively.
# ============================================================

from pyspark.sql.types import IntegerType
from pyspark.sql.functions import col

sales_df = (
    bronze_sales
    .withColumn("Sales",     col("Sales").cast(IntegerType()))
    .withColumn("Customers", col("Customers").cast(IntegerType()))
    .withColumn("Open",      col("Open").cast(IntegerType()))
    .withColumn("Promo",     col("Promo").cast(IntegerType()))
)

print("sales_df schema after type enforcement:")
sales_df.printSchema()

# COMMAND ----------

# ============================================================
# CELL 11 | Deduplication — Sales
# Purpose: Remove duplicate Store + Date records, retaining
#          the row with the latest ingestion_timestamp.
# ============================================================

from pyspark.sql.window import Window
from pyspark.sql.functions import row_number, col

dedup_window = Window.partitionBy("Store", "Date").orderBy(col("ingestion_timestamp").desc())

sales_deduped = (
    sales_df
    .withColumn("_row_num", row_number().over(dedup_window))
    .filter(col("_row_num") == 1)
    .drop("_row_num")
)

print(f"Rows before dedup : {sales_df.count():,}")
print(f"Rows after dedup  : {sales_deduped.count():,}")


# COMMAND ----------

# ============================================================
# CELL 12 | Quarantine — Invalid Sales Records
# Purpose: Flag-based split — single scan instead of exceptAll.
#          Invalid records written to quarantine_sales.
#          Only sales_valid flows forward into the pipeline.
# ============================================================

from pyspark.sql.functions import col, lit, when

# Tag each record with a quarantine reason (None = valid)
sales_flagged = sales_deduped.withColumn(
    "_quarantine_reason",
    when((col("Sales") < 0) | (col("Customers") < 0), lit("Negative Sales or Customers"))
    .when(~col("Open").isin(0, 1) | ~col("Promo").isin(0, 1), lit("Invalid Open or Promo value"))
    .when((col("Open") == 1) & (col("Sales") == 0), lit("Open=1 but Sales=0"))
    .otherwise(None)
)

sales_valid   = sales_flagged.filter(col("_quarantine_reason").isNull()).drop("_quarantine_reason")
sales_invalid = (
    sales_flagged
    .filter(col("_quarantine_reason").isNotNull())
    .withColumnRenamed("_quarantine_reason", "quarantine_reason")
)

invalid_count = sales_invalid.count()

sales_invalid.write.format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(f"{SILVER_DB}.quarantine_sales")

print(f"Valid sales rows      : {sales_valid.count():,}")
print(f"Quarantined sales rows: {invalid_count:,}")
sales_invalid.groupBy("quarantine_reason").count().show()

# COMMAND ----------

# ============================================================
# CELL 13 | Metadata Enrichment — Sales
# Purpose: Stamp each valid sales record with:
#   - silver_processed_at : pipeline processing timestamp
#   - batch_id            : carried from Bronze source (not overwritten)
#   - sales_row_hash      : MD5 of all business columns for change detection
# ============================================================

from pyspark.sql.functions import current_timestamp, md5, concat_ws, col, year, month

# Exclude metadata/audit cols from the hash — hash only business content
_business_cols = ["Store", "Date", "Sales", "Customers", "Open",
                  "Promo", "StateHoliday", "SchoolHoliday"]

sales_meta = (
    sales_valid
    .withColumn("silver_processed_at", current_timestamp())
    # batch_id kept as-is from Bronze (IntegerType) — no override
    .withColumn(
        "sales_row_hash",
        md5(concat_ws("|", *[col(c).cast("string") for c in _business_cols]))
    )
    .withColumn("year",  year(col("Date")))
    .withColumn("month", month(col("Date")))
)

print("Metadata enrichment applied to sales_valid.")
display(sales_meta.limit(5))

# COMMAND ----------

# ============================================================
# CELL 14 | Write silver_sales (Delta MERGE upsert)
# Purpose: Write cleaned, deduplicated, valid sales to Delta.
#   First run  : full overwrite with year/month partitioning.
#   Subsequent : MERGE upsert on Store + Date business key.
# ============================================================

from delta.tables import DeltaTable
from pyspark.sql.functions import col

table_path = f"{SILVER_DB}.silver_sales"

if not spark.catalog.tableExists(table_path):
    (
        sales_meta.write
        .format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .partitionBy("year", "month")
        .saveAsTable(table_path)
    )
    print(f"Created {table_path}")
else:
    delta_tbl = DeltaTable.forName(spark, table_path)
    (
        delta_tbl.alias("t")
        .merge(sales_meta.alias("s"), "t.Store = s.Store AND t.Date = s.Date")
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )
    print(f"Merged into {table_path}")

print(f"silver_sales row count: {spark.table(table_path).count():,}")


# COMMAND ----------

# ============================================================
# CELL 15 | Null Imputation — CompetitionDistance + CompetitionOpenSince + anomaly fix
# Purpose:
#   1. Nullify CompetitionOpenSinceYear < MIN_VALID_COMPETITION_YEAR (configurable threshold)
#   2. Fill null CompetitionDistance using per-segment median
#      - median_distance uses distinct() to guarantee 1 row per
#        (StoreType, Assortment) segment — prevents row duplication
#        if store data ever has multiple rows per store
#      - left join so stores with no matching segment are retained
#        (CompetitionDistance stays null and flows to Step 3 fallback)
#   3. Fill null CompetitionOpenSinceMonth/Year with 0
# ============================================================

from pyspark.sql.functions import expr, coalesce, col, when, lit, broadcast

# Configurable threshold — any year below this is treated as invalid/unknown
MIN_VALID_COMPETITION_YEAR = 1980

# Step 1: Nullify anomalous CompetitionOpenSinceYear below threshold
store_df = store_df.withColumn(
    "CompetitionOpenSinceYear",
    when(col("CompetitionOpenSinceYear") < MIN_VALID_COMPETITION_YEAR, None)
    .otherwise(col("CompetitionOpenSinceYear"))
)
anomaly_count = store_df.filter(col("CompetitionOpenSinceYear").isNull()).count()
print(f"CompetitionOpenSinceYear nulls after anomaly fix (threshold={MIN_VALID_COMPETITION_YEAR}): {anomaly_count}")

# Step 2: Impute CompetitionDistance with per-segment median
# distinct() ensures exactly 1 row per (StoreType, Assortment) — safe join
# broadcast() avoids shuffle — median table is tiny (at most 12 segments)
median_distance = (
    store_df
    .groupBy("StoreType", "Assortment")
    .agg(expr("percentile_approx(CompetitionDistance, 0.5)").alias("median_distance"))
    .distinct()
)

store_before = store_df.count()
store_df = (
    store_df.alias("s")
    .join(broadcast(median_distance).alias("m"), ["StoreType", "Assortment"], how="left")
    .withColumn("CompetitionDistance", coalesce(col("CompetitionDistance"), col("median_distance")))
    .drop("median_distance")
)
store_after = store_df.count()

# Guard: row count must not change after join
if store_after != store_before:
    raise ValueError(
        f"Row count changed after median join: before={store_before}, after={store_after}. "
        "Duplicate (StoreType, Assortment) segments detected in median_distance."
    )
print(f"Row count stable: {store_after:,}")
print(f"CompetitionDistance nulls after imputation: {store_df.filter(col('CompetitionDistance').isNull()).count()}")

# Step 3: Fill null CompetitionOpenSinceMonth/Year with 0
store_df = (
    store_df
    .withColumn("CompetitionOpenSinceMonth",
        coalesce(col("CompetitionOpenSinceMonth"), lit(0.0)))
    .withColumn("CompetitionOpenSinceYear",
        coalesce(col("CompetitionOpenSinceYear"), lit(0.0)))
)
print(f"CompetitionOpenSinceMonth nulls after fill: {store_df.filter(col('CompetitionOpenSinceMonth').isNull()).count()}")
print(f"CompetitionOpenSinceYear  nulls after fill: {store_df.filter(col('CompetitionOpenSinceYear').isNull()).count()}")


# COMMAND ----------

# ============================================================
# CELL 16 | Promo2 Null Handling
# Purpose: When Promo2 = 0 the store never ran a continuous
#          promotion. Replace nulls in related fields with
#          0 / "None" to avoid downstream aggregation issues.
# ============================================================

from pyspark.sql.functions import when, col, lit

store_df = (
    store_df
    .withColumn("Promo2SinceWeek",
        when(col("Promo2") == 0, lit(0)).otherwise(col("Promo2SinceWeek")))
    .withColumn("Promo2SinceYear",
        when(col("Promo2") == 0, lit(0)).otherwise(col("Promo2SinceYear")))
    .withColumn("PromoInterval",
        when(col("Promo2") == 0, lit("None")).otherwise(col("PromoInterval")))
)

print("Promo2 null handling applied.")
display(store_df.select("Store", "Promo2", "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval").limit(10))


# COMMAND ----------

# ============================================================
# CELL 17 | Store Validation & Quarantine
# Purpose: Flag-based split (single scan) for store records.
#          Invalid records written to quarantine_store.
#          Adds metadata: silver_processed_at, store_record_hash.
#          batch_id carried from Bronze source.
# ============================================================

from pyspark.sql.functions import col, current_timestamp, lit, md5, concat_ws, when

store_flagged = store_df.withColumn(
    "_quarantine_reason",
    when(col("Store").isNull(), lit("Null Store ID"))
    .when(col("StoreType").isNull(), lit("Null StoreType"))
    .when(col("Assortment").isNull(), lit("Null Assortment"))
    .otherwise(None)
)

store_valid   = store_flagged.filter(col("_quarantine_reason").isNull()).drop("_quarantine_reason")
store_invalid = (
    store_flagged
    .filter(col("_quarantine_reason").isNotNull())
    .withColumnRenamed("_quarantine_reason", "quarantine_reason")
)
invalid_count = store_invalid.count()

store_invalid.write.format("delta") \
    .mode("overwrite") \
    .option("overwriteSchema", "true") \
    .saveAsTable(f"{SILVER_DB}.quarantine_store")

# Hash business columns only for SCD change detection
_hash_cols = ["StoreType", "Assortment", "CompetitionDistance",
              "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
              "Promo2", "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval"]

store_clean_meta = (
    store_valid
    .withColumn("silver_processed_at", current_timestamp())
    # batch_id kept as-is from Bronze source — not overwritten
    .withColumn(
        "store_record_hash",
        md5(concat_ws("|", *[col(c).cast("string") for c in _hash_cols]))
    )
)

print(f"Valid store rows      : {store_clean_meta.count():,}")
print(f"Quarantined store rows: {invalid_count:,}")

# COMMAND ----------

# ============================================================
# CELL 18 | Write silver_store_current (SCD Type 2 — Current)
# Purpose: Maintain a current snapshot of store attributes.
#   effective_date : date record became active
#   end_date       : 9999-12-31 for active records
#   current_flag   : 1 = active, 0 = expired
# Note: StoreType and Assortment are already lowercased + trimmed
#       from Cell 6. Asserting here defensively.
# ============================================================

from delta.tables import DeltaTable
from pyspark.sql.functions import current_date, to_date, lit, col, lower, trim

store_current = (
    store_clean_meta
    # Defensive re-apply trim/lower in case pipeline order changes
    .withColumn("StoreType",  lower(trim(col("StoreType"))))
    .withColumn("Assortment", lower(trim(col("Assortment"))))
    .withColumn("effective_date", current_date())
    .withColumn("end_date",       to_date(lit("9999-12-31")))
    .withColumn("current_flag",   lit(1).cast("integer"))
)

current_path = f"{SILVER_DB}.silver_store_current"

if not spark.catalog.tableExists(current_path):
    store_current.write.format("delta") \
        .mode("overwrite") \
        .option("overwriteSchema", "true") \
        .saveAsTable(current_path)
    print(f"Created {current_path}")
else:
    delta_store = DeltaTable.forName(spark, current_path)
    (
        delta_store.alias("t")
        .merge(store_current.alias("s"), "t.Store = s.Store")
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute()
    )
    print(f"Merged into {current_path}")

print(f"silver_store_current row count: {spark.table(current_path).count():,}")
# Verify no trailing whitespace survived
from pyspark.sql.functions import length
dirty = spark.table(current_path).filter(
    (col("Assortment") != lower(trim(col("Assortment")))) |
    (col("StoreType")  != lower(trim(col("StoreType"))))
).count()
print(f"Whitespace/case issues remaining: {dirty}  ← should be 0")

# COMMAND ----------

# ============================================================
# CELL 19 | Write silver_store_history (SCD Type 2 — History)
# Purpose: Capture full store attribute change history.
#   - First run  : initialize history from store_current
#   - Subsequent : close changed records (end_date = today,
#                  current_flag = 0) then append new version.
#                  Unchanged records are NOT re-appended.
# ============================================================

from delta.tables import DeltaTable
from pyspark.sql.functions import current_date, lit, col

history_path = f"{SILVER_DB}.silver_store_history"

if not spark.catalog.tableExists(history_path):
    (
        store_current.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(history_path)
    )
    print(f"Created {history_path}")
else:
    delta_history = DeltaTable.forName(spark, history_path)

    # Step 1: Close records whose attributes have changed
    (
        delta_history.alias("h")
        .merge(
            store_current.alias("s"),
            "h.Store = s.Store AND h.current_flag = 1"
        )
        .whenMatchedUpdate(
            condition="h.store_record_hash <> s.store_record_hash",
            set={"end_date": current_date(), "current_flag": lit(0)}
        )
        .execute()
    )

    # Step 2: Append only changed stores as new current records
    existing_hashes = (
        spark.table(history_path)
        .filter(col("current_flag") == 1)
        .select("Store", col("store_record_hash").alias("existing_hash"))
    )
    changed_stores = (
        store_current
        .join(existing_hashes, on="Store", how="left")
        .filter(
            col("existing_hash").isNull() |
            (col("store_record_hash") != col("existing_hash"))
        )
        .drop("existing_hash")
    )
    changed_stores.write.format("delta").mode("append").saveAsTable(history_path)
    print(f"Updated {history_path}")

print(f"silver_store_history row count: {spark.table(history_path).count():,}")


# COMMAND ----------

# ============================================================
# CELL 20 | Derived Columns + Broadcast Enrichment
# Purpose: Join silver_sales with store attributes via broadcast,
#          add all derived columns BEFORE writing.
# Stale table guard: drops silver_sales_enriched if derived
# columns are missing (e.g. written by old pipeline run).
# ============================================================

from pyspark.sql.functions import (
    broadcast, current_timestamp, when, col,
    round as _round, quarter, date_format, year, month
)

# Guard: drop stale enriched table if derived columns are missing
_derived = {"Sales_Per_Customer", "Weekend_Flag", "Quarter", "Month_Name"}
_enriched_path = f"{SILVER_DB}.silver_sales_enriched"
if spark.catalog.tableExists(_enriched_path):
    _existing = set(spark.table(_enriched_path).columns)
    if not _derived.issubset(_existing):
        spark.sql(f"DROP TABLE IF EXISTS {_enriched_path}")
        print("Dropped stale silver_sales_enriched — missing derived columns.")

sales_base  = spark.table(f"{SILVER_DB}.silver_sales")
# Read store attrs from silver_store_current — trim/lower already applied in Cell 18
store_attrs = (
    spark.table(f"{SILVER_DB}.silver_store_current")
    .select("Store", "StoreType", "Assortment", "CompetitionDistance")
)

sales_enriched = (
    sales_base
    .join(broadcast(store_attrs), on="Store", how="left")
    .withColumn("enriched_at", current_timestamp())
    .withColumn(
        "Sales_Per_Customer",
        when(col("Customers") > 0, _round(col("Sales") / col("Customers"), 2))
        .otherwise(lit(0.0))
    )
    .withColumn("Weekend_Flag", when(col("DayOfWeek").isin(6, 7), 1).otherwise(0))
    .withColumn("Quarter",    quarter(col("Date")))
    .withColumn("Month_Name", date_format(col("Date"), "MMMM"))
)

print("Enrichment and derived columns applied.")
display(sales_enriched.select(
    "Store", "Date", "Sales", "Customers",
    "Sales_Per_Customer", "Weekend_Flag", "Quarter", "Month_Name",
    "StoreType", "Assortment", "CompetitionDistance"
).limit(10))

# COMMAND ----------

# ============================================================
# CELL 21 | Write silver_sales_enriched
# Purpose: Persist fully enriched + derived sales to Delta.
#          overwrite + overwriteSchema handles schema evolution.
# ============================================================

enriched_path = f"{SILVER_DB}.silver_sales_enriched"

(
    sales_enriched.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .partitionBy("year", "month")
    .saveAsTable(enriched_path)
)

count = spark.table(enriched_path).count()
print(f"silver_sales_enriched row count: {count:,}")

# Verify all derived columns are present
_required = ["Sales_Per_Customer", "Weekend_Flag", "Quarter", "Month_Name"]
_actual    = spark.table(enriched_path).columns
_missing   = [c for c in _required if c not in _actual]
if _missing:
    raise ValueError(f"Missing derived columns in silver_sales_enriched: {_missing}")
print(f"All derived columns present: {_required}")

display(
    spark.table(enriched_path)
    .select("Store", "Date", "Sales", "Customers",
            "Sales_Per_Customer", "Weekend_Flag", "Quarter", "Month_Name")
    .limit(10)
)

# COMMAND ----------

# ============================================================
# CELL 22 | Delta Optimize + ZORDER (Indexing)
# Purpose: Compact small files and co-locate data for fast reads.
#
# ZORDER acts as Delta's indexing mechanism — physically sorts
# data within each file so Delta's data skipping can eliminate
# files that don't contain the queried values.
#
# ZORDER keys chosen per table:
#   silver_sales          : Store, Date  — most filters use both
#   silver_sales_enriched : Store, Date  — same access pattern
#   silver_store_current  : Store        — all store lookups by Store
#   silver_store_history  : Store        — SCD history queries by Store
# ============================================================

zorder_config = {
    'silver_sales'          : '(Store, Date)',
    'silver_sales_enriched' : '(Store, Date)',
    'silver_store_current'  : '(Store)',
    'silver_store_history'  : '(Store)',
}

for tbl, zorder_cols in zorder_config.items():
    try:
        spark.sql(f'OPTIMIZE {SILVER_DB}.{tbl} ZORDER BY {zorder_cols}')
        print(f'OPTIMIZE + ZORDER completed : {tbl} → {zorder_cols}')
    except Exception as e:
        # Fallback: plain OPTIMIZE if ZORDER not supported on this tier
        try:
            spark.sql(f'OPTIMIZE {SILVER_DB}.{tbl}')
            print(f'OPTIMIZE completed (ZORDER skipped) : {tbl} — {e}')
        except Exception as e2:
            print(f'OPTIMIZE skipped for {tbl}: {e2}')


# COMMAND ----------

# ============================================================
# CELL 23 | Data Quality Gate — Null % Hard Stop
# Purpose: Check null % across all critical columns in
#          silver_sales and silver_store_current.
#          If ANY critical column exceeds 5% nulls,
#          raise an exception — pipeline stops here,
#          Gold layer is NOT promoted.
# ============================================================

from pyspark.sql.functions import col, sum as _sum, when

NULL_THRESHOLD = 5.0  # hard stop if null % exceeds this

# Critical columns to check per table
CRITICAL_COLS = {
    f"{SILVER_DB}.silver_sales": [
        "Store", "Date", "Sales", "Customers", "Open", "Promo"
    ],
    f"{SILVER_DB}.silver_store_current": [
        "Store", "StoreType", "Assortment", "CompetitionDistance"
    ],
    f"{SILVER_DB}.silver_sales_enriched": [
        "Sales_Per_Customer", "Weekend_Flag", "Quarter", "Month_Name"
    ],
}

failed_checks = []

for table, cols in CRITICAL_COLS.items():
    df    = spark.table(table)
    total = df.count()
    if total == 0:
        failed_checks.append(f"{table} — table is EMPTY")
        continue
    # Single scan: compute null count for all critical cols at once
    null_counts = df.select(
        [_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c) for c in cols]
    ).collect()[0]
    for c in cols:
        null_pct = null_counts[c] / total * 100
        status   = "FAIL" if null_pct > NULL_THRESHOLD else "PASS"
        print(f"  [{status}] {table.split('.')[-1]:<25} {c:<25} {null_pct:.2f}%")
        if null_pct > NULL_THRESHOLD:
            failed_checks.append(
                f"{table}.{c} null% = {null_pct:.2f}% (threshold: {NULL_THRESHOLD}%)"
            )

# --- Table row counts summary ---
print()
print("=" * 50)
print("SILVER LAYER — TABLE ROW COUNTS")
print("=" * 50)
for tbl in ["silver_sales", "silver_sales_enriched",
            "silver_store_current", "silver_store_history",
            "quarantine_sales", "quarantine_store"]:
    try:
        cnt = spark.table(f"{SILVER_DB}.{tbl}").count()
        print(f"  {tbl:<30}: {cnt:>10,} rows")
    except Exception:
        print(f"  {tbl:<30}: (not created)")

# --- Hard stop ---
print()
print("=" * 50)
print("DATA QUALITY GATE RESULT")
print("=" * 50)
if failed_checks:
    for f in failed_checks:
        print(f"  [FAIL] {f}")
    raise Exception(
        f"DQ Gate FAILED — {len(failed_checks)} column(s) exceed {NULL_THRESHOLD}% null threshold. "
        "Gold layer promotion blocked."
    )
else:
    print(f"  [PASS] All critical columns below {NULL_THRESHOLD}% null threshold.")
    print("  Safe to promote to Gold layer.")
