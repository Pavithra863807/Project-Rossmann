# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze Layer — Raw Ingestion
# MAGIC Ingest raw files into governed Delta tables: file format validation, explicit schema, metadata, partitioning, incremental append, bad record isolation, and time travel.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration

# COMMAND ----------

from pyspark.sql.functions import col, lit, current_timestamp, md5, concat_ws, year, month, expr, coalesce, regexp_replace, when
from pyspark.sql.functions import sum as _sum
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, DoubleType
from pyspark.sql import Row
import pandas as pd
import os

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

# --- Folder paths ---
LANDING_PATH    = f"{ADLS_BASE}/raw"
QUARANTINE_PATH = f"{ADLS_BASE}/quarantine"

print(f"ADLS Base       : {ADLS_BASE}")
print(f"Landing Path    : {LANDING_PATH}")
print(f"Quarantine Path : {QUARANTINE_PATH}")

BRONZE_DB = "rossmann_bronze"

SALES_BATCHES = [
    {"file": "sales_batch_2013.csv", "batch_id": 1},
    {"file": "sales_batch_2014.csv", "batch_id": 2},
    {"file": "sales_batch_2015.csv", "batch_id": 3}
]

spark.sql(f"""
    CREATE DATABASE IF NOT EXISTS {BRONZE_DB}
    LOCATION '{ADLS_BASE}/bronze'
""")

print('Bronze setup complete')


# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Schema Definition

# COMMAND ----------

# Explicit schemas — no inference in production
sales_schema = StructType([
    StructField('Store',         IntegerType(), True),
    StructField('DayOfWeek',     IntegerType(), True),
    StructField('Date',          StringType(),  True),  # kept as String in Bronze; cast to DateType in Silver
    StructField('Sales',         IntegerType(), True),
    StructField('Customers',     IntegerType(), True),
    StructField('Open',          IntegerType(), True),
    StructField('Promo',         IntegerType(), True),
    StructField('StateHoliday',  StringType(),  True),
    StructField('SchoolHoliday', IntegerType(), True)
])

store_schema = StructType([
    StructField('Store',                     IntegerType(), True),
    StructField('StoreType',                 StringType(),  True),
    StructField('Assortment',                StringType(),  True),
    StructField('CompetitionDistance',       DoubleType(),  True),
    StructField('CompetitionOpenSinceMonth', DoubleType(),  True),  # Double to handle .0 values from Excel; Silver will cast to Int
    StructField('CompetitionOpenSinceYear',  DoubleType(),  True),  # Double to handle .0 values from Excel; Silver will cast to Int
    StructField('Promo2',                    IntegerType(), True),
    StructField('Promo2SinceWeek',           DoubleType(),  True),  # Double to handle .0 values from Excel; Silver will cast to Int
    StructField('Promo2SinceYear',           DoubleType(),  True),  # Double to handle .0 values from Excel; Silver will cast to Int
    StructField('PromoInterval',             StringType(),  True)
])

print('Schemas defined — sales (CSV) and store (Excel)')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. File Format Validation

# COMMAND ----------

ALLOWED_FORMATS = {'.csv', '.json', '.parquet'}

def validate_file_format(filename):
    ext = os.path.splitext(filename)[1].lower()
    if ext in ALLOWED_FORMATS:
        print(f'  [VALID]    {filename}  →  {ext}')
        return True
    print(f'  [REJECTED] {filename}  →  {ext} not supported — moved to quarantine')
    try:
        dbutils.fs.mv(f'{LANDING_PATH}/{filename}', f'{QUARANTINE_PATH}/{filename}')
    except Exception:
        print(f'  [WARN] {filename} not found in landing zone — skipping move')
    return False

print('--- FILE FORMAT VALIDATION ---')
all_files = [
    'sales_batch_2013.csv',
    'sales_batch_2014.csv',
    'sales_batch_2015.csv',
    'store_raw.csv',
    'notes.txt',       # simulate unsupported
    'report.xml',      # simulate unsupported
]
valid_files = {f: validate_file_format(f) for f in all_files}
print(f'\nAccepted : {[f for f,v in valid_files.items() if v]}')
print(f'Rejected : {[f for f,v in valid_files.items() if not v]}')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Watermark Table — Incremental Load Tracking

# COMMAND ----------

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {BRONZE_DB}.watermark (
        pipeline_name    STRING,
        last_loaded_date DATE,
        updated_at       TIMESTAMP
    ) USING DELTA
""")

wm_count = spark.sql(
    f"SELECT COUNT(*) as c FROM {BRONZE_DB}.watermark WHERE pipeline_name = 'sales_ingestion'"
).collect()[0]['c']

if wm_count == 0:
    spark.sql(f"""
        INSERT INTO {BRONZE_DB}.watermark VALUES
        ('sales_ingestion', DATE '1900-01-01', current_timestamp())
    """)
    print('Watermark initialized : 1900-01-01')
else:
    current_wm = spark.sql(
        f"SELECT last_loaded_date FROM {BRONZE_DB}.watermark WHERE pipeline_name = 'sales_ingestion'"
    ).collect()[0][0]
    print(f'Watermark already exists — current value : {current_wm}')

def get_watermark():
    return spark.sql(
        f"SELECT last_loaded_date FROM {BRONZE_DB}.watermark WHERE pipeline_name = 'sales_ingestion'"
    ).collect()[0][0]

def update_watermark(new_date):
    import re
    date_str = new_date.isoformat() if hasattr(new_date, 'isoformat') else str(new_date)
    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise ValueError(f'Invalid date format for watermark update: {new_date}')
    spark.sql(f"""
        UPDATE {BRONZE_DB}.watermark
        SET last_loaded_date = DATE '{date_str}', updated_at = current_timestamp()
        WHERE pipeline_name = 'sales_ingestion'
    """)

print(f'Current watermark : {get_watermark()}')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Schema Drift Detection

# COMMAND ----------

def check_schema_drift(df, expected_schema, name, batch_id=None):
    meta_cols    = {'ingestion_timestamp', 'source_file', 'batch_id', 'record_source', 'record_hash'}
    expected_map = {f.name: str(f.dataType) for f in expected_schema.fields}
    actual_map   = {f.name: str(f.dataType) for f in df.schema.fields if f.name not in meta_cols}
    new_cols     = set(actual_map) - set(expected_map)
    missing_cols = set(expected_map) - set(actual_map)
    type_changes = {
        c: (expected_map[c], actual_map[c])
        for c in actual_map
        if c in expected_map and actual_map[c] != expected_map[c]
    }
    print(f'\n--- SCHEMA CHECK : {name} ---')
    if new_cols:
        print(f'  [DRIFT] New columns    : {new_cols}  → mergeSchema will auto-add')
    if type_changes:
        for col_name, (exp, act) in type_changes.items():
            print(f'  [DRIFT] Type change    : {col_name}  expected={exp}  actual={act}')
    if missing_cols:
        raise ValueError(f'  [DRIFT] Missing required columns: {missing_cols} in {name} — halting pipeline')
    if not new_cols and not missing_cols and not type_changes:
        print(f'  [OK]    No drift detected')
    if new_cols or type_changes:
        from datetime import datetime
        spark.createDataFrame([{
            'batch_id'    : str(batch_id),
            'source_file' : name,
            'new_columns' : str(new_cols),
            'type_changes': str(type_changes),
            'detected_at' : datetime.utcnow().isoformat()
        }]).write.format('delta').mode('append').saveAsTable(f'{BRONZE_DB}.schema_evolution_log')
        print(f'  [LOGGED] Schema drift written to {BRONZE_DB}.schema_evolution_log')

# Simulate schema drift — new file arrives with extra column
drifted_df = spark.createDataFrame([
    Row(Store=1, DayOfWeek=5, Date='2015-09-25', Sales=5000, Customers=420,
        Open=1, Promo=0, StateHoliday='0', SchoolHoliday=0, Weather='Sunny')
])
check_schema_drift(drifted_df, sales_schema, 'sales_batch_with_weather (simulated drift)', batch_id=0)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Metadata Helper

# COMMAND ----------

def add_metadata(df, source_file, batch_id, record_source):

    if 'Date' in df.columns:
        record_hash_col = md5(
            concat_ws('|', col('Store'), col('Date'))
        )
    else:
        record_hash_col = md5(
            col('Store').cast('string')
        )

    return (
        df
        .withColumn('ingestion_timestamp', current_timestamp())
        .withColumn('source_file', lit(source_file))
        .withColumn('batch_id', lit(batch_id))
        .withColumn('record_source', lit(record_source))
        .withColumn('record_hash', record_hash_col)
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Ingest Sales Batches — CSV (Incremental Append)

# COMMAND ----------

def ingest_sales_batch(batch_info):
    filename = batch_info['file']
    batch_id = batch_info['batch_id']
    path = f'{LANDING_PATH}/{filename}'

    print(f'\n--- BATCH {batch_id}: {filename} ---')

    # Always re-query watermark fresh from Delta — never rely on a cached Python variable
    last_loaded = get_watermark()
    print(f'Watermark filter : Date > {last_loaded}')

    # Read CSV with permissive mode
    df = (
        spark.read.format('csv')
        .option('header', 'true')
        .option('mode', 'PERMISSIVE')
        .option('columnNameOfCorruptRecord', '_corrupt_record')
        .schema(sales_schema)
        .load(path)
    )

    # Parse date BEFORE metadata so record_hash uses DateType not String
    df = (
        df
        .withColumn('Date', expr("""
            coalesce(
                try_to_date(Date, 'yyyy-MM-dd'),
                try_to_date(Date, 'dd-MM-yyyy'),
                try_to_date(Date, 'dd/MM/yyyy')
            )
        """))
        .withColumn('year',  year(col('Date')))
        .withColumn('month', month(col('Date')))
    )

    # Schema drift detection (type-aware + logged)
    check_schema_drift(df, sales_schema, filename, batch_id=batch_id)

    # Metadata
    df = add_metadata(df, filename, batch_id, 'sales_system')

    # Quarantine — bad records (null Date after parsing)
    bad_records  = df.filter(col('Date').isNull())
    good_records = df.filter(col('Date').isNotNull())

    bad_count = bad_records.count()
    if bad_count > 0:
        bad_records.withColumn('reason', lit('Date could not be parsed')) \
            .write.format('delta').mode('append') \
            .saveAsTable(f'{BRONZE_DB}.quarantine')
        print(f'Quarantine : {bad_count} bad records moved to {BRONZE_DB}.quarantine')
    else:
        print('Quarantine : 0 bad records')

    # Incremental filter — cast last_loaded Python date to Spark DateType safely
    last_loaded_str = last_loaded.isoformat() if hasattr(last_loaded, 'isoformat') else str(last_loaded)
    last_loaded_lit = lit(last_loaded_str).cast('date')
    new_records = good_records.filter(col('Date') > last_loaded_lit)
    new_count   = new_records.count()
    print(f'New records to load : {new_count:,}')

    if new_count == 0:
        print('No new records — skipping write and watermark update')
        return

    # Write to Bronze
    (
        new_records.write.format('delta')
        .mode('append')
        .option('mergeSchema', 'true')
        .partitionBy('year', 'month')
        .saveAsTable(f'{BRONZE_DB}.bronze_sales')
    )

    # Update watermark via dedicated function
    new_max_date = new_records.selectExpr('max(Date) as max_date').collect()[0][0]
    if new_max_date:
        update_watermark(new_max_date)
        print(f'Watermark updated to : {new_max_date}')

    print(f'Written to {BRONZE_DB}.bronze_sales (partitioned by year and month)')

# COMMAND ----------

for batch in SALES_BATCHES:
    ingest_sales_batch(batch)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Ingest Store — Excel (pandas bridge)
# MAGIC Excel is not natively supported by Spark. pandas reads the file and converts it to a Spark DataFrame.

# COMMAND ----------

# openpyxl not needed — store file is now CSV

# COMMAND ----------

# ==========================================================
# INGEST STORE FILE
# ==========================================================

store_pd = pd.read_csv(
    f'{LANDING_PATH}/store_raw.csv'
)

store_df = spark.createDataFrame(store_pd)

# Clean CompetitionDistance
store_df = (
    store_df
    .withColumn(
        "CompetitionDistance",
        regexp_replace(
            col("CompetitionDistance"),
            "[~m]",
            ""
        )
    )
)

# Cast columns except CompetitionDistance
for field in store_schema.fields:
    if field.name != "CompetitionDistance":
        store_df = store_df.withColumn(
            field.name,
            col(field.name).cast(field.dataType)
        )

# Safe cast CompetitionDistance
store_df = (
    store_df
    .withColumn(
        "CompetitionDistance",
        expr(
            "try_cast(CompetitionDistance as double)"
        )
    )
)

# Schema drift detection
check_schema_drift(
    store_df,
    store_schema,
    'store_raw.csv'
)

# Add metadata
store_df = add_metadata(
    store_df,
    'store_raw.csv',
    0,
    'store_system'
)

# Write Bronze table
(
    store_df.write.format('delta')
    .mode('overwrite')
    .option('overwriteSchema', 'true')
    .saveAsTable(f'{BRONZE_DB}.bronze_store')
)

print(
    f'bronze_store rows : '
    f'{spark.table(f"{BRONZE_DB}.bronze_store").count():,}'
)

print(
    'Format: Excel → pandas bridge → Spark DataFrame → Delta'
)

# COMMAND ----------

spark.sql(f"SHOW TABLES IN {BRONZE_DB}").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Append vs Overwrite

# COMMAND ----------

before = spark.table(f'{BRONZE_DB}.bronze_sales').count()

# APPEND demo — uses a separate demo table, NOT the production bronze_sales
sample_df = spark.table(f'{BRONZE_DB}.bronze_sales').limit(5)
sample_df.write.format('delta').mode('overwrite').option('overwriteSchema', 'true').saveAsTable(f'{BRONZE_DB}.bronze_sales_append_demo')
sample_df.write.format('delta').mode('append').saveAsTable(f'{BRONZE_DB}.bronze_sales_append_demo')
after_append = spark.table(f'{BRONZE_DB}.bronze_sales_append_demo').count()

# OVERWRITE — demonstration only; never used on Bronze production tables
spark.table(f'{BRONZE_DB}.bronze_sales').limit(5) \
    .write.format('delta').mode('overwrite').option('overwriteSchema', 'true') \
    .saveAsTable(f'{BRONZE_DB}.bronze_sales_overwrite_demo')
after_overwrite = spark.table(f'{BRONZE_DB}.bronze_sales_overwrite_demo').count()

print('--- APPEND vs OVERWRITE ---')
print(f'  Production bronze_sales : {before:,} rows  ← unchanged')
print(f'  Append demo table       : {after_append:,} rows  ← history preserved')
print(f'  Overwrite demo table    : {after_overwrite:,} rows  ← table replaced')
print('  Bronze always uses APPEND on production tables')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. CDC Foundation — Raw History Preserved

# COMMAND ----------

new_batch = spark.table(f'{BRONZE_DB}.bronze_sales').filter(col('batch_id') == 3)
existing  = spark.table(f'{BRONZE_DB}.bronze_sales').filter(col('batch_id') < 3)

new_records     = new_batch.join(existing.select('record_hash'), on='record_hash', how='left_anti')
changed_records = new_batch.alias('n').join(
    existing.alias('o'), on=['Store', 'Date'], how='inner'
).filter(col('n.record_hash') != col('o.record_hash'))

print('--- CDC DETECTION (observe only — no MERGE in Bronze) ---')
print(f'  New records detected     : {new_records.count():,}')
print(f'  Changed records detected : {changed_records.count():,}')
print('  No updates or deletes — full raw history preserved')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Delta Internals — Parquet & Transaction Log

# COMMAND ----------

# Physical storage layout
# bronze_sales/
#   _delta_log/           ← ACID transaction log (JSON per commit)
#   year=2013/month=1/    ← partition folder
#     part-0000.parquet   ← columnar data, Snappy compressed

spark.sql(f'DESCRIBE DETAIL {BRONZE_DB}.bronze_sales') \
    .select('format', 'location', 'numFiles', 'sizeInBytes', 'partitionColumns') \
    .show(truncate=False)

print('Parquet: columnar, compressed, immutable — Delta never edits a file, only adds new ones')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Time Travel — 3 Versions

# COMMAND ----------

print('--- DELTA TRANSACTION HISTORY ---')
spark.sql(f'DESCRIBE HISTORY {BRONZE_DB}.bronze_sales') \
    .select('version', 'timestamp', 'operation', 'operationParameters') \
    .show(5, truncate=False)

print('--- TIME TRAVEL : ROW COUNTS PER VERSION ---')
for v in [0, 1, 2]:
    try:
        cnt = spark.read.format('delta').option('versionAsOf', v).table(f'{BRONZE_DB}.bronze_sales').count()
        print(f'  Version {v} : {cnt:,} rows')
    except Exception as e:
        print(f'  Version {v} : not available ({e})')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Data Quality Checks

# COMMAND ----------

def run_quality_checks(df, table_name):
    checks = []
    total = df.count()
    null_counts = df.agg(*[_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c) for c in df.columns]).collect()[0]
    for c in df.columns:
        null_pct = null_counts[c] / total * 100 if total > 0 else 0
        if null_pct > 0:
            checks.append((table_name, f'Null - {c}', f'{null_pct:.1f}%', 'PASS' if null_pct < 50 else 'FAIL'))
    dup = total - df.dropDuplicates().count()
    checks.append((table_name, 'Duplicate rows', str(dup), 'PASS' if dup < 100 else 'WARN'))
    checks.append((table_name, 'Row count', f'{total:,}', 'PASS' if total > 0 else 'FAIL'))
    return checks

print('--- BRONZE DATA QUALITY (observe only — fixes belong to Silver) ---')
all_checks  = run_quality_checks(spark.table(f'{BRONZE_DB}.bronze_sales'), 'bronze_sales')
all_checks += run_quality_checks(spark.table(f'{BRONZE_DB}.bronze_store'), 'bronze_store')
print(f"  {'Table':<20} {'Check':<35} {'Value':>10}   Status")
print('-' * 72)
for table, check, value, status in all_checks:
    print(f'  [{status:<4}] {table:<18} {check:<35} {value:>10}')

# Hard stop — fail if any FAIL status found
failed = [(t, c, v) for t, c, v, s in all_checks if s == 'FAIL']
if failed:
    for t, c, v in failed:
        print(f'  [FAIL] {t}.{c} = {v}')
    raise Exception(f'Bronze DQ FAILED — {len(failed)} check(s) failed. Pipeline halted.')
else:
    print('  [PASS] All Bronze DQ checks passed.')


# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Streaming Checkpoint & Watermarking (Optional)

# COMMAND ----------

CHECKPOINT_PATH = '/Volumes/rossmann-stores-sales/rossmann-stores/checkpoints/bronze_sales'

# Uncomment to activate Auto Loader streaming ingestion
# streaming_df = (
#     spark.readStream.format('cloudFiles')
#     .option('cloudFiles.format', 'csv')
#     .option('header', 'true')
#     .schema(sales_schema)
#     .load(LANDING_PATH)
# )
# streaming_df = streaming_df.withWatermark('Date', '1 day')  # tolerate 1 day late arrivals
# query = (
#     streaming_df.writeStream
#     .format('delta')
#     .outputMode('append')
#     .option('checkpointLocation', CHECKPOINT_PATH)
#     .partitionBy('year', 'month')
#     .toTable(f'{BRONZE_DB}.bronze_sales_stream')
# )

print(f'Checkpoint path : {CHECKPOINT_PATH}')
print('Watermark       : 1 day — late records within 1 day are still accepted')
print('On failure      : stream resumes from last committed offset, no data loss')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Bronze Validation Summary

# COMMAND ----------

# ============================================================
# OPTIMIZE — Compact Bronze Tables
# Purpose: Merge small Parquet files written by incremental
#          batch appends into larger files for faster reads.
#          bronze_sales has 1M+ rows across many small files —
#          compaction significantly improves Silver read perf.
#          ZORDER by Store + Date for predicate pushdown.
# ============================================================

for tbl in ['bronze_sales', 'bronze_store']:
    try:
        spark.sql(f'OPTIMIZE {BRONZE_DB}.{tbl}')
        print(f'OPTIMIZE completed : {tbl}')
    except Exception as e:
        print(f'OPTIMIZE skipped for {tbl}: {e}')

# ZORDER bronze_sales by Store + Date — most downstream filters use these
try:
    spark.sql(f'OPTIMIZE {BRONZE_DB}.bronze_sales ZORDER BY (Store, Date)')
    print('ZORDER completed  : bronze_sales (Store, Date)')
except Exception as e:
    print(f'ZORDER skipped (not supported on this tier): {e}')


# COMMAND ----------

print('=== BRONZE LAYER VALIDATION ===')
print(f"  {'Table':<35} {'Rows':>12}  Partitions")
print('-' * 60)
for tbl, partitions in [('bronze_sales', 'year, month'), ('bronze_store', 'none')]:
    cnt = spark.sql(f'SELECT COUNT(*) as c FROM {BRONZE_DB}.{tbl}').collect()[0]['c']
    print(f'  {tbl:<35} {cnt:>12,}  {partitions}')
print('-' * 60)

print('\nPartition layout — bronze_sales:')
spark.sql(f"""
    SELECT year, month, COUNT(*) as row_count
    FROM {BRONZE_DB}.bronze_sales
    GROUP BY year, month
    ORDER BY year, month
""").show(12)

print('Bronze complete — raw data is governed, auditable, and append-only')

# COMMAND ----------

