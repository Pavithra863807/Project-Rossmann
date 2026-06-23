# Databricks notebook source
# MAGIC %md
# MAGIC # Gold Layer — Star Schema & Business Insights
# MAGIC **Purpose:** Build star schema with fact + dimension tables and generate KPIs
# MAGIC - Fact: fact_sales
# MAGIC - Dim: dim_store (SCD Type 2)
# MAGIC - Dim: dim_date
# MAGIC - Dim: dim_promotion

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

# ── Config ──
SILVER_DB = 'rossmann_silver'
GOLD_DB   = 'rossmann_gold'

# ── Widget : store_type ──
dbutils.widgets.dropdown('store_type', 'all', ['all', 'a', 'b', 'c', 'd'], 'Store Type Filter')
STORE_TYPE_FILTER = dbutils.widgets.get('store_type').strip().lower()
print(f'Store type filter : {STORE_TYPE_FILTER}')

spark.sql(f"""
    CREATE DATABASE IF NOT EXISTS {GOLD_DB}
    LOCATION '{ADLS_BASE}/gold'
""")
print(f'Gold DB ready: {GOLD_DB}')


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Read from Silver

# COMMAND ----------

train_df = spark.table(f'{SILVER_DB}.silver_sales_enriched')
store_df = spark.table(f'{SILVER_DB}.silver_store_current')

# Apply store_type widget filter if not 'all'
if STORE_TYPE_FILTER != 'all':
    filtered_stores = store_df.filter(col('StoreType') == STORE_TYPE_FILTER).select('Store')
    train_df = train_df.join(filtered_stores, on='Store', how='inner')
    store_df = store_df.filter(col('StoreType') == STORE_TYPE_FILTER)
    print(f'Filtered to StoreType={STORE_TYPE_FILTER}')

print('train:', train_df.count())
print('store:', store_df.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Dim Store — SCD Type 2

# COMMAND ----------

from pyspark.sql.functions import col, lit, row_number, monotonically_increasing_id, \
                                   dayofmonth, dayofweek, weekofyear, when, md5, concat_ws
from pyspark.sql.window import Window

# row_number over deterministic Store order — stable surrogate key on every run
dim_store = (
    store_df
    .withColumn('store_key', row_number().over(Window.orderBy('Store')))
    .withColumnRenamed('current_flag',      'is_current')
    .withColumnRenamed('store_record_hash', 'store_hash')
    .select(
        'store_key', 'Store', 'StoreType', 'Assortment',
        'CompetitionDistance', 'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
        'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval',
        'effective_date', 'end_date', 'is_current', 'store_hash'
    )
)

dim_store.write.format('delta') \
    .mode('overwrite') \
    .option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.dim_store')

print('dim_store created — rows:', spark.table(f'{GOLD_DB}.dim_store').count())
spark.table(f'{GOLD_DB}.dim_store').show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. SCD Type 1 — Update StoreType directly

# COMMAND ----------

# ── DEMO ONLY — SCD Type 1 simulation ───────────────────────
# Demonstrates a Type 1 (overwrite, no history) update.
# Set RUN_SCD_DEMO = True to execute manually.
# In production, dim_store is fully rebuilt from silver on every run.
# ─────────────────────────────────────────────────────────────
RUN_SCD_DEMO = False

if RUN_SCD_DEMO:
    from delta.tables import DeltaTable
    delta_store = DeltaTable.forName(spark, f'{GOLD_DB}.dim_store')
    delta_store.update(
        condition = col('Store') == 1,
        set       = {'StoreType': lit('b')}
    )
    print('SCD Type 1 demo: StoreType overwritten to b for Store 1')
else:
    print('SCD Type 1 demo skipped (RUN_SCD_DEMO = False)')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. SCD Type 2 — Expire old record, insert new

# COMMAND ----------

# ── DEMO ONLY — SCD Type 2 simulation ───────────────────────
# Demonstrates expiring an old record and inserting a new version.
# Set RUN_SCD_DEMO = True above to execute.
# ─────────────────────────────────────────────────────────────
if RUN_SCD_DEMO:
    from delta.tables import DeltaTable
    from pyspark.sql.functions import monotonically_increasing_id
    delta_store = DeltaTable.forName(spark, f'{GOLD_DB}.dim_store')

    # Step 1: Expire old record
    delta_store.update(
        condition = (col('Store') == 2) & (col('is_current') == True),
        set       = {
            'end_date'   : lit('2015-07-31').cast('date'),
            'is_current' : lit(False)
        }
    )
    # Step 2: Insert new version with updated CompetitionDistance
    new_record = spark.table(f'{GOLD_DB}.dim_store') \
        .filter((col('Store') == 2) & (col('is_current') == False)) \
        .limit(1) \
        .withColumn('store_key',          monotonically_increasing_id()) \
        .withColumn('CompetitionDistance', lit(300.0)) \
        .withColumn('effective_date',     lit('2015-08-01').cast('date')) \
        .withColumn('end_date',           lit('9999-12-31').cast('date')) \
        .withColumn('is_current',         lit(True)) \
        .withColumn('record_hash',        md5(concat_ws('|',
            col('StoreType'), col('Assortment'),
            lit(300.0), col('PromoInterval'))))
    new_record.write.format('delta').mode('append').saveAsTable(f'{GOLD_DB}.dim_store')
    print('SCD Type 2 demo applied on Store 2')
    spark.table(f'{GOLD_DB}.dim_store').filter(col('Store') == 2).show()
else:
    print('SCD Type 2 demo skipped (RUN_SCD_DEMO = False)')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Dim Date

# COMMAND ----------

# silver_sales_enriched already has Quarter and Month_Name — reuse them
dim_date = train_df \
    .select('Date', 'year', 'month', 'Quarter', 'Month_Name', 'Weekend_Flag').distinct() \
    .withColumn('date_key',   col('Date').cast('string').substr(1, 10)) \
    .withColumn('Day',        dayofmonth(col('Date'))) \
    .withColumn('WeekOfYear', weekofyear(col('Date'))) \
    .withColumn('DayOfWeek',  dayofweek(col('Date'))) \
    .withColumnRenamed('year',         'Year') \
    .withColumnRenamed('month',        'Month') \
    .withColumnRenamed('Month_Name',   'MonthName') \
    .withColumnRenamed('Weekend_Flag', 'IsWeekend')

dim_date.write.format('delta') \
    .mode('overwrite') \
    .option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.dim_date')

print('dim_date created — rows:', dim_date.count())
dim_date.show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Dim Promotion

# COMMAND ----------

dim_promotion = train_df \
    .select('Promo', 'SchoolHoliday', 'StateHoliday').distinct() \
    .withColumn('promo_key', monotonically_increasing_id()) \
    .withColumn('PromoDescription',
        when(col('Promo') == 1, 'Active Promo').otherwise('No Promo')) \
    .withColumn('HolidayType',
        when(col('StateHoliday') == 'a', 'Public Holiday')
        .when(col('StateHoliday') == 'b', 'Easter Holiday')
        .when(col('StateHoliday') == 'c', 'Christmas')
        .otherwise('No Holiday')) \
    .withColumn('SchoolHolidayFlag',
        when(col('SchoolHoliday') == 1, 'School Holiday').otherwise('No School Holiday'))

dim_promotion.write.format('delta') \
    .mode('overwrite') \
    .option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.dim_promotion')

print('dim_promotion created — rows:', dim_promotion.count())
dim_promotion.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Fact Sales — Broadcast Join

# COMMAND ----------

from pyspark.sql.functions import broadcast, row_number
from pyspark.sql.window import Window

# row_number for deterministic stable fact_key across runs
# Keep ALL rows including Open=0 — row filtering handled in fact_sales_masked view
# Promo2 excluded — not present in silver_sales_enriched
fact_sales = (
    train_df
    .join(
        broadcast(dim_promotion.select('promo_key', 'Promo', 'SchoolHoliday', 'StateHoliday')),
        on=['Promo', 'SchoolHoliday', 'StateHoliday'], how='left'
    )
    .withColumn('fact_key', row_number().over(Window.orderBy('Store', 'Date')))
    .select(
        'fact_key', 'Store', 'Date', 'Sales', 'Customers',
        'Open', 'Promo', 'StateHoliday', 'SchoolHoliday',
        'StoreType', 'Assortment', 'CompetitionDistance',
        'Sales_Per_Customer', 'Weekend_Flag', 'Quarter', 'Month_Name',
        'year', 'month', 'promo_key'
    )
)

fact_sales.write.format('delta') \
    .mode('overwrite') \
    .option('overwriteSchema', 'true') \
    .partitionBy('year', 'month') \
    .saveAsTable(f'{GOLD_DB}.fact_sales')

print('fact_sales created — rows:', spark.table(f'{GOLD_DB}.fact_sales').count())
spark.table(f'{GOLD_DB}.fact_sales').show(5)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Gold KPIs — Business Insights

# COMMAND ----------

from pyspark.sql.functions import avg, sum, count, round as spark_round

sep  = '=' * 70
sep2 = '-' * 70

# 1. Promo vs No Promo
promo = fact_sales.groupBy('Promo').agg(
    spark_round(avg('Sales'), 2).alias('AvgSales'),
    spark_round(avg('Customers'), 2).alias('AvgCustomers'),
    count('*').alias('Records')
).orderBy('Promo')

promo.write.format('delta').mode('overwrite').option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.kpi_promo_impact')

no_p = promo.filter(col('Promo') == 0).collect()[0]
wi_p = promo.filter(col('Promo') == 1).collect()[0]
lift = round((wi_p['AvgSales'] - no_p['AvgSales']) / no_p['AvgSales'] * 100, 2)

print(sep)
print('  INSIGHT 1 : PROMO IMPACT')
print(sep2)
print(f"  {'Metric':<25} {'No Promo':>12} {'With Promo':>12} {'Lift':>10}")
print(sep2)
print(f"  {'Avg Sales':<25} {no_p['AvgSales']:>12,.2f} {wi_p['AvgSales']:>12,.2f} {lift:>+9.2f}%")
print(f"  {'Avg Customers':<25} {no_p['AvgCustomers']:>12,.2f} {wi_p['AvgCustomers']:>12,.2f}")
print(f"  {'Records':<25} {no_p['Records']:>12,} {wi_p['Records']:>12,}")
print(sep)
print('kpi_promo_impact saved to Gold')

# COMMAND ----------

# 2. Store Type Performance — uses Sales_Per_Customer from silver
st = fact_sales.groupBy('StoreType').agg(
    spark_round(avg('Sales'), 2).alias('AvgSales'),
    spark_round(avg('Customers'), 2).alias('AvgCustomers'),
    spark_round(avg('Sales_Per_Customer'), 2).alias('AvgSalesPerCust'),
    count('*').alias('Records')
).orderBy('StoreType')

st.write.format('delta').mode('overwrite').option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.kpi_store_type_performance')

print(sep)
print('  INSIGHT 2 : STORE TYPE PERFORMANCE')
print(sep2)
print(f"  {'StoreType':<12} {'AvgSales':>12} {'AvgCustomers':>14} {'SalesPerCust':>14} {'Records':>10}")
print(sep2)
for row in st.collect():
    print(f"  {str(row['StoreType']):<12} {row['AvgSales']:>12,.2f} {row['AvgCustomers']:>14,.2f} {row['AvgSalesPerCust']:>14,.2f} {row['Records']:>10,}")
print(sep)
print('kpi_store_type_performance saved to Gold')

# COMMAND ----------

# 3. Holiday Impact — open stores only (Open=1) to exclude closed-day zeros
hol = fact_sales.filter(col('Open') == 1).groupBy('StateHoliday').agg(
    spark_round(avg('Sales'), 2).alias('AvgSales'),
    count('*').alias('Records')
).orderBy('StateHoliday')

hol.write.format('delta').mode('overwrite').option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.kpi_holiday_impact')

holiday_map = {'0': 'No Holiday', 'a': 'Public', 'b': 'Easter', 'c': 'Christmas'}

print(sep)
print('  INSIGHT 3 : HOLIDAY IMPACT')
print(sep2)
print(f"  {'Holiday Type':<15} {'AvgSales':>12} {'Records':>10}")
print(sep2)
for row in hol.collect():
    htype = holiday_map.get(str(row['StateHoliday']), row['StateHoliday'])
    print(f"  {htype:<15} {row['AvgSales']:>12,.2f} {row['Records']:>10,}")
print(sep)
print('kpi_holiday_impact saved to Gold')

# COMMAND ----------

# 4. Top 10 & Bottom 10 Stores
store_perf = fact_sales.groupBy('Store').agg(
    spark_round(avg('Sales'), 2).alias('AvgSales'),
    spark_round(sum('Sales'), 2).alias('TotalSales'),
    count('*').alias('Days')
)

store_perf.write.format('delta').mode('overwrite').option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.kpi_store_performance')

print(sep)
print('  INSIGHT 4 : TOP 10 STORES')
print(sep2)
print(f"  {'Store':>6} {'AvgSales':>12} {'TotalSales':>14} {'Days':>8}")
print(sep2)
for row in store_perf.orderBy(col('AvgSales').desc()).limit(10).collect():
    print(f"  {row['Store']:>6} {row['AvgSales']:>12,.2f} {row['TotalSales']:>14,.2f} {row['Days']:>8,}")

print(f"\n  BOTTOM 10 STORES")
print(sep2)
print(f"  {'Store':>6} {'AvgSales':>12} {'TotalSales':>14} {'Days':>8}")
print(sep2)
for row in store_perf.orderBy(col('AvgSales').asc()).limit(10).collect():
    print(f"  {row['Store']:>6} {row['AvgSales']:>12,.2f} {row['TotalSales']:>14,.2f} {row['Days']:>8,}")
print(sep)
print('kpi_store_performance saved to Gold')

# COMMAND ----------

# 5. Monthly Sales Trend — uses year, month, Month_Name already in fact_sales from silver
monthly = fact_sales \
    .groupBy('year','month','Month_Name').agg(
        spark_round(avg('Sales'), 2).alias('AvgSales'),
        spark_round(sum('Sales'), 2).alias('TotalSales')
    ).orderBy('year','month')

monthly.write.format('delta').mode('overwrite').option('overwriteSchema', 'true') \
    .saveAsTable(f'{GOLD_DB}.kpi_monthly_trend')

print(sep)
print('  INSIGHT 5 : MONTHLY SALES TREND')
print(sep2)
print(f"  {'Year':>6} {'Month':<12} {'AvgSales':>12} {'TotalSales':>14}")
print(sep2)
for row in monthly.collect():
    print(f"  {row['year']:>6} {row['Month_Name']:<12} {row['AvgSales']:>12,.2f} {row['TotalSales']:>14,.2f}")
print(sep)
print('kpi_monthly_trend saved to Gold')

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Column & Row Masking

# COMMAND ----------

# ── Column Masking ──
# SHA-256 hash Store ID — stable irreversible token for analysts.
# ── Row Masking ──
# WHERE Open = 1 in the VIEW only — fact_sales retains all rows for audit.

spark.sql(f"""
    CREATE OR REPLACE VIEW {GOLD_DB}.fact_sales_masked AS
    SELECT
        sha2(CAST(Store AS STRING), 256) AS Store_Token,
        Date,
        Sales,
        Customers,
        StoreType,
        Assortment,
        CompetitionDistance,
        Sales_Per_Customer,
        Weekend_Flag,
        Quarter,
        Month_Name,
        year  AS Year,
        month AS Month
    FROM {GOLD_DB}.fact_sales
    WHERE Open = 1
""")

print('fact_sales_masked view created')
print('  Column masking : Store -> sha2(Store, 256)')
print('  Row masking    : WHERE Open = 1 (closed-store rows hidden from analysts)')
spark.sql(f'SELECT Store_Token, Date, Sales, StoreType FROM {GOLD_DB}.fact_sales_masked LIMIT 5').show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Gold Layer Validation

# COMMAND ----------

# ── OPTIMIZE Gold Tables ─────────────────────────────────────
# Compact small files after overwrite writes.
# ZORDER fact_sales by Store + Date — most Gold queries filter on these.

for tbl in ['dim_store', 'dim_date', 'dim_promotion']:
    try:
        spark.sql(f'OPTIMIZE {GOLD_DB}.{tbl}')
        print(f'OPTIMIZE completed : {tbl}')
    except Exception as e:
        print(f'OPTIMIZE skipped for {tbl}: {e}')

try:
    spark.sql(f'OPTIMIZE {GOLD_DB}.fact_sales ZORDER BY (Store, Date)')
    print('OPTIMIZE + ZORDER completed : fact_sales (Store, Date)')
except Exception as e:
    print(f'OPTIMIZE/ZORDER skipped for fact_sales: {e}')


# COMMAND ----------

print(sep)
print('  GOLD LAYER VALIDATION')
print(sep2)

gold_tables = [
    'fact_sales', 'dim_store', 'dim_date', 'dim_promotion',
    'kpi_promo_impact', 'kpi_store_type_performance',
    'kpi_holiday_impact', 'kpi_store_performance', 'kpi_monthly_trend'
]

failed = []
for tbl in gold_tables:
    cnt = spark.sql(f'SELECT COUNT(*) as cnt FROM {GOLD_DB}.{tbl}').collect()[0]['cnt']
    status = 'PASS' if cnt > 0 else 'FAIL'
    print(f'  [{status}] {tbl:<35} : {cnt:,} rows')
    if cnt == 0:
        failed.append(tbl)

print(sep)
if failed:
    raise Exception(f'Gold validation FAILED — empty tables: {failed}')
else:
    print('  Gold Layer complete — all tables populated.')

# COMMAND ----------

