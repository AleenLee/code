#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UCI Online Retail II 首年表清洗 + 用户-商品交互构建
01 电商购买行为分析与商品推荐系统 · 第 4 步（Spark 批处理）

清洗口径（建议书参考答案：约 393,634 交互 / 4,285 用户 / 4,006 商品）：
  1. 取消订单：Invoice 以 C 开头 -> 剔除
  2. 退货/调整：Quantity <= 0 -> 剔除
  3. 异常价格：Price <= 0 -> 剔除
  4. 缺失用户：Customer ID 为空 -> 剔除
  5. 重复记录：Invoice + StockCode 去重

运行方式（在 bigdata-lab 目录下，workspace 容器内）：
  docker compose exec -T workspace /opt/spark/bin/spark-submit \
    --master local[2] --driver-memory 1g --conf spark.sql.shuffle.partitions=2 \
    /lab/p01/clean.py

    docker compose exec -T workspace /opt/spark/bin/spark-submit --master local[2] --driver-memory 1g --conf spark.sql.shuffle.partitions=2 /lab/p01/clean.py

"""
from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("p01-ecommerce-clean").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# 1. 读 HDFS 原始数据
df = (
    spark.read.option("header", True).option("inferSchema", True)
    .csv("hdfs://namenode:9000/lab/p01/raw/online_retail_year1.csv")
)

# 2. 清洗
clean = (
    df.filter(
        (~F.col("Invoice").startswith("C"))                     # 剔除取消单
        & (F.col("Quantity").cast("int") > 0)                     # 剔除退货/非正数量
        & (F.col("Price").cast("double") > 0)                 # 剔除异常价格
        & F.col("Customer ID").isNotNull()                         # 剔除缺用户
        & (F.trim(F.col("Customer ID").cast("string")) != "")      # 空字符串也算缺失
    )
    .dropDuplicates(["Invoice", "StockCode"])                   # 去重
)

# 3. 对答案
n_interactions = clean.count()
n_users = clean.select("Customer ID").distinct().count()
n_items = clean.select("StockCode").distinct().count()
print("=" * 50)
print(f"清洗后交互数 = {n_interactions}   (参考 393634)")
print(f"用户数       = {n_users}   (参考 4285)")
print(f"商品数       = {n_items}   (参考 4006)")
print("=" * 50)

# 4. 构建用户-商品交互（购买次数 + 购买总量），写 feature 层
interaction = clean.groupBy("Customer ID", "StockCode").agg(
    F.count("*").alias("buy_count"),#这个用户一共下过几次这个商品的订单。
    F.sum("Quantity").alias("buy_quantity"),#这个用户购买该商品的总数量。
)
#parquet，列式存储，Spark、推荐模型读取更快，比 csv 适合大数据。
interaction.write.mode("overwrite").parquet(
    "hdfs://namenode:9000/lab/p01/feature/interaction"
)

# 5. 清洗后订单子集写 clean 层（供后续行为分析）
clean.write.mode("overwrite").parquet("hdfs://namenode:9000/lab/p01/clean/orders")

# 6. 汇总结果写入 MySQL batch_statistics（总说明 4.3：应用所需的汇总结果写入 MySQL）
import pymysql

conn = pymysql.connect(host="mysql", user="student", password="lab_student_only_2026",
                       database="practicum", charset="utf8mb4", autocommit=False,
                       ssl={"check_hostname": False})
cur = conn.cursor()
cur.execute("DELETE FROM batch_statistics WHERE dimension='overall'")
cur.executemany(
    "INSERT INTO batch_statistics(stat_date, dimension, dim_value, metric, value) VALUES(CURDATE(),'overall','-',%s,%s)",
    [("interactions", n_interactions), ("users", n_users), ("items", n_items)],
)
# 按月订单数（全量，时间维度）
monthly = (
    clean.withColumn("month", F.date_format("InvoiceDate", "yyyy-MM"))
    .groupBy("month").count().orderBy("month").collect()
)
cur.execute("DELETE FROM batch_statistics WHERE dimension='month'")
cur.executemany(
    "INSERT INTO batch_statistics(stat_date, dimension, dim_value, metric, value) VALUES(%s,'month',%s,'orders',%s)",
    [(f"{r['month']}-01", r["month"], r["count"]) for r in monthly],
)
conn.commit()
conn.close()
print("BATCH_STATS_WRITTEN overall=3 month=", len(monthly))

print("CLEAN_DONE")
spark.stop()
