#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Structured Streaming 实时窗口统计 —— 01 电商推荐 · 第 6 步
读 Kafka 历史回放事件，按 5 分钟窗口统计订单数 + 最热商品，写 MySQL realtime_statistics。

运行（workspace 容器内）：
  docker compose exec -T workspace /opt/spark/bin/spark-submit \
    --master local[2] --driver-memory 1g --conf spark.sql.shuffle.partitions=2 \
    /lab/p01/realtime.py p01_ecommerce_events
"""
import argparse

import pymysql
from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql import Window

parser = argparse.ArgumentParser()
parser.add_argument("topic", default="p01_ecommerce_events")
parser.add_argument("--checkpoint", default="/checkpoints/p01_realtime")
parser.add_argument("--table", default="realtime_statistics", help="写哪个结果表（回放演示用独立表）")
args = parser.parse_args()

spark = SparkSession.builder.appName("p01-realtime") \
    .config("spark.sql.session.timeZone", "UTC").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# 消息结构（总说明 5.1）：event_id / event_time / source / event_type / payload(嵌套结构)
payload_schema = T.StructType([
    T.StructField("stock_code", T.StringType()),
    T.StructField("quantity", T.IntegerType()),
    T.StructField("customer_id", T.StringType()),
    T.StructField("country", T.StringType()),
])
schema = T.StructType([
    T.StructField("event_id", T.StringType()),
    T.StructField("event_time", T.StringType()),
    T.StructField("source", T.StringType()),
    T.StructField("event_type", T.StringType()),
    T.StructField("payload", payload_schema),
])

raw = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "kafka:9092")
    .option("subscribe", args.topic)
    .option("startingOffsets", "earliest")
    .option("maxOffsetsPerTrigger", 20000)
    .load()
)

events = (
    raw.select(F.from_json(F.col("value").cast("string"), schema).alias("e"))
    .select(
        F.col("e.event_id").alias("event_id"),
        F.col("e.event_time").alias("event_time"),
        F.col("e.source").alias("source"),
        F.col("e.event_type").alias("event_type"),
        F.col("e.payload.stock_code").alias("stock_code"),
        F.col("e.payload.quantity").alias("quantity"),
        F.col("e.payload.customer_id").alias("customer_id"),
        F.col("e.payload.country").alias("country"),
    )
    .withColumn("ts", F.to_timestamp("event_time"))
    .filter("ts IS NOT NULL AND stock_code IS NOT NULL")
)

# 5 分钟窗口，按商品计数
windowed = (
    events.withWatermark("ts", "60 seconds")
    .groupBy(F.window("ts", "5 minutes"), "stock_code")
    .count()
)


def connect():
    return pymysql.connect(
        host="mysql", user="student", password="lab_student_only_2026",
        database="practicum", charset="utf8mb4", autocommit=False,
        ssl={"check_hostname": False},
    )


def save_batch(frame, batch_id):
    # 每个窗口：总订单数 + 最热商品（count 最大）
    per_item = frame.withColumn(
        "rn", F.row_number().over(Window.partitionBy("window").orderBy(F.desc("count")))
    )
    top_item = per_item.filter("rn == 1").select(
        F.col("window.start").alias("window_start"),
        F.col("stock_code").alias("top_item"),
    )
    per_window = frame.groupBy("window").agg(F.sum("count").alias("order_count")).select(
        F.col("window.start").alias("window_start"),
        F.col("window.end").alias("window_end"),
        "order_count",
    )
    result = per_window.join(top_item, "window_start", "left")
    rows = result.collect()

    with connect() as conn:
        with conn.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO {args.table}(window_start, window_end, order_count, top_item) "
                "VALUES(%s,%s,%s,%s) ON DUPLICATE KEY UPDATE order_count=VALUES(order_count), top_item=VALUES(top_item)",
                [(r.window_start, r.window_end, r.order_count, r.top_item) for r in rows],
            )
        conn.commit()
    print("STREAM_BATCH", batch_id, "WINDOW_ROWS", len(rows))


query = (
    windowed.writeStream.outputMode("update")
    .foreachBatch(save_batch)
    .option("checkpointLocation", args.checkpoint)
    .trigger(availableNow=True)
    .start()
)
query.awaitTermination()
spark.stop()
