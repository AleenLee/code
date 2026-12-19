#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 Kafka 回放的"事件流文件" events.jsonl —— 01 电商推荐 · 第 6 步
==============================================================
从清洗后的订单（data/feature/orders_local，Parquet）生成历史事件流文件：
  - 按 InvoiceDate 时间升序排序（历史回放要按时间顺序）
  - 每条事件输出 JSON，格式遵循总说明 5.1：
    { event_id, event_time, source, event_type, payload{stock_code, quantity, customer_id, country} }
  - 全量 394,960 条

产出：bigdata-lab/p01/events.jsonl（容器里的 /lab/p01/events.jsonl）
运行：
  ./.venv/Scripts/python.exe producer/build_events.py
"""
import argparse
import json
import os

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/feature/orders_local", help="清洗后订单 Parquet 目录")
    parser.add_argument("--out", default="../bigdata-lab/p01/events.jsonl", help="输出事件流文件")
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).sort_values("InvoiceDate")

    def to_event(r):
        cid = str(r["Customer ID"]).strip()
        if cid.endswith(".0"):
            cid = cid[:-2]
        return json.dumps({
            "event_id": f"{r['Invoice']}_{r['StockCode']}",
            "event_time": r["InvoiceDate"].strftime("%Y-%m-%d %H:%M:%S"),
            "source": "uci-online-retail",
            "event_type": "purchase",
            "payload": {
                "stock_code": str(r["StockCode"]),
                "quantity": int(r["Quantity"]),
                "customer_id": cid,
                "country": str(r["Country"]),
            },
        }, ensure_ascii=False)

    lines = df.apply(to_event, axis=1).tolist()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("EVENTS_GENERATED", len(lines), "->", args.out)


if __name__ == "__main__":
    main()
