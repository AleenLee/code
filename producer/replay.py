#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kafka 历史事件回放 Producer —— 01 电商推荐 · 第 6 步（实时处理）
把 UCI 历史交易按事件时间回放，逐条发送到 Kafka Topic。
标注"历史事件回放"，不是真实实时采集。

运行（workspace 容器内）：
  docker compose exec -T workspace python3 /lab/p01/replay.py --limit 5000
"""
import argparse
import json
from pathlib import Path

from kafka import KafkaProducer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="/lab/p01/events.jsonl", help="事件流文件")
    parser.add_argument("--topic", default="p01_ecommerce_events", help="Kafka Topic")
    parser.add_argument("--limit", type=int, default=0, help="回放条数上限，0=全部")
    parser.add_argument("--offset", type=int, default=0, help="从第几条开始发（分批续发用）")
    args = parser.parse_args()

    all_lines = Path(args.events).read_text(encoding="utf-8").splitlines()
    lines = all_lines[args.offset:]
    if args.limit:
        lines = lines[: args.limit]

    producer = KafkaProducer(
        bootstrap_servers="kafka:9092",
        acks="all",
        value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
    )
    for line in lines:
        producer.send(args.topic, json.loads(line))
    producer.flush()
    producer.close()
    print("PRODUCED", len(lines))


if __name__ == "__main__":
    main()
