#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推荐模型训练：热门商品基准 + ItemCF 协同过滤
01 电商购买行为分析与商品推荐系统 · 第 5 步（机器学习）

数据：HDFS /lab/p01/clean/orders 清洗后订单（含时间戳），已下载到本地 Parquet
划分：按每个用户时间排序，最后一次购买 = 测试集，其余 = 训练集（leave-one-out）
评价：Recall@K / Precision@K / NDCG@K（K 默认 10）

运行（Code/.venv）：
  ./.venv/Scripts/python.exe model/train.py --data data/feature/orders_local
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

K = 10


def load_and_split(data_dir):
    """读清洗后订单，做 leave-one-out 时间划分。"""
    df = pd.read_parquet(data_dir)
    df = df[["Customer ID", "StockCode", "InvoiceDate"]].copy()
    df["Customer ID"] = df["Customer ID"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df = df.drop_duplicates(["Customer ID", "StockCode"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df = df.sort_values(["Customer ID", "InvoiceDate"])
    test = df.groupby("Customer ID").tail(1)
    train = df.drop(test.index)
    return train, test


def popular_baseline(train, test):
    """热门商品基准：推荐训练集里购买次数最多的 Top-K 商品。"""
    popular = train.groupby("StockCode").size().sort_values(ascending=False)
    top_k = popular.head(K).index.tolist()
    hits = sum(1 for _, row in test.iterrows() if row["StockCode"] in top_k)
    return top_k, hits


def itemcf(train, test):
    """ItemCF：基于共同购买的商品相似度，按用户历史加权推荐。"""
    ui = pd.crosstab(train["Customer ID"], train["StockCode"]).astype(np.float32)
    items = ui.columns.tolist()
    user_list = ui.index.tolist()
    item_sim = cosine_similarity(ui.T, dense_output=True)
    scores = ui.values @ item_sim
    bought = ui.values > 0
    scores[bought] = -np.inf
    top_idx = np.argsort(-scores, axis=1)[:, :K]

    hits = 0
    ndcg = 0.0
    user2row = {u: i for i, u in enumerate(user_list)}
    test_users = test["Customer ID"].unique()
    for u in test_users:
        if u not in user2row:
            continue
        r = user2row[u]
        rec = [items[j] for j in top_idx[r]]
        gt = test[test["Customer ID"] == u]["StockCode"].iloc[0]
        if gt in rec:
            hits += 1
            rank = rec.index(gt) + 1
            ndcg += 1.0 / np.log2(rank + 1)
    return hits, ndcg, test_users


def evaluate(hits, ndcg, n_users):
    recall = hits / n_users if n_users else 0.0
    precision = hits / (n_users * K) if n_users else 0.0
    ndcg_at_k = ndcg / n_users if n_users else 0.0
    return recall, precision, ndcg_at_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/feature/orders_local", help="清洗后订单 Parquet 目录")
    args = parser.parse_args()

    train, test = load_and_split(args.data)
    print(f"训练集交互数 = {len(train)}，测试用户数 = {test['Customer ID'].nunique()}")

    # 1) 热门基准
    top_k, pop_hits = popular_baseline(train, test)
    r, p, n = evaluate(pop_hits, 0.0, test["Customer ID"].nunique())
    print(f"\n[热门基准] Recall@{K}={r:.4f}  Precision@{K}={p:.4f}")

    # 2) ItemCF
    icf_hits, icf_ndcg, test_users = itemcf(train, test)
    r, p, n = evaluate(icf_hits, icf_ndcg, len(test_users))
    print(f"[ItemCF]   Recall@{K}={r:.4f}  Precision@{K}={p:.4f}  NDCG@{K}={n:.4f}")

    print("\nTRAIN_DONE")


if __name__ == "__main__":
    main()
