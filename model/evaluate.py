#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推荐模型评价 —— 01 电商购买行为分析与商品推荐系统
==================================================
作用：加载已保存的 ItemCF 模型（model/artifacts/itemcf_model.pkl），
在测试集上计算 Recall@K / Precision@K / NDCG@K，输出评价报告。

说明：train.py 训练时会直接算指标；本脚本用于"独立复核"已保存模型的
效果（训练后重新评价），保证结果可复现。

运行：
  ./.venv/Scripts/python.exe model/evaluate.py
"""
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "artifacts", "itemcf_model.pkl")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "feature", "orders_local")
K = 10


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_test(data_dir):
    """leave-one-out 测试集（每个用户最后一次购买）——与 train.py 一致。"""
    df = pd.read_parquet(data_dir)
    df = df[["Customer ID", "StockCode", "InvoiceDate"]].copy()
    df["Customer ID"] = df["Customer ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).drop_duplicates(["Customer ID", "StockCode"])
    df = df.sort_values(["Customer ID", "InvoiceDate"])
    return df.groupby("Customer ID").tail(1)


def main():
    model = load_model()
    test = load_test(DATA_DIR)

    # 注意：save_model.py 的 user_items/item_sim_top 是用【全量数据】建的
    # （含 test 那一条），评价时必须把 test 那条从历史里排除，否则会出现
    # "测试答案被当作已购商品排除 → 永远不命中"的数据泄漏错误。
    test_pairs = set(zip(test["Customer ID"].astype(str), test["StockCode"].astype(str)))

    hits = 0
    ndcg = 0.0
    n_users = 0
    for _, row in test.iterrows():
        uid = str(row["Customer ID"])
        gt = str(row["StockCode"])
        history = [it for it in model["user_items"].get(uid, [])
                   if (uid, it) not in test_pairs]  # 排除测试那条，避免泄漏
        if not history:
            continue
        scores = defaultdict(float)
        for it in history:
            for sim_item, sc in model["item_sim_top"].get(it, []):
                scores[sim_item] += sc
        for it in history:
            scores.pop(it, None)
        top = [s for s, _ in sorted(scores.items(), key=lambda x: -x[1])[:K]]
        n_users += 1
        if gt in top:
            hits += 1
            rank = top.index(gt) + 1
            ndcg += 1.0 / np.log2(rank + 1)

    recall = hits / n_users if n_users else 0.0
    precision = hits / (n_users * K) if n_users else 0.0
    ndcg_at_k = ndcg / n_users if n_users else 0.0
    print("=" * 50)
    print(f"ItemCF 模型复核（K={K}，测试用户 {n_users}）")
    print(f"  Recall@{K}    = {recall:.4f}")
    print(f"  Precision@{K} = {precision:.4f}")
    print(f"  NDCG@{K}      = {ndcg_at_k:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
