#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
保存 ItemCF 模型（商品相似度 Top-N + 用户历史），供后端推荐接口加载。
运行：./.venv/Scripts/python.exe model/save_model.py
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def main():
    df = pd.read_parquet("data/feature/orders_local/")
    df = df[["Customer ID", "StockCode", "Description"]].copy()
    df["Customer ID"] = df["Customer ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df = df.drop_duplicates()

    ui = pd.crosstab(df["Customer ID"], df["StockCode"]).astype(np.float32)
    items = ui.columns.tolist()
    item_sim = cosine_similarity(ui.T, dense_output=True)

    # 每个商品保留 Top-50 相似商品（排除自身，只留正相似度）
    item_sim_top = {}
    for i, item in enumerate(items):
        scores = item_sim[i]
        order = np.argsort(-scores)[1:51]
        item_sim_top[item] = [(items[j], float(scores[j])) for j in order if scores[j] > 0]

    user_items = df.groupby("Customer ID")["StockCode"].apply(list).to_dict()

    # 商品编号 → 商品名 映射（供推荐接口返回商品名）
    item_desc = df.drop_duplicates("StockCode").set_index("StockCode")["Description"].to_dict()

    os.makedirs("model/artifacts", exist_ok=True)
    with open("model/artifacts/itemcf_model.pkl", "wb") as f:
        pickle.dump({"item_sim_top": item_sim_top, "user_items": user_items, "item_desc": item_desc}, f)
    print("MODEL_SAVED items=", len(items), "users=", len(user_items))


if __name__ == "__main__":
    main()
