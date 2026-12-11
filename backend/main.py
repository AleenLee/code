# -*- coding: utf-8 -*-
"""
FastAPI 后端 —— 01 电商购买行为分析与商品推荐系统 · 第 7 步
提供数据查询、统计结果和推荐接口，前端经此取数。

运行：./.venv/Scripts/python.exe -m uvicorn backend.main:app --reload
接口文档：http://127.0.0.1:8000/docs
"""
import os
import pickle
from collections import defaultdict

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from .db import connect

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "artifacts", "itemcf_model.pkl")

app = FastAPI(title="电商购买行为分析与商品推荐系统 API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 启动时加载 ItemCF 模型（若已生成）
MODEL = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        MODEL = pickle.load(f)


@app.get("/api/overview")
def overview():
    """首页核心指标。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT metric, value FROM batch_statistics WHERE dimension='overall'")
            stats = {r["metric"]: r["value"] for r in cur.fetchall()}
            cur.execute("SELECT COUNT(*) AS n FROM realtime_statistics")
            windows = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM model_metrics")
            models = cur.fetchone()["n"]
    return {
        "interactions": stats.get("interactions"),
        "users": stats.get("users"),
        "items": stats.get("items"),
        "realtime_windows": windows,
        "model_count": models,
    }


@app.get("/api/data/sources")
def data_sources():
    """数据源说明。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM project_info")
            rows = cur.fetchall()
    return rows


@app.get("/api/statistics/batch")
def batch_statistics():
    """批处理统计结果。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM batch_statistics ORDER BY metric")
            rows = cur.fetchall()
    return rows


@app.get("/api/statistics/realtime")
def realtime_statistics(limit: int = Query(50, ge=1, le=500)):
    """实时窗口统计结果（按时间倒序）。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM realtime_statistics ORDER BY window_start DESC LIMIT %s", (limit,)
            )
            rows = cur.fetchall()
    return rows


@app.get("/api/model/metrics")
def model_metrics():
    """模型评价指标。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM model_metrics ORDER BY model_name")
            rows = cur.fetchall()
    return rows


@app.get("/api/model/recommend")
def recommend(customer_id: str = Query(...), k: int = Query(10, ge=1, le=50)):
    """对指定用户生成 Top-K 推荐（ItemCF）。"""
    if MODEL is None:
        return {"customer_id": customer_id, "items": [], "note": "模型未加载"}
    history = MODEL["user_items"].get(customer_id, [])
    scores = defaultdict(float)
    for item in history:
        for sim_item, score in MODEL["item_sim_top"].get(item, []):
            scores[sim_item] += score
    for item in history:
        scores.pop(item, None)
    top = sorted(scores.items(), key=lambda x: -x[1])[:k]
    item_desc = MODEL.get("item_desc", {})
    return {
        "customer_id": customer_id,
        "history_count": len(history),
        "items": [
            {"stock_code": s, "description": item_desc.get(s, ""), "score": round(sc, 4)}
            for s, sc in top
        ],
    }


@app.get("/api/data/records")
def data_records(limit: int = Query(20, ge=1, le=100)):
    """业务数据样例（清洗后订单子集）。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM business_data_orders LIMIT %s", (limit,))
            rows = cur.fetchall()
    return rows


@app.get("/api/data/products")
def products(page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=1000)):
    """商品目录（爬虫采集），分页查询。"""
    offset = (page - 1) * page_size
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM products")
            total = cur.fetchone()["total"]
            cur.execute(
                "SELECT * FROM products ORDER BY id LIMIT %s OFFSET %s", (page_size, offset)
            )
            rows = cur.fetchall()
    return {"total": total, "page": page, "page_size": page_size, "items": rows}


@app.get("/api/statistics/behavior")
def behavior():
    """购买行为分析：按国家统计 + 按商品 Top-N。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT country, COUNT(*) AS n FROM business_data_orders "
                "GROUP BY country ORDER BY n DESC LIMIT 10"
            )
            countries = cur.fetchall()
            cur.execute(
                "SELECT stock_code, COUNT(*) AS n, SUM(quantity) AS qty FROM business_data_orders "
                "GROUP BY stock_code ORDER BY n DESC LIMIT 10"
            )
            top_items = cur.fetchall()
    return {"by_country": countries, "top_items": top_items}
