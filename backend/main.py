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

import numpy as np
import torch
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from .db import connect

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "artifacts", "itemcf_model.pkl")
NCF_PATH = os.path.join(PROJECT_ROOT, "model", "artifacts", "ncf_model.pt")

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

# 启动时加载 NCF 模型（若已生成）
NCF = None
if os.path.exists(NCF_PATH):
    import sys
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    from model.ncf_model import NeuMF
    ckpt = torch.load(NCF_PATH, map_location="cpu", weights_only=False)
    ncf = NeuMF(ckpt["num_users"], ckpt["num_items"], ckpt["embed_dim"],
                ckpt["mlp_layers"], 0.0)
    ncf.load_state_dict(ckpt["model_state"])
    ncf.eval()
    NCF = ckpt
    NCF["model"] = ncf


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
    """实时窗口统计结果（按时间倒序，返回最新 limit 条）。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM realtime_statistics ORDER BY window_start DESC LIMIT %s", (limit,)
            )
            rows = cur.fetchall()
    return rows


@app.get("/api/statistics/realtime/meta")
def realtime_meta():
    """实时窗口总览：正式表总数 + 演示表总数 + 时间范围。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n, MIN(window_start) AS mn, MAX(window_start) AS mx FROM realtime_statistics")
            a = cur.fetchone()
            try:
                cur.execute("SELECT COUNT(*) AS n FROM realtime_demo_statistics")
                b = cur.fetchone()
                demo_n = b["n"]
            except Exception:
                demo_n = 0
    return {
        "total": a["n"], "min_time": str(a["mn"]) if a["mn"] else None,
        "max_time": str(a["mx"]) if a["mx"] else None,
        "demo_total": demo_n,
    }


@app.get("/api/statistics/realtime/demo")
def realtime_demo(limit: int = Query(30, ge=1, le=500)):
    """回放演示的窗口统计（独立表，不污染正式数据）。返回最新 limit 条 + 总数。"""
    with connect() as conn:
        with conn.cursor() as cur:
            try:
                cur.execute("SELECT COUNT(*) AS n FROM realtime_demo_statistics")
                total = cur.fetchone()["n"]
            except Exception:
                total = 0
            try:
                cur.execute(
                    "SELECT * FROM realtime_demo_statistics ORDER BY window_start DESC LIMIT %s",
                    (limit,),
                )
                rows = cur.fetchall()
            except Exception:
                rows = []
    return {"items": rows, "count": len(rows), "total": total}


# ---- 回放演示：点一下往 Kafka 发一小批历史事件，Streaming 立刻算一批（不等5分钟）----
REPLAY_STATE_FILE = os.path.join(PROJECT_ROOT, "data", "replay_cursor.json")
REPLAY_TOPIC = "p01_replay_demo"
REPLAY_BATCH = 3000  # 每次回放 3000 条（checkpoint 每次用时间戳新建，见 replay_demo 接口）


def _docker_compose(*args):
    """在 bigdata-lab 目录跑 docker compose 命令（回放演示用）。"""
    import subprocess
    lab = os.path.join(os.path.dirname(PROJECT_ROOT), "bigdata-lab")
    cmd = ["docker", "compose", "--project-directory", lab,
           "-f", os.path.join(lab, "compose.yaml"),
           "-f", os.path.join(lab, "compose.host.yaml"),
           "-p", "bdprac-20261206", "--profile", "streaming"] + list(args)
    env = dict(os.environ)
    env["MSYS_NO_PATHCONV"] = "1"
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)


@app.post("/api/realtime/replay")
def replay_demo():
    """回放演示：重建 demo topic → 发一批 3000 条 → Streaming availableNow 立刻统计一批窗口。

    每次点按钮都重建 topic（只保留本批 3000 条），避免 topic 越攒越大导致重读超时；
    每次用新的 checkpoint 路径，避免旧 offset 状态冲突。
    """
    import json
    import time

    # 读游标（发到第几条了）
    cursor = 0
    if os.path.exists(REPLAY_STATE_FILE):
        with open(REPLAY_STATE_FILE, encoding="utf-8") as f:
            cursor = json.load(f).get("offset", 0)

    kafka = ("exec", "-T", "kafka", "/opt/kafka/bin/kafka-topics.sh",
             "--bootstrap-server", "kafka:9092")

    # 0) 重建 demo topic（只保留本批，保证每次只读 3000 条、速度恒定）
    _docker_compose(*kafka, "--delete", "--topic", REPLAY_TOPIC)
    time.sleep(2)
    r0 = _docker_compose(*kafka, "--create", "--topic", REPLAY_TOPIC,
                         "--partitions", "1", "--replication-factor", "1")
    if r0.returncode != 0 and "already exists" not in (r0.stderr or ""):
        return {"ok": False, "stage": "topic", "error": r0.stderr[-300:]}

    # 1) Producer 发一批（offset 从游标开始）
    r1 = _docker_compose("exec", "-T", "workspace", "python3", "/lab/p01/replay.py",
                         "--topic", REPLAY_TOPIC, "--offset", str(cursor), "--limit", str(REPLAY_BATCH))
    if r1.returncode != 0:
        return {"ok": False, "stage": "produce", "error": r1.stderr[-500:]}

    # 2) Streaming availableNow 消费本批（全新 checkpoint 路径），立刻算完
    ckpt = f"/checkpoints/p01_replay_demo_{int(time.time())}"
    r2 = _docker_compose("exec", "-T", "workspace", "/opt/spark/bin/spark-submit",
                         "--master", "local[2]", "--driver-memory", "1g",
                         "--conf", "spark.sql.shuffle.partitions=2",
                         "/lab/p01/realtime.py", REPLAY_TOPIC,
                         "--checkpoint", ckpt,
                         "--table", "realtime_demo_statistics")
    if r2.returncode != 0:
        return {"ok": False, "stage": "stream", "error": r2.stderr[-500:]}

    # 3) 游标前进
    new_cursor = cursor + REPLAY_BATCH
    os.makedirs(os.path.dirname(REPLAY_STATE_FILE), exist_ok=True)
    with open(REPLAY_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump({"offset": new_cursor}, f)

    # 4) 返回演示窗口数（前端刷新用）
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM realtime_demo_statistics")
            n = cur.fetchone()["n"]
    return {"ok": True, "produced": REPLAY_BATCH, "offset": new_cursor, "demo_windows": n}


@app.get("/api/model/metrics")
def model_metrics():
    """模型评价指标。"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM model_metrics ORDER BY model_name")
            rows = cur.fetchall()
    return rows


@app.get("/api/model/recommend")
def recommend(customer_id: str = Query(...), k: int = Query(10, ge=1, le=50),
              model: str = Query("itemcf")):
    """对指定用户生成 Top-K 推荐，model 可选 popular / itemcf / ncf。"""
    item_desc = MODEL.get("item_desc", {}) if MODEL else {}
    history = MODEL["user_items"].get(customer_id, []) if MODEL else []

    # ---- 热门基准：直接取购买次数最多的 Top-K 商品 ----
    if model == "popular":
        if MODEL is None:
            return {"customer_id": customer_id, "model": model, "items": [], "note": "模型未加载"}
        # 用全量购买次数统计热门（从 user_items 反推每个商品被购买的用户数）
        count = defaultdict(int)
        for items in MODEL["user_items"].values():
            for it in items:
                count[it] += 1
        top = sorted(count.items(), key=lambda x: -x[1])[:k]
        return {
            "customer_id": customer_id, "model": model,
            "history_count": len(history),
            "items": [{"stock_code": s, "description": item_desc.get(s, ""), "score": float(c)}
                      for s, c in top],
        }

    # ---- ItemCF 协同过滤 ----
    if model == "itemcf":
        if MODEL is None:
            return {"customer_id": customer_id, "model": model, "items": [], "note": "模型未加载"}
        scores = defaultdict(float)
        for item in history:
            for sim_item, score in MODEL["item_sim_top"].get(item, []):
                scores[sim_item] += score
        for item in history:
            scores.pop(item, None)
        top = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return {
            "customer_id": customer_id, "model": model,
            "history_count": len(history),
            "items": [{"stock_code": s, "description": item_desc.get(s, ""), "score": round(sc, 4)}
                      for s, sc in top],
        }

    # ---- NCF 神经协同过滤 ----
    if model == "ncf":
        if NCF is None:
            return {"customer_id": customer_id, "model": model, "items": [], "note": "NCF 模型未加载"}
        uidx = NCF["user2idx"].get(customer_id)
        if uidx is None:
            return {"customer_id": customer_id, "model": model, "history_count": 0,
                    "items": [], "note": "该用户不在 NCF 训练集（无历史）"}
        net = NCF["model"]
        bought = set(MODEL["user_items"].get(customer_id, []))
        # 对全部商品打分（排除已购）
        all_items = list(NCF["item2idx"].values())  # idx 集合
        cand = [i for i in all_items if NCF["idx2item"].get(i) not in bought]
        with torch.no_grad():
            u = torch.full((len(cand),), uidx, dtype=torch.long)
            it = torch.tensor(cand, dtype=torch.long)
            sc = net(u, it).numpy()
        top_idx = np.argsort(-sc)[:k]
        items = []
        for j in top_idx:
            code = NCF["idx2item"].get(int(cand[j]))
            items.append({"stock_code": code, "description": item_desc.get(code, ""),
                          "score": round(float(sc[j]), 4)})
        return {"customer_id": customer_id, "model": model,
                "history_count": len(bought), "items": items}

    return {"customer_id": customer_id, "model": model, "items": [], "note": "未知模型"}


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
    """购买行为分析：按国家统计 + 按商品 Top-N + 按月时间维度。"""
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
            # 按月的购买统计（时间维度）：读全量月度统计（不抽样，来自 batch_statistics）
            cur.execute(
                "SELECT dim_value AS month, value AS n FROM batch_statistics "
                "WHERE dimension='month' ORDER BY dim_value"
            )
            by_month = cur.fetchall()
    return {"by_country": countries, "top_items": top_items, "by_month": by_month}
