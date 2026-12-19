#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
接口冒烟测试 —— 01 电商购买行为分析与商品推荐系统
==================================================
简单验证后端 API 能通、返回真实数据（不依赖 pytest，直接 python 跑）。
前提：后端已启动（http://127.0.0.1:9000）。

运行：
  ./.venv/Scripts/python.exe tests/test_api.py
"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:9000/api"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}  {detail}")
    return cond


def main():
    ok = True
    # 1. 核心指标
    ov = get("/overview")
    ok &= check("overview", all(bool(ov.get(k)) for k in ("interactions", "users", "items")),
                f"interactions={ov.get('interactions')} users={ov.get('users')} items={ov.get('items')}")
    # 2. 商品目录（含类别校验：详情 50 条应有真实类别，不是全 "Books"）
    p = get("/data/products?page=1&page_size=1000")
    items = p.get("items", [])
    cats = {it.get("category") for it in items if it.get("category")}
    ok &= check("products", p.get("total") == 1000, f"total={p.get('total')}")
    ok &= check("product_category", "Books" not in cats and len(cats) > 1,
                f"有类别的商品 {len(cats)} 种（如 {list(cats)[:3]}），无 'Books'")
    # 3. 行为分析
    b = get("/statistics/behavior")
    ok &= check("behavior", len(b.get("by_country", [])) > 0 and len(b.get("by_month", [])) > 0,
                f"countries={len(b.get('by_country', []))} months={len(b.get('by_month', []))}")
    # 4. 模型指标（三模型 popular/itemcf/ncf 都要在）
    m = get("/model/metrics")
    models = {x["model_name"] for x in m}
    ok &= check("model_metrics", {"popular", "itemcf", "ncf"} <= models, f"models={sorted(models)}")
    # 5. 实时窗口
    rt = get("/statistics/realtime?limit=3")
    ok &= check("realtime", len(rt) > 0, f"returned={len(rt)}")
    meta = get("/statistics/realtime/meta")
    ok &= check("realtime_meta", meta.get("total") and meta["total"] > 0, f"total={meta.get('total')}")
    # 6. 推荐（三种模型）
    for mdl in ("popular", "itemcf", "ncf"):
        rec = get(f"/model/recommend?customer_id=12346&k=3&model={mdl}")
        ok &= check(f"recommend:{mdl}", len(rec.get("items", [])) > 0,
                    f"items={len(rec.get('items', []))}")

    print("-" * 50)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
