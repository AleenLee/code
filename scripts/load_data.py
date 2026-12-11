#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把采集商品、清洗后订单、项目信息导入 MySQL，供前端展示。
运行：./.venv/Scripts/python.exe scripts/load_data.py
"""
import pandas as pd
import pymysql


def conn():
    return pymysql.connect(
        host="127.0.0.1", port=13316, user="student",
        password="lab_student_only_2026", database="practicum",
        charset="utf8mb4", ssl={"check_hostname": False},
    )


def clean_cid(cid):
    s = str(cid).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def main():
    c = conn()

    # 1. 商品：列表 1000 条 + 详情补充字段
    books = pd.read_csv("data/sample/books_list.csv", encoding="utf-8-sig")
    detail = pd.read_csv("data/sample/books_detail.csv", encoding="utf-8-sig")
    dmap = detail.set_index("title")[["upc", "category", "review_count"]].to_dict("index")

    cur = c.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INT AUTO_INCREMENT PRIMARY KEY,
            title VARCHAR(255), price_gbp DOUBLE, star_rating INT,
            availability VARCHAR(64), detail_url VARCHAR(255),
            upc VARCHAR(64), category VARCHAR(64), review_count INT
        ) CHARACTER SET utf8mb4
    """)
    cur.execute("DELETE FROM products")
    for _, r in books.iterrows():
        extra = dmap.get(r["title"], {})
        cur.execute(
            "INSERT INTO products(title, price_gbp, star_rating, availability, detail_url, upc, category, review_count) "
            "VALUES(%s,%s,%s,%s,%s,%s,%s,%s)",
            (r["title"], r["price_gbp"], r["star_rating"], r["availability"],
             r["detail_url"], extra.get("upc"), extra.get("category"), extra.get("review_count")),
        )
    c.commit()
    print("PRODUCTS", len(books))

    # 2. 清洗后订单子集（前 2000 条，供行为分析）
    orders = pd.read_parquet("data/feature/orders_local/").head(2000)
    cur.execute("DELETE FROM business_data_orders")
    for _, r in orders.iterrows():
        cur.execute(
            "INSERT INTO business_data_orders(invoice_no, stock_code, quantity, invoice_date, customer_id, country) "
            "VALUES(%s,%s,%s,%s,%s,%s)",
            (str(r["Invoice"]), str(r["StockCode"]), int(r["Quantity"]),
             str(r["InvoiceDate"]), clean_cid(r["Customer ID"]), str(r["Country"])),
        )
    c.commit()
    print("ORDERS", len(orders))

    # 3. 项目信息
    cur.execute("DELETE FROM project_info")
    cur.execute(
        "INSERT INTO project_info(project_id, source, license, updated_at) VALUES(%s,%s,%s,NOW())",
        ("p01_ecommerce",
         "商品:Books to Scrape(教学演示) / 交易:UCI Online Retail II",
         "UCI 数据 CC BY 4.0",),
    )

    # 4. 采集日志
    import json
    cur.execute("DELETE FROM collection_log")
    for line in open("data/sample/collect_log.jsonl", encoding="utf-8"):
        r = json.loads(line)
        t = r.get("time", "").replace("T", " ").replace("Z", "")
        cur.execute(
            "INSERT INTO collection_log(page_url, fetched_at, http_status, item_count, error) VALUES(%s,%s,%s,%s,%s)",
            (r.get("url"), t, r.get("status"), r.get("item_count"), r.get("error")),
        )

    c.commit()
    c.close()
    print("LOAD_DONE")


if __name__ == "__main__":
    main()
