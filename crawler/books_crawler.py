#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Books to Scrape 商品爬虫 —— 01 电商购买行为分析与商品推荐系统（数据采集）

功能：
  1. 列表页采集：遍历 1~50 页，抓取商品名称、价格、星级评分、库存状态、详情页链接
  2. 详情页采集：对其中 N 条进入详情页，补充 UPC、类别、简介、评论数
  3. 按详情页 URL 去重；保存 CSV / JSON；输出采集日志（JSONL，含来源URL、时间、状态、失败原因）

用法（在项目根目录 p01_ecommerce/ 下执行）：
  ./.venv/Scripts/python.exe crawler/books_crawler.py --demo                # 演示：1 页列表 + 3 条详情
  ./.venv/Scripts/python.exe crawler/books_crawler.py --pages 50 --detail 50  # 正式采集
"""
import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "sample")

LIST_PAGE = "http://books.toscrape.com/catalogue/page-{n}.html"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}

# 星级评分 class 名 -> 数值
STAR_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("books_crawler")


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_log(outdir, entry):
    """追加一行采集日志到 collect_log.jsonl。"""
    with open(os.path.join(outdir, "collect_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def fetch(session, url, retries=3, backoff=2.0):
    """请求一个 URL，失败退避重试。返回 Response 或 None。"""
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            resp.encoding = "utf-8"  # 站点未声明 charset，强制 UTF-8，避免 £/重音字符乱码
            return resp
        except Exception as exc:  # noqa: BLE001
            log.warning("请求失败(第%d次) %s: %s", attempt, url, exc)
            if attempt < retries:
                time.sleep(backoff * attempt)
    return None


def parse_list_page(html, page_url):
    """解析列表页，返回该页商品记录列表。"""
    soup = BeautifulSoup(html, "lxml")
    items = []
    for pod in soup.select("article.product_pod"):
        title_el = pod.select_one("h3 a")
        title = title_el.get("title") or (title_el.get_text(strip=True) if title_el else None)
        detail_href = title_el.get("href") if title_el else None
        detail_url = urljoin(page_url, detail_href) if detail_href else None

        price_el = pod.select_one("p.price_color")
        price = price_el.get_text(strip=True).lstrip("£") if price_el else None

        star = None
        star_el = pod.select_one("p.star-rating")
        if star_el:
            for cls in star_el.get("class", []):
                if cls in STAR_MAP:
                    star = STAR_MAP[cls]

        avail_el = pod.select_one("p.instock.availability")
        availability = avail_el.get_text(strip=True) if avail_el else None

        items.append({
            "title": title,
            "price_gbp": price,
            "star_rating": star,
            "availability": availability,
            "detail_url": detail_url,
            "collected_at": now_iso(),   # 采集时间（UTC）
            "status": "ok",              # 采集状态（ok/fail）
        })
    return items


def parse_detail_page(html):
    """解析详情页，返回补充字段（UPC、类别、简介、评论数、库存详情）。"""
    soup = BeautifulSoup(html, "lxml")

    def cell(th_text):
        for tr in soup.select("table.table-striped tr"):
            th = tr.find("th")
            if th and th.get_text(strip=True) == th_text:
                td = tr.find("td")
                return td.get_text(strip=True) if td else None
        return None

    category = None
    breadcrumb = soup.select_one("ul.breadcrumb")
    if breadcrumb:
        lis = breadcrumb.find_all("li")
        # 面包屑结构：Home > Books > 类别 > 书名，lis[2] 才是真正的类别
        if len(lis) >= 4:
            category = lis[2].get_text(strip=True)
        elif len(lis) == 3:
            category = lis[2].get_text(strip=True)

    desc = None
    desc_header = soup.find("div", id="product_description")
    if desc_header:
        desc_p = desc_header.find_next_sibling("p")
        if desc_p:
            desc = desc_p.get_text(strip=True)

    return {
        "upc": cell("UPC"),
        "category": category,
        "description": desc,
        "review_count": cell("Number of reviews"),
        "availability_detail": cell("Availability"),
    }


def main():
    parser = argparse.ArgumentParser(description="Books to Scrape 商品爬虫")
    parser.add_argument("--pages", type=int, default=50, help="采集列表页数(默认50)")
    parser.add_argument("--detail", type=int, default=50, help="进入详情页的商品数(默认50)")
    parser.add_argument("--interval", type=float, default=1.5, help="请求间隔秒数(默认1.5)")
    parser.add_argument("--demo", action="store_true", help="演示模式：1页列表+3条详情")
    parser.add_argument("--outdir", default=DEFAULT_OUT, help="输出目录")
    args = parser.parse_args()

    if args.demo:
        args.pages, args.detail = 1, 3

    os.makedirs(args.outdir, exist_ok=True)
    session = requests.Session()

    # ---- 1) 列表页采集 ----
    all_items, seen = [], set()
    for page in range(1, args.pages + 1):
        url = LIST_PAGE.format(n=page)
        log.info("采集列表页 %d/%d: %s", page, args.pages, url)
        resp = fetch(session, url)
        if resp is None:
            append_log(args.outdir, {"time": now_iso(), "url": url, "status": "FAIL",
                                     "page": page, "error": "fetch_failed"})
            log.error("列表页 %d 采集失败，终止", page)
            break
        page_items = parse_list_page(resp.text, url)
        new_count = 0
        for it in page_items:
            key = it["detail_url"]
            if key and key not in seen:
                seen.add(key)
                all_items.append(it)
                new_count += 1
        append_log(args.outdir, {"time": now_iso(), "url": url, "status": resp.status_code,
                                 "page": page, "item_count": len(page_items)})
        log.info("本页 %d 条，去重后新增 %d 条，累计 %d 条", len(page_items), new_count, len(all_items))
        time.sleep(args.interval)

    # ---- 2) 详情页采集（前 N 条去重后的商品） ----
    detail_rows = []
    for it in all_items[: args.detail]:
        url = it["detail_url"]
        log.info("采集详情页 %s", url)
        resp = fetch(session, url)
        time.sleep(args.interval)
        if resp is None:
            append_log(args.outdir, {"time": now_iso(), "url": url, "status": "FAIL",
                                     "error": "detail_fetch_failed"})
            log.warning("详情页失败，跳过: %s", url)
            continue
        detail = parse_detail_page(resp.text)
        append_log(args.outdir, {"time": now_iso(), "url": url, "status": resp.status_code,
                                 "item_count": 1})
        detail_rows.append({**it, **detail})

    # ---- 3) 保存 ----
    list_csv = os.path.join(args.outdir, "books_list.csv")
    list_json = os.path.join(args.outdir, "books_list.json")
    detail_csv = os.path.join(args.outdir, "books_detail.csv")
    detail_json = os.path.join(args.outdir, "books_detail.json")

    list_fields = ["title", "price_gbp", "star_rating", "availability", "detail_url",
                   "collected_at", "status"]
    with open(list_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list_fields)
        w.writeheader()
        for it in all_items:
            w.writerow({k: it.get(k) for k in list_fields})
    with open(list_json, "w", encoding="utf-8") as f:
        json.dump(all_items, f, ensure_ascii=False, indent=2)

    detail_fields = list_fields + ["upc", "category", "description", "review_count", "availability_detail"]
    with open(detail_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=detail_fields)
        w.writeheader()
        for it in detail_rows:
            w.writerow({k: it.get(k) for k in detail_fields})
    with open(detail_json, "w", encoding="utf-8") as f:
        json.dump(detail_rows, f, ensure_ascii=False, indent=2)

    # ---- 4) 按课程命名规范额外输出一份带时间戳副本（source_YYYYMMDD_HHMM.csv）----
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    norm_src = os.path.join(args.outdir, f"source_{ts}.csv")
    with open(norm_src, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list_fields)
        w.writeheader()
        for it in all_items:
            w.writerow({k: it.get(k) for k in list_fields})
    log.info("规范命名副本 -> %s", norm_src)

    log.info("完成：列表去重 %d 条 -> %s", len(all_items), list_csv)
    log.info("完成：详情 %d 条 -> %s", len(detail_rows), detail_csv)
    log.info("采集日志 -> %s", os.path.join(args.outdir, "collect_log.jsonl"))


if __name__ == "__main__":
    main()
