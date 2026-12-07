#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载 UCI Online Retail II 数据集（01 电商推荐 · 历史交易数据）

数据集：UCI Machine Learning Repository, dataset 502, "Online Retail II"
许可：CC BY 4.0（引用时注明作者 Daqing Chen 和 UCI 来源）
说明：zip 内为 online_retail_II.xlsx，含两个工作表：
      - Year 2009-2010（首年表，本项目只处理这一张，约 52.5 万行）
      - Year 2010-2011（次年表，一人做可忽略）

用法（在项目根目录 p01_ecommerce/ 下执行）：
  ./.venv/Scripts/python.exe crawler/download_uci.py
"""
import argparse
import hashlib
import os
import zipfile

import requests

UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "raw", "dataset")


def main():
    parser = argparse.ArgumentParser(description="下载 UCI Online Retail II 数据集")
    parser.add_argument("--outdir", default=DEFAULT_OUT, help="输出目录")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    zip_path = os.path.join(args.outdir, "online_retail_ii.zip")

    print("下载:", UCI_URL)
    with requests.get(UCI_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or 0
        done = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print("\r  进度: {}/{} 字节 ({:.1f}%)".format(done, total, 100 * done / total), end="")
                else:
                    print("\r  已下载: {} 字节".format(done), end="")
        print()

    # 校验：文件大小 + MD5
    h = hashlib.md5()
    with open(zip_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    print("保存:", zip_path)
    print("大小: {} 字节".format(os.path.getsize(zip_path)))
    print("MD5 :", h.hexdigest())

    # 解压并查看 xlsx 工作表行数
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        print("压缩包内容:", names)
        z.extractall(args.outdir)

    from openpyxl import load_workbook
    for name in names:
        if name.lower().endswith(".xlsx"):
            wb = load_workbook(os.path.join(args.outdir, name), read_only=True)
            for ws in wb.worksheets:
                print("工作表 {}: 约 {} 行".format(ws.title, ws.max_row))
            wb.close()
            break


if __name__ == "__main__":
    main()
