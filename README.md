# p01_ecommerce · 电商购买行为分析与商品推荐系统

工程项目实训选题 **01**。一人实施，与毕设《基于用户购买行为的家居礼品零售推荐系统设计与实现》合并为同一套系统（同一套代码、同一份数据；实训验收看链路，毕设验收看算法）。

## 技术主线（简化 Lambda 架构）

```
Python 采集 → HDFS → Spark 批处理 → Kafka + Structured Streaming 实时
            → Scikit-learn / PyTorch(选做) 建模 → MySQL → FastAPI → Vue3 + ECharts
```

## 模型方案

| 模型 | 框架 | 定位 |
|------|------|------|
| 热门商品基准 | Scikit-learn | 必做（最低对照） |
| ItemCF 协同过滤 | Scikit-learn | 必做（核心） |
| NCF 神经协同过滤 | PyTorch（CPU 版） | 选做 / 毕设加分项 |

## 目录结构

```
crawler/    # Books to Scrape 爬虫、UCI 下载
producer/   # Kafka Producer、历史事件回放（第6步）
spark/      # batch 批处理 / streaming 流处理（第3、6步）
data/       # sample 小样本 / schema 数据字典
model/      # train.py / evaluate.py / artifacts（第5步）
backend/    # FastAPI（第7步）
frontend/   # Vue3 + ECharts（第8步）
sql/        # MySQL 建表脚本（第4步）
tests/      # 测试
docs/       # 架构图、需求分析、报告
```

## 环境与依赖

- Python 3.13，独立虚拟环境 `.venv`（已建好，依赖已装齐除 pyspark）
- torch 2.15 为 **CPU 版**（NCF 加分项够用；GPU 可选、非必需）
- ⚠️ 本机 pip 需「关代理 + 阿里源」，否则会 502 / 403

## 快速开始

```bash
# 1) 首次：创建虚拟环境并安装依赖
python -m venv .venv
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy   # 本机需关代理
./.venv/Scripts/python.exe -m pip install -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt

# 2) 爬虫演示（1 页列表 + 3 条详情，约 10 秒）
./.venv/Scripts/python.exe crawler/books_crawler.py --demo

# 3) 正式采集（50 页列表 + 50 条详情，约 3~5 分钟）
./.venv/Scripts/python.exe crawler/books_crawler.py --pages 50 --detail 50

# 4) 下载 UCI Online Retail II（约 45.6MB）
./.venv/Scripts/python.exe crawler/download_uci.py
```

采集结果输出到 `data/sample/`（books_list.csv/json、books_detail.csv/json、collect_log.jsonl）。

## 数据源

| 数据 | 来源 | 许可 | 用途 |
|------|------|------|------|
| 商品列表 | [Books to Scrape](http://books.toscrape.com/)（测试站） | 教学演示 | 商品采集、目录管理 |
| 历史交易 | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | CC BY 4.0 | 购买行为分析、推荐建模 |

> 注意：爬虫商品与 UCI 交易无共同商品编号，**不关联**，分别存储、分别展示。
