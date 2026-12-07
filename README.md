# p01_ecommerce · 电商购买行为分析与商品推荐系统

工程项目实训选题 **01**。一人实施，与动漫推荐毕设（内容 + 协同过滤）复用算法核心。

## 技术主线（简化 Lambda 架构）

```
Python 采集 → HDFS → Spark 批处理 → Kafka + Structured Streaming 实时
            → PyTorch/Scikit-learn 建模 → MySQL → FastAPI → Vue3 + ECharts
```

## 目录结构

```
crawler/    # Books to Scrape 爬虫、UCI 下载
producer/   # Kafka Producer、历史事件回放（第6步）
spark/      # batch 批处理 / streaming 流处理（第3、6步）
data/       # sample 小样本 / raw 原始 / schema 数据字典
model/      # train.py / evaluate.py / artifacts（第5步）
backend/    # FastAPI（第7步）
frontend/   # Vue3 + ECharts（第8步）
sql/        # MySQL 建表脚本（第4步）
docs/       # 架构图、需求分析、报告
```

## 快速开始（第 1~2 步）

```bash
# 1) 首次：创建虚拟环境并安装依赖（已建好 .venv，可跳过）
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt

# 2) 爬虫演示（1 页列表 + 3 条详情，约 10 秒）
./.venv/Scripts/python.exe crawler/books_crawler.py --demo

# 3) 正式采集（50 页列表 + 50 条详情，约 3~5 分钟）
./.venv/Scripts/python.exe crawler/books_crawler.py --pages 50 --detail 50

# 4) 下载 UCI Online Retail II（约 45.6MB）
./.venv/Scripts/python.exe crawler/download_uci.py
```

采集结果输出到 `data/raw/crawler/`（books_list.csv/json、books_detail.csv/json、collect_log.jsonl）。

## 数据源

| 数据 | 来源 | 许可 | 用途 |
|------|------|------|------|
| 商品列表 | [Books to Scrape](http://books.toscrape.com/)（测试站） | 教学演示 | 商品采集、目录管理 |
| 历史交易 | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | CC BY 4.0 | 购买行为分析、推荐建模 |

> 注意：爬虫商品与 UCI 交易无共同商品编号，**不关联**，分别存储、分别展示。
