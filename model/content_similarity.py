#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内容相似度（Content-Based）离线实验 —— 冷启动解决
=====================================================
目标：验证能否用 TF-IDF 内容相似度，把"爬虫新采集的商品"和
"UCI 已建模的商品"桥接起来，从而让新商品也能被推荐（解决冷启动）。

【背景】
- ItemCF/NCF 都靠"购买记录"推荐，只能推"被买过的老商品"。
- 爬虫新采集的商品（书）从没被买过，协同过滤推不出来（冷启动）。
- 内容相似度靠"商品的文字描述"，不靠购买记录，所以能覆盖新商品。

【方法】
1. 把 UCI 的 Description（商品名）和爬虫的 title（书名）合并，
   在同一个 TF-IDF 向量空间里向量化。
2. 对每本爬虫书，算它和所有 UCI 商品的余弦相似度，找 Top-N 最像的。
3. 输出例子，人工判断"匹配得合不合理"。

【预期 / 局限】
UCI 是家居礼品（门垫、杯子），爬虫是书（小说、传记），
两者品类不同，词汇重叠少，TF-IDF 相似度会偏低——这本身就是一个
有价值的发现：内容推荐要求"内容域相近"，跨域时效果有限。

运行：
  ./.venv/Scripts/python.exe model/content_similarity.py
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def main():
    # 1. 读两份数据的文本字段
    uci = pd.read_parquet("data/feature/orders_local/")
    uci["Description"] = uci["Description"].fillna("").astype(str).str.strip()
    uci_unique = uci.drop_duplicates("StockCode")[["StockCode", "Description"]]
    uci_unique = uci_unique[uci_unique["Description"] != ""]

    books = pd.read_csv("data/sample/books_list.csv", encoding="utf-8-sig")
    books["title"] = books["title"].fillna("").astype(str).str.strip()

    print(f"UCI 商品数（去重、有描述）: {len(uci_unique)}")
    print(f"爬虫书数: {len(books)}")

    # 2. TF-IDF 向量化（英文，去掉停用词）
    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
    # 先 fit 所有文本，保证两个集合在同一个向量空间
    all_text = pd.concat([uci_unique["Description"], books["title"]], ignore_index=True)
    vectorizer.fit(all_text)

    uci_vec = vectorizer.transform(uci_unique["Description"])  # (4017, 词表)
    book_vec = vectorizer.transform(books["title"])            # (1000, 词表)

    # 3. 余弦相似度：每本书 vs 所有 UCI 商品
    # 结果 shape=(1000, 4017)，第 i 行是第 i 本书与所有 UCI 商品的相似度
    sim = cosine_similarity(book_vec, uci_vec)

    # 4. 每本书找 Top-3 相似 UCI 商品，输出几个例子
    print("\n=== 每本书 Top-3 相似 UCI 商品（前 5 本示例）===")
    print("-" * 70)
    for i in range(5):
        book = books["title"].iloc[i]
        top_idx = sim[i].argsort()[::-1][:3]  # 相似度降序取前3
        print(f"\n📖 书：{book}")
        for rank, idx in enumerate(top_idx, 1):
            item = uci_unique["StockCode"].iloc[idx]
            desc = uci_unique["Description"].iloc[idx]
            score = sim[i][idx]
            print(f"   {rank}. 【{item}】{desc}  (相似度 {score:.4f})")

    # 5. 统计：最高相似度分布（看整体匹配水平）
    max_sim = sim.max(axis=1)
    print("\n=== 整体匹配水平 ===")
    print(f"1000 本书中，与 UCI 商品的最大相似度：")
    print(f"  平均 {max_sim.mean():.4f}，中位数 {pd.Series(max_sim).median():.4f}")
    print(f"  相似度 > 0.1 的书占比：{(max_sim > 0.1).mean():.1%}")

    # 6. 回传最高相似度的例子（看看有没有"意外合理"的匹配）
    print("\n=== 相似度最高的 5 组书-商品配对 ===")
    best_flat = []
    for i in range(min(len(books), 1000)):
        j = sim[i].argmax()
        best_flat.append((sim[i][j], books["title"].iloc[i], uci_unique["Description"].iloc[j]))
    best_flat.sort(reverse=True)
    for score, book, desc in best_flat[:5]:
        print(f"  {score:.4f}\t书「{book[:40]}」 -> 商品「{desc[:40]}」")


if __name__ == "__main__":
    main()
