#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NCF 神经协同过滤模型训练（PyTorch 实现）
=====================================================
项目：电商购买行为分析与商品推荐系统 · 选做加分项
数据：与 ItemCF 相同的 UCI 清洗后交互数据（data/feature/orders_local）

【模型是什么】
NCF（Neural Collaborative Filtering，神经协同过滤）用神经网络来替代
传统协同过滤里的"相似度计算"。核心思想：
  - 把每个用户、每个商品各映射成一个"稠密向量"（Embedding）
  - 用神经网络学习"这个用户和这个商品组合起来会打多少分"
  - 分数越高，越值得推荐

【为什么比 ItemCF 强】
ItemCF 只是算"商品和商品的余弦相似度"（线性关系）；
NCF 用 MLP 神经网络能学习"用户-商品"之间非线性的复杂偏好。

【本实现采用的经典结构 NeuMF（GMF + MLP 双塔）】
  输入：(用户ID, 商品ID)
    ↓
  GMF 分支：用户向量 ⊙ 商品向量（逐元素乘，模拟矩阵分解）
  MLP 分支：用户向量 + 商品向量 拼接 → 多层全连接
    ↓
  两分支拼接 → 输出层 sigmoid → 预测"用户会不会买"（0~1 概率）

【训练方式】
推荐系统里只有"用户买过"（正样本），没有"用户明确不买"（负样本）。
所以用【负采样】：每个正样本搭配几个"随机抽的、用户没买过的商品"当负样本，
把问题转成二分类（正样本=1 会买，负样本=0 不买），用 BCE 损失训练。

【数据划分】
和 ItemCF 完全一致：leave-one-out —— 每个用户按时间排序，
最后一次购买 = 测试集（要"猜中"的目标），其余 = 训练集。
这样三个模型（热门/ItemCF/NCF）用的是同一套数据、同一套指标，公平可比。

运行：
  ./.venv/Scripts/python.exe model/train_ncf.py
"""
import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# ================= 1. 数据准备 =================

def load_and_split(data_dir):
    """读清洗后订单，做 leave-one-out 时间划分（与 ItemCF 完全一致）。"""
    df = pd.read_parquet(data_dir)
    df = df[["Customer ID", "StockCode"]].copy()
    # 统一成干净字符串，去掉 "12346.0" 里的小数后缀
    df["Customer ID"] = df["Customer ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    # 每个用户对每个商品只保留一条（去重）
    df = df.drop_duplicates(["Customer ID", "StockCode"])

    # 拼接原始 InvoiceDate 用于排序 —— 注意这里重新读一次带时间的数据
    df_full = pd.read_parquet(data_dir)[["Customer ID", "StockCode", "InvoiceDate"]]
    df_full["Customer ID"] = df_full["Customer ID"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df_full["StockCode"] = df_full["StockCode"].astype(str).str.strip()
    df_full["InvoiceDate"] = pd.to_datetime(df_full["InvoiceDate"], errors="coerce")
    df_full = df_full.dropna(subset=["InvoiceDate"]).drop_duplicates(["Customer ID", "StockCode"])
    df_full = df_full.sort_values(["Customer ID", "InvoiceDate"])
    # 每个用户最后一个购买 = 测试
    test = df_full.groupby("Customer ID").tail(1)
    train = df_full.drop(test.index)
    return train, test


def build_user_item_index(train):
    """给每个用户、商品分配一个从 0 开始的整数 ID（PyTorch Embedding 要求整数索引）。"""
    users = train["Customer ID"].unique()
    items = train["StockCode"].unique()
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {i: j for j, i in enumerate(items)}
    return user2idx, item2idx, len(users), len(items)


def build_interactions(train, user2idx, item2idx):
    """构造训练正样本 (user_idx, item_idx)，并按用户整理历史（用于负采样和测试召回）。"""
    pairs = []
    user_items = defaultdict(set)  # 用户买了哪些商品（用于负采样时排除）
    for u, s in zip(train["Customer ID"], train["StockCode"]):
        ui, ii = user2idx[u], item2idx[s]
        pairs.append((ui, ii))
        user_items[ui].add(ii)
    return pairs, user_items


# ================= 2. 模型定义 =================

class NeuMF(nn.Module):
    """经典 NeuMF：GMF（矩阵分解）+ MLP（多层感知机）双塔融合。"""

    def __init__(self, num_users, num_items, embed_dim, mlp_layers, dropout):
        super().__init__()
        # GMF 分支的嵌入（做逐元素乘，模拟矩阵分解）
        self.gmf_user = nn.Embedding(num_users, embed_dim)
        self.gmf_item = nn.Embedding(num_items, embed_dim)
        # MLP 分支的嵌入
        self.mlp_user = nn.Embedding(num_users, embed_dim)
        self.mlp_item = nn.Embedding(num_items, embed_dim)

        # MLP 全连接层（输入 2*embed_dim，逐层减半）
        layers = []
        in_dim = embed_dim * 2
        for out_dim in mlp_layers:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

        # 输出层：把 GMF 结果和 MLP 结果拼起来，映射成 1 个分数
        self.output = nn.Linear(embed_dim + mlp_layers[-1], 1)
        self.sigmoid = nn.Sigmoid()

        # 初始化
        nn.init.normal_(self.gmf_user.weight, std=0.01)
        nn.init.normal_(self.gmf_item.weight, std=0.01)
        nn.init.normal_(self.mlp_user.weight, std=0.01)
        nn.init.normal_(self.mlp_item.weight, std=0.01)

    def forward(self, user_idx, item_idx):
        # GMF：逐元素乘
        gmf = self.gmf_user(user_idx) * self.gmf_item(item_idx)
        # MLP：拼接后过全连接
        mlp = self.mlp(torch.cat([self.mlp_user(user_idx), self.mlp_item(item_idx)], dim=1))
        # 融合 + 输出概率
        out = self.output(torch.cat([gmf, mlp], dim=1))
        return self.sigmoid(out).squeeze()


# ================= 3. 训练 =================

def negative_sampling(pairs, user_items, num_items, num_neg, item_weights=None):
    """
    为每个正样本采样 num_neg 个负样本（用户没买过的商品）。

    参数 item_weights：
      - None 时，纯随机采样；
      - 传入长度 = num_items 的权重数组时，按权重（如商品热度）加权采样。
        热门商品被抽中当负样本的概率更高，负样本更有"区分度"——这是
        推荐系统里常用的 trick（popularity-based negative sampling）。
    """
    all_user_idx = [u for u, _ in pairs]
    all_item_idx = [i for _, i in pairs]
    pos_label = [1.0] * len(pairs)

    n = len(pairs)
    total_neg = n * num_neg

    # 向量化采样：一次性为每个正样本抽 num_neg 个负样本（快，不逐条循环）
    if item_weights is not None:
        w = np.array(item_weights, dtype=np.float64)
        w = w / w.sum()
        # 每列是"一个正样本对应的 num_neg 个负样本"
        sampled = np.random.choice(np.arange(num_items), size=(n, num_neg), p=w)
    else:
        sampled = np.random.randint(0, num_items, size=(n, num_neg))

    neg_user, neg_item = [], []
    for row, (u, _) in enumerate(pairs):
        bought = user_items[u]
        for j in sampled[row]:
            # 抽到已买过的，就退化成随机重抽（热门采样下重抽概率低）
            while j in bought:
                if item_weights is not None:
                    j = int(np.random.choice(np.arange(num_items), p=w))
                else:
                    j = random.randint(0, num_items - 1)
            neg_user.append(u)
            neg_item.append(int(j))
    neg_label = [0.0] * total_neg

    users = torch.tensor(all_user_idx + neg_user, dtype=torch.long)
    items = torch.tensor(all_item_idx + neg_item, dtype=torch.long)
    labels = torch.tensor(pos_label + neg_label, dtype=torch.float32)
    return users, items, labels


def train_ncf(model, pairs, user_items, num_items, args, item_weights=None):
    """训练模型。item_weights 非空时按热度做负采样。"""
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    for epoch in range(args.epochs):
        # 每轮重新负采样（打乱正样本顺序）
        random.shuffle(pairs)
        users, items, labels = negative_sampling(pairs, user_items, num_items, args.neg_ratio, item_weights)

        total_loss = 0.0
        n_batches = 0
        for i in range(0, len(users), args.batch_size):
            u_batch = users[i:i + args.batch_size]
            i_batch = items[i:i + args.batch_size]
            l_batch = labels[i:i + args.batch_size]

            optimizer.zero_grad()
            pred = model(u_batch, i_batch)
            loss = criterion(pred, l_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        if (epoch + 1) % max(args.epochs // 5, 1) == 0:
            print(f"  epoch {epoch+1}/{args.epochs}  loss={avg_loss:.4f}")


# ================= 4. 评价 =================

def recall_at_k(model, train_pairs, user_items, test, user2idx, item2idx, num_items, k=10):
    """对每个测试用户，用模型给"所有没买过的商品"打分，取 Top-K，看是否命中测试商品。"""
    model.eval()
    hits = 0
    ndcg = 0.0
    n_users = 0

    test_users = set()
    for u in test["Customer ID"]:
        if u in user2idx:
            test_users.add(u)

    with torch.no_grad():
        for uid in test_users:
            uidx = user2idx[uid]
            gt_item = test[test["Customer ID"] == uid]["StockCode"].iloc[0]
            if gt_item not in item2idx:
                continue
            gt_idx = item2idx[gt_item]
            # 已经买过的商品去掉（不重复推荐）
            bought = user_items[uidx]

            # 对全部候选商品打分（商品总数 4000 左右，CPU 一次能算完）
            candidate_idx = [i for i in range(num_items) if i not in bought]
            # 分批打分，避免一次性建太多张量
            scores = []
            for s in range(0, len(candidate_idx), 4096):
                c = candidate_idx[s:s + 4096]
                u_tensor = torch.full((len(c),), uidx, dtype=torch.long)
                i_tensor = torch.tensor(c, dtype=torch.long)
                scores.append(model(u_tensor, i_tensor).numpy())
            scores = np.concatenate(scores)

            # Top-K
            top_k_idx = np.argsort(-scores)[:k]
            top_k_items = [candidate_idx[j] for j in top_k_idx]

            n_users += 1
            if gt_idx in top_k_items:
                hits += 1
                rank = top_k_items.index(gt_idx) + 1
                ndcg += 1.0 / np.log2(rank + 1)

    recall = hits / n_users if n_users else 0.0
    ndcg_at_k = ndcg / n_users if n_users else 0.0
    return recall, ndcg_at_k, n_users


# ================= 5. 主流程 =================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/feature/orders_local")
    parser.add_argument("--embed_dim", type=int, default=32)
    parser.add_argument("--mlp_layers", default="64,32,16", help="逗号分隔")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--neg_ratio", type=int, default=4, help="每个正样本配几个负样本")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--pop_sampling", action="store_true", help="开启热门商品负采样")
    args = parser.parse_args()
    args.mlp_layers = [int(x) for x in args.mlp_layers.split(",")]

    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    # 数据准备
    train, test = load_and_split(args.data)
    user2idx, item2idx, num_users, num_items = build_user_item_index(train)
    pairs, user_items = build_interactions(train, user2idx, item2idx)
    print(f"训练交互 {len(pairs)} 条，用户 {num_users}，商品 {num_items}")

    # 热门商品负采样：统计每个商品的被购买次数作为采样权重
    item_weights = None
    if args.pop_sampling:
        item_count = np.zeros(num_items, dtype=np.float64)
        for _, ii in pairs:
            item_count[ii] += 1
        item_weights = item_count + 1.0  # +1 平滑，避免 0 权重商品永远抽不到
        print("已开启热门商品负采样（负样本偏向热门商品）")

    # 模型 + 训练
    model = NeuMF(num_users, num_items, args.embed_dim, args.mlp_layers, args.dropout)
    print("开始训练 NCF ...")
    train_ncf(model, pairs, user_items, num_items, args, item_weights)

    # 评价
    recall, ndcg, n_users = recall_at_k(model, pairs, user_items, test, user2idx, item2idx, num_items, k=10)
    print(f"\n[NCF] Recall@10={recall:.4f}  NDCG@10={ndcg:.4f}  (测试用户 {n_users})")

    # 保存模型
    import os
    os.makedirs("model/artifacts", exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "num_users": num_users,
        "num_items": num_items,
        "embed_dim": args.embed_dim,
        "mlp_layers": args.mlp_layers,
        "user2idx": user2idx,
        "item2idx": item2idx,
        "idx2item": {v: k for k, v in item2idx.items()},
    }, "model/artifacts/ncf_model.pt")
    print("NCF_SAVED model/artifacts/ncf_model.pt")


if __name__ == "__main__":
    main()
