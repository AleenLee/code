# -*- coding: utf-8 -*-
"""
NCF 神经协同过滤模型定义（NeuMF：GMF + MLP 双塔融合）
==================================================
单独抽出成模块，供 train_ncf.py（训练）和 backend（推理）共同导入，
避免模型定义在多处重复。

结构说明：
  - GMF 分支：用户向量 ⊙ 商品向量（逐元素乘，模拟矩阵分解）
  - MLP 分支：用户向量 + 商品向量 拼接 → 多层全连接
  - 融合：两分支拼接 → 输出层 → sigmoid → 预测"会不会买"
"""
import torch
import torch.nn as nn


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
        return self.sigmoid(out).squeeze(-1)
