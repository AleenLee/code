# -*- coding: utf-8 -*-
"""MySQL 连接（本地后端连 Docker 映射端口 13316）。"""
import os

import pymysql


def connect():
    return pymysql.connect(
        host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYSQL_PORT", "13316")),
        user=os.environ.get("MYSQL_USER", "student"),
        password=os.environ.get("MYSQL_PASSWORD", "lab_student_only_2026"),
        database=os.environ.get("MYSQL_DATABASE", "practicum"),
        charset="utf8mb4",
        ssl={"check_hostname": False},
        cursorclass=pymysql.cursors.DictCursor,
    )
