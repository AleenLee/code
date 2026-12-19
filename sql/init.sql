-- ============================================================
-- 01 电商购买行为分析与商品推荐系统 · MySQL 建表脚本
-- 对应总说明第 3 阶段「数据存储」、实施方案第六章数据库设计
-- 实际运行库：practicum（老师环境 student 用户，无建库权限，复用现有库）
-- ============================================================

USE practicum;

-- 1. 项目与数据源说明
CREATE TABLE IF NOT EXISTS project_info (
    project_id   VARCHAR(32)  PRIMARY KEY,
    source       VARCHAR(255),
    license      VARCHAR(255),
    updated_at   DATETIME
) CHARACTER SET utf8mb4;

-- 2. 采集日志（来源 URL、时间、状态、数量、失败原因）
CREATE TABLE IF NOT EXISTS collection_log (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    page_url     VARCHAR(255),
    fetched_at   DATETIME,
    http_status  INT,
    item_count   INT,
    error        TEXT
) CHARACTER SET utf8mb4;

-- 3. 清洗后的订单子集（核心业务数据，前端按需查询）
CREATE TABLE IF NOT EXISTS business_data_orders (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    invoice_no   VARCHAR(32),
    stock_code   VARCHAR(32),
    quantity     INT,
    invoice_date DATETIME,
    customer_id  VARCHAR(32),
    country      VARCHAR(64),
    KEY idx_customer (customer_id),
    KEY idx_invoice (invoice_no)
) CHARACTER SET utf8mb4;

-- 4. Spark 批处理统计结果
CREATE TABLE IF NOT EXISTS batch_statistics (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    stat_date    DATE,
    dimension    VARCHAR(32),
    dim_value    VARCHAR(64),
    metric       VARCHAR(32),
    value        DOUBLE
) CHARACTER SET utf8mb4;

-- 5. 实时窗口统计（主键防重复，配合 foreachBatch 写入）
CREATE TABLE IF NOT EXISTS realtime_statistics (
    window_start DATETIME,
    window_end   DATETIME,
    order_count  INT,
    top_item     VARCHAR(32),
    PRIMARY KEY (window_start, window_end)
) CHARACTER SET utf8mb4;

-- 6. 模型评价指标
CREATE TABLE IF NOT EXISTS model_metrics (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    model_name   VARCHAR(64),
    k            INT,
    recall       DOUBLE,
    `precision`  DOUBLE,
    ndcg         DOUBLE,
    trained_at   DATETIME
) CHARACTER SET utf8mb4;

-- 7. 推荐结果（Top-K）
CREATE TABLE IF NOT EXISTS model_predictions (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    customer_id  VARCHAR(32),
    stock_code   VARCHAR(32),
    score        DOUBLE,
    `rank`       INT,
    generated_at DATETIME,
    KEY idx_customer (customer_id)
) CHARACTER SET utf8mb4;

-- 8. 爬虫商品目录（由 scripts/load_data.py 写入）
CREATE TABLE IF NOT EXISTS products (
    id           INT AUTO_INCREMENT PRIMARY KEY,
    title        VARCHAR(255),
    price_gbp    DOUBLE,
    star_rating  INT,
    availability VARCHAR(64),
    detail_url   VARCHAR(255),
    upc          VARCHAR(64),
    category     VARCHAR(64),
    review_count INT,
    collected_at DATETIME,
    status       VARCHAR(16)
) CHARACTER SET utf8mb4;

-- 9. 实时窗口统计（回放演示用，独立表，不污染正式 realtime_statistics）
CREATE TABLE IF NOT EXISTS realtime_demo_statistics LIKE realtime_statistics;

-- 说明：batch_statistics 的统计数据由 Spark 批处理脚本 spark/batch/clean.py 在清洗时写入
-- （overall 3 条 + month 13 条），不在此处硬编码写入。
